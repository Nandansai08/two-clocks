"""Drafts on Two Clocks -- benchmark adapter.

The judge imports `make_engine(context, variant)` and drives the returned object
with repeated calls to `engine.step(arrivals, emit)`.

Scheduler (all variants): FIFO admission up to 8 active requests; each step
advances every decoding request by one token, then runs one 128-token prefill
chunk for the oldest request still in prefill. 128 is the oracle's chunk size;
other sizes change fp16 rounding (measured in diag.py), so we never change it.

Mechanism: CUDA-GRAPH EXACT DECODE (variant "optimized"). A 1-token decode of a
1.5B model on a T4 is dominated by Python and kernel-launch overhead, not GPU
maths. Each decoding request still runs the oracle's exact kernels on its own
[1, 1, H] tensors (so its tokens are bit-identical), but every fixed-shape part
of the step (embedding, RoPE, norms, projections, MLP, LM head) is replayed from
CUDA graphs captured once per process. Only the KV-cache append and the
attention over the growing cache run eagerly, with the model's own call.
diag.py checks bit-identity on the T4; if graph capture ever fails the engine
falls back to running the same segments eagerly.

Batching requests into one padded forward is faster still but NOT fp16-exact
(stress.py found flipped tokens), and diag.py showed that even batched GEMMs and
batched RMSNorm change rounding on the T4. That is why requests are not batched.

Variants:
  * "optimized" -- CUDA-graph exact decode.
  * "hybrid"    -- experiment: per-row attention + batched-GEMM MLP (exact, ~1.25x).
  * "ablation"  -- the mechanism switched off: one forward per decoding request.
                   (With a single mechanism this equals the reference baseline.)
  * "padded"    -- experiment only: one left-padded forward for all requests.
                   Fast, but NOT fp16-exact (stress.py found flipped tokens).
  * "baseline"  -- reference engine from the problem statement (practice only).
"""
from __future__ import annotations

import inspect
from typing import Callable, Literal

import torch
from transformers.cache_utils import DynamicCache

# Scheduling constants. Tune these from the measurements; they are deliberately
# simple so one decision maps to one number in the report.
BIG_CHUNK = 512      # only used if adaptive_chunk is on (it is off: not fp16-exact)
SMALL_CHUNK = 128
BASELINE_CHUNK = 128 # the oracle's chunk size

# variant -> (decode mode, adaptive_chunk)
#   decode mode: "single" = one forward per request (reference behaviour)
#                "padded" = one left-padded forward for all requests (fast, NOT fp16-exact)
#                "exact"  = hybrid batched decode, see _exact_batched_decode
#                "graph"  = per-request exact decode replayed from CUDA graphs, see _graph_decode
VARIANTS = {
    "optimized": ("graph", False),
    "ablation": ("single", False),
    "hybrid": ("exact", False),
    "padded": ("padded", False),
    "baseline": ("single", False),
}


class _Req:
    """Mutable per-request state kept inside the engine."""

    __slots__ = ("rid", "prompt_ids", "output_tokens",
                 "cache", "prefilled", "produced", "next_in", "done")

    def __init__(self, rid: str, prompt_ids: list[int], output_tokens: int):
        self.rid = rid
        self.prompt_ids = prompt_ids
        self.output_tokens = output_tokens
        self.cache = DynamicCache()   # this request's private KV state
        self.prefilled = 0            # prompt tokens already pushed into the cache
        self.produced = 0             # committed output tokens so far
        self.next_in = None           # token id to feed on the next decode step
        self.done = False

    @property
    def in_prefill(self) -> bool:
        return self.prefilled < len(self.prompt_ids)

    @property
    def decoding(self) -> bool:
        # Prefill finished, first token already emitted, more tokens owed.
        return (not self.in_prefill) and self.next_in is not None and self.produced < self.output_tokens


class InferenceEngine:
    def __init__(self, context, variant: str):
        self.model = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = int(getattr(context, "max_active", 8))
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
        self.decode_mode, self.adaptive_chunk = VARIANTS[variant]

        cfg = self.model.config
        self.n_layers = cfg.num_hidden_layers
        self.kv_heads = getattr(cfg, "num_key_value_heads", cfg.num_attention_heads)
        self.head_dim = getattr(cfg, "head_dim", cfg.hidden_size // cfg.num_attention_heads)

        # Newer transformers renamed `past_key_values` to `cache`; support both
        # so the same file runs on the judge's pinned 5.15.1 and on newer builds.
        params = inspect.signature(self.model.forward).parameters
        self._cache_kw = "cache" if "cache" in params else "past_key_values"

        if self.decode_mode == "graph":
            with torch.inference_mode():
                _graph_slots(self)            # built once per process, before any timing

        self.queue: list[_Req] = []       # admitted but could not fit (len>max_active)
        self.active: list[_Req] = []      # being worked on now

    # ------------------------------------------------------------------ step
    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        for a in arrivals:
            self.queue.append(_Req(a["request_id"], list(a["prompt_ids"]), int(a["output_tokens"])))

        # Admit in arrival order up to the active cap.
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.pop(0))

        if not self.active:
            return

        decoders = [r for r in self.active if r.decoding]

        # --- 1. advance every decoding request by one token ---------------
        if decoders:
            if self.decode_mode == "padded" and len(decoders) > 1:
                self._batched_decode(decoders, emit)
            elif self.decode_mode == "exact" and len(decoders) > 1:
                self._exact_batched_decode(decoders, emit)
            elif self.decode_mode == "graph":
                self._graph_decode(decoders, emit)
            else:
                for r in decoders:
                    self._single_decode(r, emit)

        # --- 2. one prefill chunk for the oldest request still in prefill --
        prefillers = [r for r in self.active if r.in_prefill]
        if prefillers:
            chunk = self._chunk_size(bool(decoders))
            self._prefill_chunk(prefillers[0], chunk, emit)

        # Retire finished requests, then backfill from the queue.
        self.active = [r for r in self.active if not r.done]
        while self.queue and len(self.active) < self.max_active:
            self.active.append(self.queue.pop(0))

    # ------------------------------------------------------------ scheduling
    def _chunk_size(self, streams_live: bool) -> int:
        if not self.adaptive_chunk:
            return BASELINE_CHUNK
        return SMALL_CHUNK if streams_live else BIG_CHUNK

    # -------------------------------------------------------------- prefill
    def _prefill_chunk(self, r: _Req, chunk: int, emit) -> None:
        start = r.prefilled
        end = min(start + chunk, len(r.prompt_ids))
        ids = torch.tensor([r.prompt_ids[start:end]], dtype=torch.long, device=self.device)
        pos = torch.arange(start, end, device=self.device).unsqueeze(0)
        out = self.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                         **{self._cache_kw: r.cache})
        r.prefilled = end
        if not r.in_prefill:
            # Last chunk: the first committed token is the argmax here.
            tok = self._argmax(out.logits[:, -1, :])
            self._commit(r, tok, emit)

    # --------------------------------------------------------- single decode
    def _single_decode(self, r: _Req, emit) -> None:
        ids = torch.tensor([[r.next_in]], dtype=torch.long, device=self.device)
        pos = torch.tensor([[r.prefilled + r.produced - 1]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                         **{self._cache_kw: r.cache})
        tok = self._argmax(out.logits[:, -1, :])
        self._commit(r, tok, emit)

    # -------------------------------------------------------- batched decode
    def _batched_decode(self, reqs: list[_Req], emit) -> None:
        n = len(reqs)
        lengths = [r.cache.get_seq_length() for r in reqs]
        lmax = max(lengths)

        # Build one left-padded batched cache from the private caches.
        batched = DynamicCache()
        for li in range(self.n_layers):
            keys, vals = [], []
            for r, L in zip(reqs, lengths):
                k = r.cache.layers[li].keys     # [1, kvh, L, hd]
                v = r.cache.layers[li].values
                pad = lmax - L
                if pad:
                    z = torch.zeros((1, self.kv_heads, pad, self.head_dim),
                                    dtype=k.dtype, device=k.device)
                    k = torch.cat([z, k], dim=2)
                    v = torch.cat([z, v], dim=2)
                keys.append(k)
                vals.append(v)
            batched.update(torch.cat(keys, 0), torch.cat(vals, 0), li)

        input_ids = torch.tensor([[r.next_in] for r in reqs], dtype=torch.long, device=self.device)
        # attention_mask over [past + 1 new]; left pad masked to 0.
        attn = torch.zeros((n, lmax + 1), dtype=torch.long, device=self.device)
        for i, L in enumerate(lengths):
            attn[i, lmax - L:] = 1
        position_ids = torch.tensor([[L] for L in lengths], dtype=torch.long, device=self.device)

        out = self.model(input_ids=input_ids, attention_mask=attn, position_ids=position_ids,
                         use_cache=True, logits_to_keep=1,
                         **{self._cache_kw: batched})
        logits = out.logits[:, -1, :]

        # Split the grown batched cache back into each private cache.
        for i, (r, L) in enumerate(zip(reqs, lengths)):
            new_cache = DynamicCache()
            for li in range(self.n_layers):
                k = batched.layers[li].keys[i:i + 1, :, lmax - L:, :]
                v = batched.layers[li].values[i:i + 1, :, lmax - L:, :]
                new_cache.update(k.contiguous(), v.contiguous(), li)
            r.cache = new_cache
            self._commit(r, self._argmax(logits[i:i + 1, :]), emit)

    # -------------------------------------------- exact (hybrid) batched decode
    # The padded batched decode above is fast but not bit-identical to running a
    # request alone in fp16: matrix shapes change, so cuBLAS/SDPA pick different
    # kernels and rounding differs, which flips near-tied argmaxes. This version
    # walks the decoder layers by hand and lets each sub-operation run either
    #   "row"   -- one call per request, exactly the shapes the oracle uses, or
    #   "batch" -- one call for all requests (plain F.linear / module call), or
    #   "bmm"   -- one batched-GEMM call whose per-matrix shape is the oracle's M=1.
    # Attention (with its q/k/v/o projections and the KV cache) always runs per
    # row, so each request keeps its own cache and no padding is ever used.
    # diag.py measures on the T4 which modes are bit-identical to the oracle.
    EXACT_MODES = dict(norm="row", mlp="bmm", head="row")   # from diag.py on the T4: only this beats all-row and stays bit-identical

    def _lin(self, x2d: torch.Tensor, lin: torch.nn.Linear, mode: str) -> torch.Tensor:
        """x2d [N, K] -> [N, O] using the chosen batching mode."""
        n = x2d.shape[0]
        if mode == "batch" or n == 1 and mode != "row":
            return torch.nn.functional.linear(x2d, lin.weight, lin.bias)
        if mode == "row":
            return torch.cat([lin(x2d[i:i + 1].unsqueeze(0)).squeeze(0) for i in range(n)], 0)
        if mode == "bmm":
            w = lin.weight.t().unsqueeze(0).expand(n, -1, -1)          # [N, K, O], no copy
            y = torch.bmm(x2d.unsqueeze(1), w).squeeze(1)               # each matrix is M=1
            return y + lin.bias if lin.bias is not None else y
        raise ValueError(mode)

    def _norm(self, x3d: torch.Tensor, mod, mode: str) -> torch.Tensor:
        """x3d [N, 1, H]."""
        if mode == "row":
            return torch.cat([mod(x3d[i:i + 1]) for i in range(x3d.shape[0])], 0)
        return mod(x3d)

    def _exact_batched_decode(self, reqs: list[_Req], emit, modes: dict | None = None) -> None:
        modes = modes or self.EXACT_MODES
        base = self.model.model
        n = len(reqs)
        ids = torch.tensor([[r.next_in] for r in reqs], dtype=torch.long, device=self.device)
        h = base.embed_tokens(ids)                                      # [N, 1, H], a gather
        rope = []
        for i, r in enumerate(reqs):
            pos = torch.tensor([[r.prefilled + r.produced - 1]], dtype=torch.long, device=self.device)
            rope.append(base.rotary_emb(h[i:i + 1], pos))               # same call as the oracle

        for layer in base.layers[: self.n_layers]:
            x = self._norm(h, layer.input_layernorm, modes["norm"])
            attn = []
            for i, r in enumerate(reqs):
                o, _ = layer.self_attn(hidden_states=x[i:i + 1], position_embeddings=rope[i],
                                       attention_mask=None, **{self._cache_kw: r.cache})
                attn.append(o)
            h = h + torch.cat(attn, 0)
            x = self._norm(h, layer.post_attention_layernorm, modes["norm"])
            mlp = layer.mlp
            x2 = x.view(n, -1)
            if modes["mlp"] == "row":
                m = torch.cat([mlp(x[i:i + 1]) for i in range(n)], 0)
            else:
                g = self._lin(x2, mlp.gate_proj, modes["mlp"])
                u = self._lin(x2, mlp.up_proj, modes["mlp"])
                m = self._lin(mlp.act_fn(g) * u, mlp.down_proj, modes["mlp"]).view(n, 1, -1)
            h = h + m

        h = self._norm(h, base.norm, modes["norm"])
        logits = self._lin(h.view(n, -1), self.model.lm_head, modes["head"])
        if emit is not None:
            for i, r in enumerate(reqs):
                self._commit(r, self._argmax(logits[i:i + 1, :]), emit)
        return logits

    # ------------------------------------------------- CUDA-graph exact decode
    # Each request still runs its own decode with exactly the oracle's shapes and
    # kernels, so its numbers are bit-identical. What changes is how the kernels
    # are launched: everything with a fixed shape (embedding, RoPE, norms, all
    # projections, MLP, LM head) is recorded once into CUDA graphs and replayed,
    # removing the Python and launch overhead that dominates a 1-token decode.
    # Only the part whose shape grows every step -- appending to the KV cache and
    # the attention over it -- runs eagerly, with the same call the model makes.
    def _graph_decode(self, reqs: list[_Req], emit) -> torch.Tensor:
        slots = _graph_slots(self)
        n = len(reqs)
        layers = self.model.model.layers[: self.n_layers]
        for i, r in enumerate(reqs):
            s = slots[i]
            s.ids.fill_(r.next_in)
            s.pos.fill_(r.prefilled + r.produced - 1)
            s.run("pre")
        for li, layer in enumerate(layers):
            for i, r in enumerate(reqs):
                s = slots[i]
                k_full, v_full = r.cache.update(s.k, s.v, li)
                out, _ = s.attn_fn(layer.self_attn, s.q, k_full, v_full, None, dropout=0.0,
                                   scaling=layer.self_attn.scaling,
                                   sliding_window=getattr(layer.self_attn, "sliding_window", None))
                s.a.copy_(out.reshape(1, 1, -1))
                s.run(li)
        logits = torch.cat([slots[i].logits[:, -1, :] for i in range(n)], 0)
        if emit is not None:
            toks = torch.argmax(logits, dim=-1).tolist()
            for r, t in zip(reqs, toks):
                self._commit(r, int(t), emit)
        return logits

    # --------------------------------------------------------------- helpers
    @staticmethod
    def _argmax(logits_row: torch.Tensor) -> int:
        # argmax with lowest id winning a tie == argmax of the first occurrence.
        return int(torch.argmax(logits_row, dim=-1).item())

    def _commit(self, r: _Req, tok: int, emit) -> None:
        emit(r.rid, tok)
        r.produced += 1
        r.next_in = tok
        if r.produced >= r.output_tokens:
            r.done = True
            r.next_in = None


# --------------------------------------------------------------------------
# CUDA-graph slots. One slot = the static buffers and graphs for ONE request's
# decode. A step with N decoding requests uses slots 0..N-1. Slots hold no
# request state between steps (every buffer is rewritten each step), so they are
# built once per process and shared by every engine, like compiled code.
_SLOTS: dict[int, list["_Slot"]] = {}


def _attention_fn(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward
    impl = model.config._attn_implementation
    if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
        return ALL_ATTENTION_FUNCTIONS.get_interface(impl, eager_attention_forward)
    return eager_attention_forward if impl == "eager" else ALL_ATTENTION_FUNCTIONS[impl]


class _Slot:
    """Segments of one decode step, split around the attention of each layer:
         "pre":  embed + RoPE + layer 0 norm/q/k/v
         l:      layer l o_proj + residual + MLP, then layer l+1 norm/q/k/v
                 (for the last layer: final norm + LM head instead)
    Each segment reproduces the model's own code line by line on [1, 1, H]
    tensors, so the kernels are the oracle's. On CUDA each segment is captured
    once as a CUDA graph; on CPU it simply runs eagerly (logic tests)."""

    def __init__(self, engine, use_graphs: bool, pool=None):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        self._rope = apply_rotary_pos_emb
        m = engine.model
        self.base, self.lm_head = m.model, m.lm_head
        self.layers = list(self.base.layers[: engine.n_layers])
        self.head_dim = engine.head_dim
        self.attn_fn = _attention_fn(m)
        dev, dt = engine.device, m.dtype
        H = m.config.hidden_size
        self.ids = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self.pos = torch.zeros((1, 1), dtype=torch.long, device=dev)
        self.h = torch.zeros((1, 1, H), dtype=dt, device=dev)
        self.a = torch.zeros((1, 1, m.config.num_attention_heads * self.head_dim), dtype=dt, device=dev)
        # Shapes/strides of q, k, v, cos, sin, logits are taken from one eager run
        # so the static copies have exactly the layout the oracle's tensors have.
        self.q = self.k = self.v = self.cos = self.sin = self.logits = None
        self._eager_pre(alloc=True)
        self.graphs: dict = {}
        self.use_graphs = use_graphs
        self.pool = pool

    # ---- the model's code, on one token -----------------------------------
    def _qkv(self, layer, h, alloc=False):
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        shape = (1, 1, -1, self.head_dim)
        q = attn.q_proj(x).view(shape).transpose(1, 2)
        k = attn.k_proj(x).view(shape).transpose(1, 2)
        v = attn.v_proj(x).view(shape).transpose(1, 2)
        q, k = self._rope(q, k, self.cos, self.sin)
        if alloc:
            self.q, self.k, self.v = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
        self.q.copy_(q)
        self.k.copy_(k)
        self.v.copy_(v)

    def _eager_pre(self, alloc=False):
        h = self.base.embed_tokens(self.ids)
        cos, sin = self.base.rotary_emb(h, self.pos)
        if alloc:
            self.cos, self.sin = torch.empty_like(cos), torch.empty_like(sin)
        self.cos.copy_(cos)
        self.sin.copy_(sin)
        self.h.copy_(h)
        self._qkv(self.layers[0], h, alloc=alloc)

    def _eager_layer(self, li):
        layer = self.layers[li]
        h = self.h + layer.self_attn.o_proj(self.a)
        h = h + layer.mlp(layer.post_attention_layernorm(h))
        if li + 1 < len(self.layers):
            self.h.copy_(h)
            self._qkv(self.layers[li + 1], h)
        else:
            logits = self.lm_head(self.base.norm(h))
            if self.logits is None:
                self.logits = torch.empty_like(logits)
            self.logits.copy_(logits)

    def _segment(self, key):
        return self._eager_pre() if key == "pre" else self._eager_layer(key)

    # ---- capture / replay -------------------------------------------------
    def _capture(self, key):
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self._segment(key)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g, pool=self.pool):
            self._segment(key)
        if self.pool is None:
            self.pool = g.pool()
        return g

    def run(self, key):
        if self.use_graphs:
            self.graphs[key].replay()
        else:
            self._segment(key)


def _graph_slots(engine) -> list[_Slot]:
    key = id(engine.model)
    if key not in _SLOTS:
        use_graphs = str(engine.device).startswith("cuda")
        if use_graphs:
            torch.cuda.synchronize()
        # The last layer's logits buffer is allocated by a first eager pass.
        slots = []
        for _ in range(engine.max_active):
            s = _Slot(engine, use_graphs=False)
            for li in range(len(s.layers)):
                s._segment(li)                     # allocates s.logits
            if use_graphs:
                try:
                    s.pool = None
                    for k in ["pre"] + list(range(len(s.layers))):
                        s.graphs[k] = s._capture(k)
                    s.use_graphs = True
                except Exception as e:  # never crash the judge: same exact maths, just eager
                    print(f"[two-clocks] CUDA graph capture failed ({e!r}); using eager segments")
                    s.graphs.clear()
                    use_graphs = False
                    torch.cuda.synchronize()
            slots.append(s)
        if use_graphs:
            torch.cuda.synchronize()
        _SLOTS[key] = slots
    return _SLOTS[key]


def make_engine(context, variant: Literal["optimized", "ablation", "baseline"]) -> InferenceEngine:
    return InferenceEngine(context, variant)
