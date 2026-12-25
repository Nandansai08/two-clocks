"""Drafts on Two Clocks -- benchmark adapter.

The judge imports `make_engine(context, variant)` and drives the returned object
with repeated calls to `engine.step(arrivals, emit)`.

Scheduler (all variants): FIFO admission up to 8 active requests. Each step
advances every decoding request by one token (with mechanism 3, sometimes one
more for a single request), then runs one 128-token prefill chunk for the
oldest request still in prefill. 128 is the oracle's chunk size;
other sizes change fp16 rounding (measured in diag.py), so we never change it.

Mechanism: CUDA-GRAPH EXACT EXECUTION (variant "optimized"). On a T4, a forward
of this 1.5B model through Transformers spends a large share of its time in
Python and kernel launches rather than in GPU maths. The engine runs exactly
the oracle's kernels, on exactly the oracle's tensor shapes, so every token is
bit-identical. What changes is how those kernels are launched:

  * every fixed-shape part of a forward (embedding, RoPE, norms, all
    projections, MLP, LM head) is recorded once into CUDA graphs and replayed;
  * only the KV-cache append and the attention over the growing cache run
    eagerly, with the same attention function and mask the model itself uses.

This is applied to both clocks:
  * decode: one graph set per active slot (shape [1, 1, H]), see _graph_decode;
  * prefill: one graph set per chunk length 1..128 (shape [1, n, H]), see
    _graph_prefill. Full chunks always use n = 128; the last chunk of a prompt
    uses its own length, so non-aligned and very short prompts are covered too.

If graph capture fails, the engine runs the same segments eagerly (decode) or
falls back to the model's own forward (prefill). It stays exact, just slower.

Mechanism 2: EXACT PREFIX REUSE. The oracle prefills each prompt alone in
128-token chunks, so the KV rows (and last-position logits) of chunk c depend
only on the tokens up to the end of chunk c. A request whose prompt starts with
the same full chunks as an earlier request in this replay copies those rows; an
identical prompt copies the earlier request's committed tokens and, if it needs
more, continues from a copy of that request's KV state. See _reuse_chunks and
_follow. All of this state is per engine, so every replay starts empty.

Mechanism 3: DRAIN ONE. While requests are queued, a step that runs no prefill
chunk and has a free decode slot gives one extra token to the decoding request
closest to its budget, so a slot frees sooner. Admission stays FIFO. The extra
decode is the ordinary per-request decode, so it stays exact. See _drain_one.

Batching requests into one padded forward is faster still but NOT fp16-exact
(stress.py found flipped tokens), and diag.py showed that even batched GEMMs and
batched RMSNorm change rounding on the T4. That is why requests are not batched.

Variants (see VARIANTS):
  * "optimized"       -- graph decode + graph prefill + prefix reuse (submitted).
  * "ablation"        -- mechanism 1 off: one model forward per decoding request
                         and per prefill chunk, prefix reuse still on.
  * "no-prefix-cache" -- mechanism 2 off: graphs on, no reuse.
  * "no-drain"        -- mechanism 3 off: graphs and reuse on, plain FIFO steps.
  * "decode-graphs"   -- earlier version: graph decode, model prefill, no reuse.
  * "hybrid"        -- experiment: per-row attention + batched-GEMM MLP (exact, ~1.25x).
  * "padded"        -- experiment only: one left-padded forward for all decoders.
                       Fast, but NOT fp16-exact (stress.py found flipped tokens).
  * "baseline"      -- reference engine from the problem statement (practice only).

Per-step counters: set TWO_CLOCKS_TRACE=1 (or call engine.enable_trace()) and the
engine records, for every step, which requests it decoded, which prefill chunk
it ran and how ("graph" = replayed from CUDA graphs, "segments" = the same code
run eagerly, e.g. on CPU, "model" = the model's own forward), and the time of
each phase. Tracing adds a GPU synchronisation per phase, so the timed practice runs
leave it off; driver.py records one extra traced replay per variant instead.
"""
from __future__ import annotations

import inspect
import os
import time
from typing import Callable, Literal
from weakref import WeakKeyDictionary

import torch
from transformers.cache_utils import DynamicCache

CHUNK = 128   # prefill chunk size; equal to the oracle's, never changed

# variant -> (decode path, prefill path, prefix reuse)
#   decode:  "single" = one model forward per request (reference behaviour)
#            "graph"  = per-request exact decode replayed from CUDA graphs
#            "exact"  = hybrid batched decode (experiment), see _exact_batched_decode
#            "padded" = one left-padded forward for all requests (NOT fp16-exact)
#   prefill: "model"  = one model forward per chunk (reference behaviour)
#            "graph"  = the same chunk replayed from CUDA graphs, see _graph_prefill
#   prefix reuse: True = reuse full 128-token chunks and repeated prompts seen
#            earlier in this replay, see _reuse_chunks and _follow
#   drain:   True = while requests wait for a slot, a step that runs no prefill
#            chunk and has a free decode slot gives one extra token to the
#            decoding request closest to its budget, see _drain_one
VARIANTS = {
    "optimized": ("graph", "graph", True, True),
    "ablation": ("single", "model", True, True),            # mechanism 1 (CUDA graphs) off
    "no-prefix-cache": ("graph", "graph", False, True),     # mechanism 2 (prefix reuse) off
    "no-drain": ("graph", "graph", True, False),            # mechanism 3 (drain) off
    "decode-graphs": ("graph", "model", False, False),
    "hybrid": ("exact", "model", False, False),
    "padded": ("padded", "model", False, False),
    "baseline": ("single", "model", False, False),
}


class _Req:
    """Mutable per-request state kept inside the engine."""

    __slots__ = ("rid", "prompt_ids", "output_tokens", "cache", "prefilled", "produced",
                 "next_in", "done", "tokens", "chunk_tok", "chunk_keys", "leader")

    def __init__(self, rid: str, prompt_ids: list[int], output_tokens: int):
        self.rid = rid
        self.prompt_ids = prompt_ids
        self.output_tokens = output_tokens
        self.cache = DynamicCache()   # this request's private KV state
        self.prefilled = 0            # prompt tokens already pushed into the cache
        self.produced = 0             # committed output tokens so far
        self.next_in = None           # token id to feed on the next decode step
        self.done = False
        self.tokens: list[int] = []   # committed output tokens
        self.chunk_tok: dict = {}     # full chunk index -> argmax at its last position (GPU tensor)
        self.chunk_keys = None        # hash chain of the full prompt chunks (prefix reuse)
        self.leader = None            # earlier request with the identical prompt, if following one

    @property
    def in_prefill(self) -> bool:
        return self.leader is None and self.prefilled < len(self.prompt_ids)

    @property
    def decoding(self) -> bool:
        # Prefill finished, first token already emitted, more tokens owed.
        return (self.leader is None and not self.in_prefill and self.next_in is not None
                and self.produced < self.output_tokens)


class InferenceEngine:
    def __init__(self, context, variant: str):
        self.model = context.target
        self.device = context.device
        self.eos_id = context.eos_id
        self.max_active = min(8, int(getattr(context, "max_active", 8)))
        if self.max_active < 1:
            raise ValueError("max_active must be positive")
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {sorted(VARIANTS)}")
        self.variant = variant
        self.decode_mode, self.prefill_mode, self.prefix_cache, self.drain = VARIANTS[variant]

        # Read with defaults, so a stand-in model (e.g. an adapter check that only
        # implements forward) still gets an engine; only the graph paths need these.
        cfg = getattr(self.model, "config", None)
        heads = getattr(cfg, "num_attention_heads", 1) or 1
        self.n_layers = getattr(cfg, "num_hidden_layers", 0)
        self.kv_heads = getattr(cfg, "num_key_value_heads", heads)
        self.head_dim = getattr(cfg, "head_dim", None) or getattr(cfg, "hidden_size", 0) // heads

        # Newer transformers renamed `past_key_values` to `cache`; support both
        # so the same file runs on the judge's pinned 5.15.1 and on newer builds.
        try:
            params = inspect.signature(getattr(self.model, "forward", self.model)).parameters
        except (TypeError, ValueError):
            params = {}
        self._cache_kw = "cache" if "cache" in params else "past_key_values"

        # The graph paths re-run Qwen2ForCausalLM.forward's own code segment by
        # segment. They are used only when the target really runs that code: a
        # model that is not a Qwen2ForCausalLM, or a subclass with its own
        # forward(), goes through its forward() (same scheduler, no graphs).
        uses_segments = self.decode_mode == "graph" or self.prefill_mode == "graph"
        if uses_segments and not _segments_supported(self.model):
            print(f"[two-clocks] {type(self.model).__name__} does not run Qwen2ForCausalLM.forward; "
                  "using the model's own forward", flush=True)
            if self.decode_mode == "graph":
                self.decode_mode = "single"
            if self.prefill_mode == "graph":
                self.prefill_mode = "model"

        # Graphs are built once per process (like compiled code), before any
        # timing: the judge's warmup call to make_engine pays for them.
        with torch.inference_mode():
            if self.decode_mode == "graph" and _graph_slots(self) is None:
                self.decode_mode = "single"   # slots could not be built: same maths via the model
            if self.prefill_mode == "graph" and _prefill_slots(self) is None:
                self.prefill_mode = "model"   # capture failed: same maths via the model

        self.queue: list[_Req] = []       # arrived but no free active slot yet
        self.active: list[_Req] = []      # being worked on now (at most max_active)
        # Prefix reuse state. It holds only inputs seen in THIS replay and starts
        # empty with every make_engine call, as the rules require.
        self.chunk_index: dict = {}       # chunk hash chain key -> request that computed that chunk
        self.prompt_index: dict = {}      # full prompt -> request whose output stream can be shared
        self._events: list = []           # reuse events for the per-step trace
        trace_env = os.environ.get("TWO_CLOCKS_TRACE", "").strip().lower()
        self.trace: list[dict] | None = [] if trace_env in ("1", "true", "yes", "on") else None
        self._t0 = time.perf_counter()

    def enable_trace(self) -> None:
        self.trace = []
        self._t0 = time.perf_counter()

    # ------------------------------------------------------------------ step
    @torch.inference_mode()
    def step(self, arrivals: list[dict], emit: Callable[[str, int], None]) -> None:
        for a in arrivals:
            r = _Req(a["request_id"], list(a["prompt_ids"]), int(a["output_tokens"]))
            if r.output_tokens > 0:           # a request owed no tokens is already complete
                self.queue.append(r)

        # Admit in arrival order up to the active cap.
        self._admit(emit)

        if not self.active:
            return

        tracing = self.trace is not None
        if tracing:
            t_start = self._sync_now()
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
        # --- 1a. one extra token for the request closest to finishing -------
        extra = self._drain_one(decoders, emit) if self.drain else None
        # --- 1b. requests repeating an earlier prompt copy its tokens -------
        followed = {}
        for r in self.active:
            if r.leader is not None and not r.done:
                followed[r.rid] = self._follow(r, emit)
        if tracing:
            t_decoded = self._sync_now()

        # --- 2. one prefill chunk for the oldest request still in prefill --
        chunk_info = None
        for r in [r for r in self.active if r.in_prefill]:
            if self.prefix_cache:
                self._reuse_chunks(r, emit)   # chunks another request already computed
                if not r.in_prefill:
                    continue                  # fully covered: try the next request
            start = r.prefilled
            end = min(start + CHUNK, len(r.prompt_ids))
            if self.prefill_mode == "graph":
                self._graph_prefill(r, start, end, emit)
                path = "graph" if _prefill_slots(self)[end - start].use_graphs else "segments"
            else:
                self._prefill_chunk(r, start, end, emit)
                path = "model"
            chunk_info = dict(rid=r.rid, start=start, tokens=end - start, path=path,
                              first_token=not r.in_prefill)
            break
        if tracing:
            t_end = self._sync_now()

        # Retire finished requests, then backfill from the queue.
        self.active = [r for r in self.active if not r.done]
        self._admit(emit)
        if tracing:
            self.trace.append(dict(
                t_ms=round(t_start, 3), decoded=[r.rid for r in decoders],
                decode_ms=round(t_decoded - t_start, 3), extra=extra, followed=followed, prefill=chunk_info,
                prefill_ms=round(t_end - t_decoded, 3), reuse=self._events,
                active=len(self.active), queued=len(self.queue)))
        self._events = []

    def _admit(self, emit) -> None:
        while self.queue and len(self.active) < self.max_active:
            r = self.queue.pop(0)
            self.active.append(r)
            if self.prefix_cache:
                self._on_admit(r, emit)

    # ---------------------------------------------------------------- drain
    # Mechanism 3. Under a burst, requests that wait for a slot spend almost all
    # of their TTFT in the queue, and a slot frees only when an active request
    # has committed its whole budget. So while the queue is not empty, the
    # decoding request with the fewest tokens left gets one extra decode in this
    # step, and its slot frees sooner. The extra decode is the same per-request
    # decode (same kernels, same shapes), so the output stays exact, and the
    # rules allow up to 8 commits per request per step.
    # It runs only in a step with no prefill chunk and fewer than max_active
    # decoders. Such a step does at most max_active decodes, which a step without
    # the drain can also do, so the drain never makes the longest step longer.
    def _drain_one(self, decoders: list[_Req], emit) -> str | None:
        if not self.queue or len(decoders) >= self.max_active:
            return None
        if any(r.in_prefill for r in self.active):
            return None
        live = [r for r in decoders if r.decoding]
        if not live:
            return None
        r = min(live, key=lambda x: x.output_tokens - x.produced)   # ties: admitted first
        if self.decode_mode == "graph":
            self._graph_decode([r], emit)
        else:
            self._single_decode(r, emit)
        return r.rid

    # --------------------------------------------------------- prefix reuse
    # Mechanism 2. The oracle prefills every prompt alone in 128-token chunks, so
    # the KV rows and the last-position logits of chunk c depend only on the
    # tokens up to the end of chunk c. If an earlier request in this replay has
    # the same tokens up to the end of chunk c, its rows are exactly what this
    # request would compute: they are copied instead of recomputed. Only FULL
    # chunks are shared, because a shorter last chunk has a different shape.
    # A prompt identical to an earlier one has an identical greedy output, so it
    # copies the earlier request's committed tokens (at most 8 per step), and
    # continues decoding from that request's KV state if it needs more tokens.
    def _on_admit(self, r: _Req, emit) -> None:
        key = tuple(r.prompt_ids)
        lead = self.prompt_index.get(key)
        if lead is not None:
            r.leader = lead
            r.prefilled = len(r.prompt_ids)
            self._events.append(dict(rid=r.rid, kind="follow", source=lead.rid))
            return
        self.prompt_index[key] = r
        self._reuse_chunks(r, emit)

    def _chunk_keys(self, r: _Req) -> list:
        if r.chunk_keys is None:
            keys, h, p = [], None, r.prompt_ids
            for c in range(len(p) // CHUNK):
                h = hash((h, tuple(p[c * CHUNK:(c + 1) * CHUNK])))
                # Equal prompt slices alone cannot rule out a hit on this
                # request's own earlier, shorter KV state after a collision.
                keys.append((c, h))
            r.chunk_keys = keys
        return r.chunk_keys

    def _reuse_chunks(self, r: _Req, emit) -> None:
        if r.leader is not None or not r.in_prefill or r.prefilled % CHUNK:
            return
        keys = self._chunk_keys(r)
        donor, k = None, r.prefilled // CHUNK
        while k < len(keys):
            d = self.chunk_index.get(keys[k])
            end = (k + 1) * CHUNK
            if d is None or d.prompt_ids[:end] != r.prompt_ids[:end]:   # also guards hash collisions
                break
            donor, k = d, k + 1
        if donor is None:
            return
        end = k * CHUNK
        r.cache = _copy_cache(donor.cache, self.n_layers, end)
        self._events.append(dict(rid=r.rid, kind="chunks", source=donor.rid, start=r.prefilled, tokens=end - r.prefilled))
        r.prefilled = end
        if not r.in_prefill:
            # The whole prompt is full chunks the donor computed: its first token
            # is the argmax the donor saw at the end of that chunk.
            self._commit(r, int(donor.chunk_tok[k - 1].item()), emit)

    def _remember_chunk(self, r: _Req, start: int, end: int, logits_row: torch.Tensor) -> None:
        if self.prefix_cache and end - start == CHUNK:
            c = start // CHUNK
            r.chunk_tok[c] = torch.argmax(logits_row, dim=-1)    # stays on the GPU, no sync
            self.chunk_index.setdefault(self._chunk_keys(r)[c], r)

    def _follow(self, r: _Req, emit) -> int:
        lead, n = r.leader, 0
        while n < 8 and r.produced < r.output_tokens and r.produced < len(lead.tokens):
            self._commit(r, lead.tokens[r.produced], emit)
            n += 1
        if not r.done and lead.done and r.produced == len(lead.tokens):
            # The leader stopped earlier: continue from its exact KV state. Its
            # cache holds the prompt and every token but the last, which is the
            # next input -- the same state the oracle would have here.
            r.cache = _copy_cache(lead.cache, self.n_layers)
            r.leader = None
            self.prompt_index[tuple(r.prompt_ids)] = r
            self._events.append(dict(rid=r.rid, kind="fork", source=lead.rid, at=r.produced))
        return n

    def _sync_now(self) -> float:
        if str(self.device).startswith("cuda"):
            torch.cuda.synchronize()
        return (time.perf_counter() - self._t0) * 1000.0

    # -------------------------------------------------------------- prefill
    def _prefill_chunk(self, r: _Req, start: int, end: int, emit) -> None:
        """Reference prefill: one model forward for prompt[start:end]."""
        ids = torch.tensor([r.prompt_ids[start:end]], dtype=torch.long, device=self.device)
        pos = torch.arange(start, end, device=self.device).unsqueeze(0)
        out = self.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                         **{self._cache_kw: r.cache})
        r.prefilled = end
        self._remember_chunk(r, start, end, out.logits[:, -1, :])
        if not r.in_prefill:
            # Last chunk: the first committed token is the argmax here.
            tok = self._argmax(out.logits[:, -1, :])
            self._commit(r, tok, emit)

    def _graph_prefill(self, r: _Req, start: int, end: int, emit) -> None:
        """The same chunk as _prefill_chunk, replayed from CUDA graphs.

        The slot for this chunk length holds graphs whose kernels and shapes are
        the model's own for a [1, n, H] chunk. Between them, each layer appends
        to this request's KV cache and runs attention with the causal mask the
        model would build for (n tokens after `start` cached tokens)."""
        n = end - start
        s = _prefill_slots(self)[n]
        s.ids.copy_(torch.tensor([r.prompt_ids[start:end]], dtype=torch.long))
        s.pos.copy_(torch.arange(start, end, dtype=torch.long).unsqueeze(0))
        masks = _layer_masks(self, s, r.cache, start)
        s.run("pre")
        for li, layer in enumerate(s.layers):
            s.attend(layer, li, r.cache, masks[li])
            s.run(li)
        r.prefilled = end
        self._remember_chunk(r, start, end, s.logits[:, -1, :])
        if not r.in_prefill:
            self._commit(r, self._argmax(s.logits[:, -1, :]), emit)

    # --------------------------------------------------------- single decode
    def _single_decode(self, r: _Req, emit) -> None:
        ids = torch.tensor([[r.next_in]], dtype=torch.long, device=self.device)
        pos = torch.tensor([[r.prefilled + r.produced - 1]], dtype=torch.long, device=self.device)
        out = self.model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                         **{self._cache_kw: r.cache})
        tok = self._argmax(out.logits[:, -1, :])
        self._commit(r, tok, emit)

    # ------------------------------------------------- CUDA-graph exact decode
    # Each request still runs its own decode with exactly the oracle's shapes and
    # kernels, so its numbers are bit-identical. What changes is how the kernels
    # are launched: everything with a fixed shape is replayed from CUDA graphs.
    # Only the part whose shape grows every step -- appending to the KV cache and
    # the attention over it -- runs eagerly, with the same call the model makes.
    def _graph_decode(self, reqs: list[_Req], emit) -> torch.Tensor:
        slots = _graph_slots(self)
        n = len(reqs)
        for i, r in enumerate(reqs):
            s = slots[i]
            s.ids.fill_(r.next_in)
            s.pos.fill_(r.prefilled + r.produced - 1)
            s.run("pre")
        for li, layer in enumerate(slots[0].layers):
            for i, r in enumerate(reqs):
                s = slots[i]
                s.attend(layer, li, r.cache, None)   # the model passes no mask for 1 query token
                s.run(li)
        logits = torch.cat([slots[i].logits[:, -1, :] for i in range(n)], 0)
        if emit is not None:
            toks = torch.argmax(logits, dim=-1).tolist()   # one host sync for all requests
            for r, t in zip(reqs, toks):
                self._commit(r, int(t), emit)
        return logits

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


    # --------------------------------------------------------------- helpers
    @staticmethod
    def _argmax(logits_row: torch.Tensor) -> int:
        # argmax with lowest id winning a tie == argmax of the first occurrence.
        return int(torch.argmax(logits_row, dim=-1).item())

    def _commit(self, r: _Req, tok: int, emit) -> None:
        emit(r.rid, tok)
        r.tokens.append(tok)
        r.produced += 1
        r.next_in = tok
        if r.produced >= r.output_tokens:
            r.done = True
            r.next_in = None


# --------------------------------------------------------------------------
# CUDA-graph slots. A slot holds the static buffers and graphs for ONE forward
# of n tokens. Slots hold no request state between uses (every buffer is
# rewritten each time), so they are built once per process and shared by every
# engine, like compiled code.
#   decode:  max_active slots with n = 1; a step with N decoders uses slots 0..N-1.
#   prefill: one slot for every chunk length n = 1..128 (one prefill per step).
# Graphs refer to a specific model's weights. An integer id can be recycled
# after that wrapper dies, even while its submodules are held by the slots.
_SLOTS = WeakKeyDictionary()
_PREFILL = WeakKeyDictionary()
_MASKS = WeakKeyDictionary()


def _copy_cache(src: DynamicCache, n_layers: int, end: int | None = None) -> DynamicCache:
    """A new cache holding src's first `end` positions (all if None). update()
    concatenates onto an empty cache, so the copy is contiguous, exactly like a
    cache the model built itself; src is never modified."""
    out = DynamicCache()
    for li in range(n_layers):
        k, v = src.layers[li].keys, src.layers[li].values
        if end is not None:
            k, v = k[..., :end, :], v[..., :end, :]
        out.update(k, v, li)
    return out


def _attention_fn(model):
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS
    from transformers.models.qwen2.modeling_qwen2 import eager_attention_forward
    impl = model.config._attn_implementation
    if hasattr(ALL_ATTENTION_FUNCTIONS, "get_interface"):
        return ALL_ATTENTION_FUNCTIONS.get_interface(impl, eager_attention_forward)
    return eager_attention_forward if impl == "eager" else ALL_ATTENTION_FUNCTIONS[impl]


def _layer_masks(engine, s: "_Slot", cache: DynamicCache, start: int) -> list:
    """The attention mask of every layer for a chunk of s.n tokens after `start`
    cached tokens, built exactly as Qwen2Model.forward builds it. It depends only
    on (n, start), so it is computed once and reused."""
    masks = _MASKS.setdefault(engine.model, {})
    key = (s.n, start)
    if key not in masks:
        from transformers import masking_utils
        base = engine.model.model
        # Positional arguments: (config, inputs_embeds, attention_mask, cache, position_ids),
        # the cache argument is named `past_key_values` in 5.15.1 and `cache` later.
        args = (base.config, s.h, None, cache, s.pos)
        mapping = {"full_attention": masking_utils.create_causal_mask(*args)}
        if getattr(base, "has_sliding_layers", False):
            mapping["sliding_attention"] = masking_utils.create_sliding_window_causal_mask(*args)
        types = getattr(base.config, "layer_types", None) or ["full_attention"] * engine.n_layers
        masks[key] = [mapping[types[li]] for li in range(engine.n_layers)]
    return masks[key]


class _Slot:
    """Segments of one forward of n tokens, split around the attention of each layer:
         "pre":  embed + RoPE + layer 0 norm/q/k/v
         l:      layer l o_proj + residual + MLP, then layer l+1 norm/q/k/v
                 (for the last layer: final norm + LM head on the last position)
    Each segment reproduces the model's own code line by line on [1, n, H]
    tensors, so the kernels are the oracle's. On CUDA each segment is captured
    once as a CUDA graph; on CPU it simply runs eagerly (logic tests)."""

    def __init__(self, engine, n: int, pool=None):
        from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
        self._rope = apply_rotary_pos_emb
        m = engine.model
        self.n = n
        self.base, self.lm_head = m.model, m.lm_head
        self.layers = list(self.base.layers[: engine.n_layers])
        self.head_dim = engine.head_dim
        self.attn_fn = _attention_fn(m)
        dev, dt = engine.device, m.dtype
        H = m.config.hidden_size
        self.ids = torch.zeros((1, n), dtype=torch.long, device=dev)
        self.pos = torch.zeros((1, n), dtype=torch.long, device=dev)
        self.h = torch.zeros((1, n, H), dtype=dt, device=dev)
        self.a = torch.zeros((1, n, m.config.num_attention_heads * self.head_dim), dtype=dt, device=dev)
        # Shapes/strides of q, k, v, cos, sin, logits are taken from one eager run
        # so the static copies have exactly the layout the oracle's tensors have.
        self.q = self.k = self.v = self.cos = self.sin = self.logits = None
        self._eager_pre(alloc=True)
        for li in range(len(self.layers)):
            self._eager_layer(li)                  # allocates self.logits
        self.graphs: dict = {}
        self.use_graphs = False
        self.pool = pool

    # ---- the model's code, on one chunk -----------------------------------
    def _qkv(self, layer, h, alloc=False):
        attn = layer.self_attn
        x = layer.input_layernorm(h)
        shape = (1, self.n, -1, self.head_dim)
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
            h = self.base.norm(h)
            # Qwen2ForCausalLM with logits_to_keep=1 applies the LM head to the
            # last position only. For n = 1 that slice is the tensor itself.
            logits = self.lm_head(h if self.n == 1 else h[:, -1:, :])
            if self.logits is None:
                self.logits = torch.empty_like(logits)
            self.logits.copy_(logits)

    def _segment(self, key):
        return self._eager_pre() if key == "pre" else self._eager_layer(key)

    # ---- the eager part: KV append + attention, as Qwen2Attention does it ----
    def attend(self, layer, li, cache: DynamicCache, mask):
        attn = layer.self_attn
        k_full, v_full = cache.update(self.k, self.v, li)
        out, _ = self.attn_fn(attn, self.q, k_full, v_full, mask, dropout=0.0, scaling=attn.scaling,
                              sliding_window=getattr(attn, "sliding_window", None))
        self.a.copy_(out.reshape(1, self.n, -1))

    # ---- capture / replay -------------------------------------------------
    def capture_all(self):
        for key in ["pre"] + list(range(len(self.layers))):
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side):
                for _ in range(2):
                    self._segment(key)
            torch.cuda.current_stream().wait_stream(side)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=self.pool):
                self._segment(key)
            self.graphs[key] = g
        self.use_graphs = True

    def run(self, key):
        if self.use_graphs:
            self.graphs[key].replay()
        else:
            self._segment(key)


def _segments_supported(model) -> bool:
    """True if `model` runs Qwen2ForCausalLM.forward unchanged, the code _Slot copies."""
    try:
        from transformers import Qwen2ForCausalLM
    except Exception:
        return False
    return isinstance(model, Qwen2ForCausalLM) and type(model).forward is Qwen2ForCausalLM.forward


def _graph_slots(engine) -> list[_Slot] | None:
    """Decode slots (n = 1). Each slot has its own memory pool. Returns None if
    the slots could not be built, so the engine uses the model's forward."""
    key = engine.model
    if len(_SLOTS.get(key, ())) < engine.max_active:
        on_cuda = str(engine.device).startswith("cuda")
        t = time.perf_counter()
        slots = list(_SLOTS.get(key, ()))
        try:
            for _ in range(len(slots), engine.max_active):
                s = _Slot(engine, 1, pool=torch.cuda.graph_pool_handle() if on_cuda else None)
                if on_cuda:
                    try:
                        s.capture_all()
                    except Exception as e:  # never crash the judge: same exact maths, just eager
                        print(f"[two-clocks] decode graph capture failed ({e!r}); using eager segments")
                        s.graphs.clear()
                        s.use_graphs = on_cuda = False
                        torch.cuda.synchronize()
                slots.append(s)
        except Exception as e:  # never crash the judge: fall back to the model's forward
            print(f"[two-clocks] decode slots could not be built ({e!r}); using the model's forward")
            if str(engine.device).startswith("cuda"):
                torch.cuda.synchronize()
            return None
        if str(engine.device).startswith("cuda"):
            torch.cuda.synchronize()
        _SLOTS[key] = slots
        print(f"[two-clocks] decode slots ready in {time.perf_counter() - t:.1f} s "
              f"(graphs: {sum(s.use_graphs for s in slots)}/{len(slots)} slots)", flush=True)
    return _SLOTS[key]


def _prefill_slots(engine) -> dict[int, _Slot] | None:
    """Prefill slots for chunk lengths 1..CHUNK, sharing one memory pool (only one
    prefill chunk runs at a time and every output is copied to a static buffer).
    Returns None if capture failed, so the engine uses the model's forward."""
    key = engine.model
    if key not in _PREFILL:
        on_cuda = str(engine.device).startswith("cuda")
        pool = torch.cuda.graph_pool_handle() if on_cuda else None
        t = time.perf_counter()
        slots: dict[int, _Slot] | None = {}
        try:
            for n in range(CHUNK, 0, -1):       # largest first: the pool is sized once
                s = _Slot(engine, n, pool=pool)
                if on_cuda:
                    s.capture_all()
                slots[n] = s
            if on_cuda:
                torch.cuda.synchronize()
            print(f"[two-clocks] prefill slots 1..{CHUNK} ready in {time.perf_counter() - t:.1f} s "
                  f"(graphs: {on_cuda})", flush=True)
        except Exception as e:  # never crash the judge: fall back to the model's forward
            print(f"[two-clocks] prefill graph capture failed ({e!r}); using the model's forward")
            slots = None
            if on_cuda:
                torch.cuda.synchronize()
        _PREFILL[key] = slots
    return _PREFILL[key]


def make_engine(context, variant: Literal["optimized", "ablation", "baseline"]) -> InferenceEngine:
    return InferenceEngine(context, variant)
