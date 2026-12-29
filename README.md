# Drafts on Two Clocks

IICPC Hackathon '26, Algorithmic Inference & LLM Theory track. Author: **Nandan**
([Nandansai08](https://github.com/Nandansai08)).

This is an inference engine for Qwen2.5-1.5B (FP16, one Colab T4). It shortens two
waits:

- **time to first token (TTFT)**, how long a new request waits for its first token;
- **worst gap**, the longest pause in a request that is already streaming.

Every token it emits is identical to the greedy output of the reference engine.

The engine never changes *what* is computed for a request. It uses three mechanisms:

1. **CUDA-graph exact execution.** This changes *how the work is launched*. Every
   fixed-shape part of a forward pass is recorded once as a CUDA graph and replayed.
   Only the KV-cache append and the attention over the growing cache run as normal
   PyTorch calls. This applies to both clocks, decode and prefill.
2. **Exact prefix reuse.** This skips work already done earlier in the same replay. A
   prompt that starts with the same full 128-token chunks as an earlier prompt copies
   those KV rows instead of recomputing them. A prompt identical to an earlier one copies
   that request's tokens.
3. **Drain one.** While requests wait for a slot, a step that runs no prefill chunk and
   has a free decode slot gives one extra token to the running request closest to its
   budget. Its slot frees sooner, so the queue moves sooner. Admission stays FIFO.

## Contents

1. [Quick start](#quick-start)
2. [Reproduce `results/practice.json`](#reproduce-resultspracticejson-one-command)
3. [Repository layout](#repository-layout)
4. [How one step works](#how-one-step-works)
5. [Why the output stays exact](#why-the-output-stays-exact)
6. [Mechanism 1: CUDA-graph exact execution](#mechanism-1-cuda-graph-exact-execution)
7. [Mechanism 2: exact prefix reuse](#mechanism-2-exact-prefix-reuse)
8. [Mechanism 3: drain one](#mechanism-3-drain-one)
9. [Variants](#variants)
10. [Measuring and testing](#measuring-and-testing)
11. [Results](#results)
12. [What we tried that did not work](#what-we-tried-that-did-not-work)
13. [Official Qwen canary](#official-qwen-canary)
14. [Known limits](#known-limits)
15. [Environment](#environment)
16. [Contributions](#contributions)

## Quick start

Use a Colab runtime with a **T4 GPU** (Runtime → Change runtime type; check with
`nvidia-smi`). From a fresh runtime:

```bash
!git clone https://github.com/Nandansai08/two-clocks.git /content/two-clocks
%cd /content/two-clocks
!bash run_practice.sh
```

The same steps are in [`colab_reproduce.ipynb`](colab_reproduce.ipynb) (File → Upload notebook in Colab).

Or, from the repo root:

```bash
bash run_practice.sh        # install, tokenize the public inputs, run the practice experiment
python live_check.py        # rehearsal of the live check: mini-trace, exactness, timestamps
```

The judge's adapter is `submission.py`, which exports `make_engine(context, variant)`.
The variants that count are `optimized` and `ablation`.

## Reproduce `results/practice.json` (one command)

```bash
bash run_practice.sh
```

On a Colab T4 this does four things (the script works from any directory):

1. installs the pinned environment (`benchmark/setup_t4.py`, unchanged from the kit);
2. tokenizes the public workloads into `public-inputs.json` (`benchmark/prepare_inputs.py`);
3. runs `driver.py`, which replays Burst and Pressure for **baseline, optimized and
   ablation**, three timed trials each, and checks every token against a
   single-request oracle;
4. runs `summarize.py`, which recomputes the medians from the raw file alone and writes
   `results/practice-summary.json`.

It writes three files:

| File | Contents |
| --- | --- |
| `results/practice.json` | The required raw output: per trial `token_ids`, `scheduled_arrival_ms`, `commit_ms`, `peak_allocated_mib` |
| `results/summary.json` | Per variant: exact-request fraction, makespan, p95 TTFT, p95 worst gap, peak MiB (median of 3) |
| `results/trace.json` | One extra traced replay per variant: the engine's per-step counters (see [Per-step counters](#per-step-counters)) |

The driver follows the kit's practice protocol:

- it warms up first with 32 × token 17 and 160 × token 21, 3 tokens each;
- it creates a fresh engine per trial and resets the peak memory statistics;
- it releases requests at their scheduled times on a monotonic clock;
- it fires the Pressure trigger on the first 4th-token commit of a steady stream;
- it stops when every request has its full budget.

## Repository layout

| Path | What it is |
| --- | --- |
| `submission.py` | The judge adapter and the whole engine: scheduler, CUDA-graph decode and prefill, reference paths |
| `driver.py` | Practice replay driver: warmup, timed replays, oracle, exactness check, metrics, traces |
| `live_check.py` | Rehearsal of the live technical check (mini-trace, exactness, timestamp table, scheduler steps) |
| `stress.py` | Exactness over random traces inside the official envelope (T4) |
| `diag.py` | Bit-identity and speed of each building block on the T4 (batched ops, chunk sizes, graph decode, graph prefill) |
| `tests/` | CPU logic tests on a tiny random Qwen2 and stand-in models (no downloads) |
| `profile_burst.py` | T4 profile of the slowest Burst request: queue wait, phases, kernel launch overlap |
| `run_practice.sh` | The one-command reproduction |
| `summarize.py` | Recomputes every report metric from a raw results file (no GPU needed) |
| `judge_checks.py` | T4 checks for open judge questions: warmup cost, first-token logits convention |
| `canary_check.py` | T4 check against the organisers' official Qwen canary, with engine init and warmup times |
| `results/` | `practice.json` (required), `summary.json`, `trace.json` |
| `benchmark/`, `public-workloads.json`, `adapter-canary.json` | From the kit, unchanged |
| `public-oracle.json` | The organisers' official Qwen canary (shared 21 Dec), unchanged |
| `report.pdf` | Hand-typed project report (Nandan writes it; added before submission) |

### Where to look in `submission.py`

| What | Where |
| --- | --- |
| Variant table (which path each variant uses) | `VARIANTS` |
| One engine step (admission, decode, prefill, retire) | `InferenceEngine.step` |
| Reference prefill and decode (one model forward) | `_prefill_chunk`, `_single_decode` |
| CUDA-graph decode | `_graph_decode` |
| CUDA-graph prefill | `_graph_prefill`, `_layer_masks` |
| Prefix reuse (chunks and repeated prompts) | `_on_admit`, `_reuse_chunks`, `_remember_chunk`, `_follow`, `_copy_cache` |
| Graph segments (the model's code split around attention) | `_Slot` |
| Building the graphs once per process | `_graph_slots` (decode), `_prefill_slots` (prefill) |
| Experiments that are kept for the report | `_batched_decode` (padded), `_exact_batched_decode` (hybrid) |

## How one step works

The judge calls `engine.step(arrivals, emit)` again and again. Each call does this:

```
step(arrivals, emit)
 ├─ queue the new arrivals; admit FIFO while fewer than 8 are active
 │     (on admission: an identical earlier prompt makes this request a follower;
 │      otherwise it copies any full chunks an earlier request already computed)
 ├─ 1.  DECODE  every request that has finished its prompt gets exactly one new token
 ├─ 1a. DRAIN   if requests are queued, no request is in prefill and fewer than 8
 │              decoded: one more token for the request closest to its budget
 ├─ 1b. FOLLOW  each follower emits the tokens its leader has committed (≤ 8 per step)
 ├─ 2.  PREFILL the oldest request still reading its prompt first copies any newly
 │              available chunks, then runs one chunk of up to 128 tokens; if that was
 │              its last chunk, its first token is emitted now
 └─ retire requests that have their full budget, and admit from the queue
```

- **Decode comes first**, so a streaming request never waits behind a long prompt for
  more than one chunk. That bounds the worst gap.
- **One chunk per step** keeps that bound small. A longer prompt takes more steps, and
  running streams keep getting tokens in between.
- **Cache ownership:** each request owns a private `DynamicCache`. Nothing is shared
  between requests, so one request can never change another's numbers.
- **Token rules:** every token is `argmax` of the logits, with the lowest id winning a
  tie. EOS is an ordinary token, so every request emits exactly `output_tokens` tokens.

Apart from prefix reuse and the drain, this schedule is the same as the reference baseline's. The rest
of the speed-up comes from how each forward is executed.

## Why the output stays exact

The oracle runs each request alone, with 128-token prefill chunks. In FP16 on a T4,
**changing a matrix's shape changes the rounding**: cuBLAS picks a different kernel or
tiling, and near-tied logits can flip. We measured this with `diag.py` and `stress.py`
(see [What we tried](#what-we-tried-that-did-not-work)). So the engine keeps three
things identical to the oracle:

1. **The same shapes.** Each request is computed on its own `[1, n, H]` tensors. Prefill
   chunks are always 128 tokens, and the last chunk keeps its natural length.
2. **The same kernels in the same order.** The graph segments are the model's own code
   (`Qwen2DecoderLayer`, `Qwen2RMSNorm`, `apply_rotary_pos_emb`, the LM head on the last
   position), copied line by line.
3. **The same attention.** The attention call is the model's own attention function,
   with the causal mask built by the model's own `create_causal_mask` for that chunk.

A CUDA graph replays exactly the kernels that were recorded, with the same launch
parameters, so its results are bit-identical to running them eagerly. Prefix reuse copies
rows that were produced by exactly the computation the oracle would run (see
[Mechanism 2](#mechanism-2-exact-prefix-reuse)). `diag.py` checks
logits *and* KV caches bit for bit on the T4, and `stress.py` checks whole random
traces.

## Mechanism 1: CUDA-graph exact execution

On a T4, a forward of this model through Transformers spends much of its time in Python
and kernel launches, not in GPU maths. A 1-token decode issues several hundred small
kernel launches.

A forward of `n` tokens is split into **segments around each layer's attention**:

| Segment | Contents | How it runs |
| --- | --- | --- |
| `"pre"` | embedding, RoPE (cos/sin), layer 0 norm + q/k/v projections + rotary | CUDA graph |
| attention of layer `l` | append k/v to this request's cache, attention over the whole cache | eager, the model's own call |
| `l` | layer `l` o_proj + residual + norm + MLP + residual, then layer `l+1` norm + q/k/v | CUDA graph |
| `l = last` | ... final norm + LM head on the last position | CUDA graph |

The attention stays eager because its shape grows with every token.

One set of segments with its static buffers is a **slot** (`_Slot`). Slots are built
once per process, on the first `make_engine` call, which is the warmup. They hold no
request state between uses, the way compiled code holds none.

- **Decode slots:** 8 slots with `n = 1`. A step with `N` decoding requests uses slots
  `0..N-1`, each with its own memory pool.
- **Prefill slots:** one slot for every chunk length `n = 1..128`. Full chunks use
  `n = 128`. The last chunk of a non-aligned or short prompt uses its own length. Only
  one prefill runs at a time, so all prefill slots share one memory pool.

If graph capture fails for any reason, the engine prints a message. Decode then runs the
same segments eagerly, and prefill uses the model's forward. Both are still exact, only
slower. If the slots cannot be built at all, decode uses the model's forward too.

The segments copy the code of `Qwen2ForCausalLM.forward`. So they are used only when the
target is a `Qwen2ForCausalLM` that runs that forward unchanged. Any other model (for
example a stand-in for the kit's `adapter-canary.json`, or a subclass with its own
`forward()`) goes through its own forward on every variant, with the same scheduler.
`tests/test_adapter.py` runs the adapter canary that way and expects `[5, 2, 0, 7]`.

### Why this helps both clocks

- **Worst gap (Pressure):** a stall is one step, which is the decode of every running
  stream plus one prefill chunk. Both parts get cheaper.
- **TTFT (Burst):** a request's first token waits for its prefill chunks and for the
  decode steps of earlier requests. Both get cheaper. The queued requests (more than 8)
  wait for slots to free up, so faster decode also brings their first token forward.

## Mechanism 2: exact prefix reuse

The rules allow reusing prefixes of inputs already seen in the current replay. The
oracle prefills each prompt alone, in 128-token chunks. So the KV rows of chunk `c`, and
the logits at its last position, depend only on the tokens up to the end of chunk `c`. If
an earlier request in this replay had the same tokens up to there, its rows are exactly
what this request would compute.

- **Shared full chunks** (`_reuse_chunks`). Each request's full chunks get a hash chain,
  and `chunk_index` maps each hash to the request that computed that chunk. A new or
  prefilling request copies the longest run of matching chunks into a fresh cache. The
  tokens are compared as well as the hashes. If the whole prompt is covered, its first
  token is the argmax the earlier request saw at the end of that chunk. That argmax is
  saved on the GPU when the chunk runs, so no extra sync is needed.
- **Only full chunks are shared.** A shorter last chunk has a different matrix shape, so
  it would not be bit-identical. For example, a 300-token prompt can reuse 256 tokens
  from a 512-token prompt, but a 128-token prompt cannot take its rows from inside a
  longer prompt's partial chunk.
- **Repeated prompts** (`_on_admit`, `_follow`). An identical prompt has an identical
  greedy output. The new request becomes a *follower*: each step it commits the tokens
  its leader has already committed, at most 8 per step as the rules require. If it needs
  more tokens than the leader produced, it continues from a copy of the leader's KV
  state. That state holds the prompt and every token but the last, which is the next
  input, the same state the oracle would have at that point.
- **Copies, never shared references** (`_copy_cache`). Each copy is a contiguous cache of
  its own, built the same way the model builds one. The source cache is never modified.

All of this state lives in the engine object. A new `make_engine` call starts with
nothing, as the rules require. Nothing is carried between trials.

In the public practice traces, every prompt is built from one of eight topic texts, so:

- `b8` repeats `b0` and `b10` repeats `b2`, so both are followers;
- `b9` is the first 256 tokens of `b1` and `b11` is the first 128 of `b3`, so both get
  their first token with no prefill;
- in Pressure, `p2`–`p5` each start with a steady stream's 128-token prompt.

## Mechanism 3: drain one

In Burst, the requests that arrive after the first eight spend almost all of their TTFT
waiting for a slot. With prefix reuse, several of them (`b8`–`b11`) need no prefill at
all, so their first token comes as soon as they are admitted. A slot frees only when a
running request has committed its whole budget.

So while the queue is not empty, `_drain_one` gives one extra decode to the running
request with the fewest tokens left. Its slot frees sooner, and the next request in the
queue is admitted sooner.

- **Exact.** The extra token is the same per-request decode as every other token, with
  the same kernels and shapes.
- **Within the rules.** The rules allow up to 8 commits per request per `step` call. The
  drain adds at most one.
- **It never makes the longest step longer.** It runs only in a step with no prefill
  chunk and fewer than 8 decoders, so that step does at most 8 decodes. A step without the
  drain can already do 8 decodes, or 7 plus a prefill chunk. So the drain cannot raise the
  worst gap, the Pressure metric, above what the longest plain step already allows.
- **Simulated before adoption.** A replay of the public traces with the engine's own
  scheduling logic on a simulated clock, using the T4 per-operation costs from
  `results/trace.json` (20.3 ms per decode, 31.5 ms per prefill chunk), gave Burst p95
  TTFT 3612 ms without the drain (the T4 measured 3606 ms) and 3266 ms with it. The
  Pressure worst gap was unchanged. These are simulated numbers; see
  [Results](#results) for the T4 measurement (3649 → 3284 ms).
- An uncapped version (an extra token in every step with a queue) gained a little more
  on Burst (3225 ms simulated) but made the longest step 20 ms longer, which could raise
  the worst gap on other traces, so it was not used.

## Variants

| Variant | Decode | Prefill | Prefix reuse | Use |
| --- | --- | --- | --- | --- |
| `optimized` | CUDA graphs | CUDA graphs | on | the submitted engine |
| `ablation` | one model forward per request | one model forward per chunk | on | mechanism 1 (CUDA graphs) switched off, everything else unchanged |
| `no-prefix-cache` | CUDA graphs | CUDA graphs | off | mechanism 2 switched off, everything else unchanged |
| `no-drain` | CUDA graphs | CUDA graphs | on | mechanism 3 switched off (plain FIFO steps), everything else unchanged |
| `decode-graphs` | CUDA graphs | one model forward per chunk | off | earlier version: how much the prefill graphs add |
| `hybrid` | per-request attention + batched-GEMM MLP | model forward | off | experiment: exact on the T4, about 1.25× |
| `padded` | one left-padded forward for all requests | model forward | off | experiment: about 5× per step, **not FP16-exact** |
| `baseline` | one model forward per request | one model forward per chunk | off | the kit's reference engine (practice only) |

`ablation`, `no-prefix-cache` and `no-drain` each differ from `optimized` in exactly one
mechanism. The drain is on in `ablation` and `no-prefix-cache`, and off in the older
variants and in `baseline`.

## Measuring and testing

```bash
python -m pytest -q tests                        # CPU, tiny random model, about 10 s
python driver.py --tiny --trials 1               # CPU replay of both workloads; writes results/tiny-practice.json
python stress.py --traces 20                     # T4: 20 random in-envelope traces, exactness only
python diag.py                                   # T4: bit-identity + speed of every building block
python live_check.py                             # T4: live-check rehearsal
python canary_check.py                           # T4, fresh process: official canary + init/warmup times
python driver.py --variants no-prefix-cache,decode-graphs --out results/extra-variants.json   # T4: extra variants
```

**Rule:** after any change to the engine, run `stress.py` on the T4. Every trace must be
fully exact.

The tools fail loudly. `driver.py`, `stress.py` and `live_check.py` exit with status 1 if
any token differs from the oracle, so `run_practice.sh` stops too. `replay()` also raises
if a request commits more than 8 tokens in one step, or commits before it is released.
On the T4, `stress.py` fails if a graph variant is running without its CUDA graphs
(`--allow-fallback` turns that into a warning), and it refuses to run without
`public-inputs.json` unless `--allow-random-prompts` is given.

### What the CPU tests cover

All variants are checked against the oracle with:

- 1-token prompts, and 1-, 2-, 7- and 64-token outputs;
- more than 8 queued requests;
- shared and nearly matching prefixes;
- prompt lengths around every chunk boundary (1, 127, 128, 129, 255, 256, 257, 767, 768);
- staggered arrivals;
- argmax ties (the lowest id wins);
- prefix reuse: repeated prompts with shorter, equal and longer budgets (follow, then
  continue from the leader's state), chunk-aligned prefixes, near matches and
  non-aligned shared prefixes. The KV cache after reuse is compared bit for bit with the
  same request run alone;
- the per-step counters adding up (every prompt token prefilled once, one first token per request);
- the kit's adapter canary (`adapter-canary.json`) on every judged variant, with stand-in
  models that are not a plain `Qwen2ForCausalLM`, and a fallback when the slots cannot be built;
- requests with a budget of 0 tokens, and `TWO_CLOCKS_TRACE=0` leaving tracing off;
- the driver's rule checks (at most 8 commits per request per step, no commit before release).

The CPU model is FP32, so these tests check logic. FP16 rounding is checked on the T4 by
`diag.py` and `stress.py`.

### Per-step counters

With `TWO_CLOCKS_TRACE=1` (or `true`, `yes`, `on`), or `engine.enable_trace()`, the engine
records one entry per step:

```json
{"t_ms": 812.4, "decoded": ["b0", "b1", "b2"], "decode_ms": 61.2, "followed": {"b8": 8},
 "prefill": {"rid": "b3", "start": 128, "tokens": 128, "path": "graph", "first_token": true},
 "prefill_ms": 21.7,
 "reuse": [{"rid": "b9", "kind": "chunks", "source": "b1", "start": 0, "tokens": 256}],
 "active": 8, "queued": 4}
```

`reuse` events have three kinds:

- `chunks`: KV rows copied from an earlier request;
- `follow`: the request became a follower of an identical prompt;
- `fork`: a follower continued on its own from its leader's state.

`path` is `graph` for a chunk replayed from CUDA graphs, `segments` for the same code run
eagerly (on CPU), and `model` for the model's own forward. Tracing synchronises the GPU
after each phase, so timed runs leave it off. `driver.py` adds one traced replay per
variant to `results/trace.json`, together with a summary for each one:

- milliseconds per decoded request (counting the drain's extra token);
- milliseconds per full prefill chunk;
- the longest step;
- the number of chunks that were graphed;
- the prompt tokens reused, the followers, and the tokens they copied.

## Results

Colab T4 run by Nandan on 15 Dec 2026 (torch 2.12.0+cu126, transformers 5.15.1, Qwen2.5-1.5B
at revision `8faed761`), engine with all three mechanisms. Values are medians of 3 trials
from `results/summary.json`; `python summarize.py results/practice.json` recomputes them
from the raw file.

| Workload | Variant | Exact (min of 3) | Makespan (ms) | p95 TTFT (ms) | p95 worst gap (ms) | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 1.0 | 11521 | 8265 | – | 3044 |
| Burst | optimized | 1.0 | 5348 | 3264 | – | 3446 |
| Burst | ablation | 1.0 | 9573 | 5390 | – | 3446 |
| Pressure | baseline | 1.0 | 13416 | 12037 | 422 | 3446 |
| Pressure | optimized | 1.0 | 7939 | 6832 | 182 | 3548 |
| Pressure | ablation | 1.0 | 13304 | 11320 | 396 | 3548 |

- Optimized vs baseline: Burst p95 TTFT is 2.53× lower, and the Pressure p95 worst gap is
  2.32× lower. Both makespans and the Pressure p95 TTFT are inside the 125% guards.
- Exactness checks on the same T4:
  - `stress.py`: 20/20 random traces fully exact (`results/stress.json`), and 12/12
    adversarial and tail-length traces fully exact (`stress.py --adversarial --all-tails`,
    `results/stress-edges.json`): near-tied first tokens, shared and forked prefixes, all
    eight decode slots busy, repeated prompts under Pressure, and every final-chunk length
    1–128 after a full chunk.
  - `diag.py --coverage`: all 8 decode slots and all 128 prefill lengths were captured as
    CUDA graphs. Graph decode is bit-identical for every decoder count 1–8, and graph
    prefill is bit-identical at every prompt length 1–5, 77, 127–256, 300, 513, 640, 767
    and 768 (`results/diag.json`).
  - `live_check.py`: every request exact, 4/4 burst and 6/6 pressure (`results/live-check.json`).
- Peak MiB includes the CUDA graphs captured once per process. Variants that run after
  `optimized` keep those graphs allocated, so their peak is higher too.
- The 14 Dec run, before mechanism 3, measured Burst p95 TTFT 3606 ms and Pressure worst
  gap 182 ms for `optimized`.

Mechanism 3 on and off, same T4 session, 5 trials each (`results/drain-ab.summary.json`):

| Workload | Variant | Exact (min of 5) | Makespan (ms) | p95 TTFT (ms) | p95 worst gap (ms) | p95 TTFT range over 5 trials (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | no-drain | 1.0 | 5401 | 3649 | – | 3629–3702 |
| Burst | optimized | 1.0 | 5370 | 3284 | – | 3267–3288 |
| Pressure | no-drain | 1.0 | 7957 | 6850 | 181 | 6839–6864 |
| Pressure | optimized | 1.0 | 7953 | 6848 | 181 | 6844–6850 |

The drain cuts Burst p95 TTFT by 10%, and the two ranges do not overlap. The Pressure
worst gap and makespan are unchanged, as the cap intends. The simulation in
[Mechanism 3](#mechanism-3-drain-one) predicted 3612 → 3266 ms.

Per-step counters from the traced replays (`results/trace.json`):

| Workload | Variant | Decode ms per request-token | ms per full 128-token prefill chunk | Prefill chunks run | Prompt tokens reused | Tokens copied by followers | Longest step (ms) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 37.4 | 38.4 | 30 | 0 | 0 | 410 |
| Burst | optimized | 20.4 | 31.6 | 22 | 384 | 48 | 178 |
| Burst | ablation | 38.7 | 37.7 | 22 | 384 | 48 | 400 |
| Pressure | baseline | 37.6 | 37.1 | 52 | 0 | 0 | 387 |
| Pressure | optimized | 20.9 | 31.8 | 48 | 512 | 0 | 182 |
| Pressure | ablation | 37.9 | 36.3 | 48 | 512 | 0 | 392 |

Burst's decode time includes the 5 extra tokens of the drain. Pressure ran no drain step.

`diag.py` on the T4 (`results/diag.json`, 15 Dec run):

| Measurement | Model forward | CUDA graphs |
| --- | ---: | ---: |
| Decode step, 8 requests | 280 ms | 147 ms |
| Prefill chunk, 128 tokens from position 0 | 39.6 ms | 33.7 ms |
| Prefill chunk, 128 tokens from position 640 | 34.9 ms | 33.9 ms |
| Prefill chunk, 64 tokens from position 256 | 33.7 ms | 27.3 ms |
| Prefill chunk, 5 tokens from position 0 | 40.1 ms | 20.3 ms |

One left-padded batched decode forward for 8 requests takes 58 ms, but it is not FP16-exact.
Building every prefill graph took 18.7 s, inside warmup and outside the timed replays.

## What we tried that did not work

These are negative results, measured on the Colab T4 with the pinned stack. Each one
shaped the final design.

1. **Padded batched decode: fast, exact on the practice traces, but not exact in general.**
   - In the first version, all decoding requests shared one left-padded forward, and
     prefill used adaptive 128/512-token chunks.
   - Its practice run is kept in `results/history/practice-v0-padded-decode.json`:

     | Metric | Baseline | Padded decode | Speed-up |
     | --- | ---: | ---: | ---: |
     | Burst p95 TTFT | 8180 ms | 2848 ms | 2.87× |
     | Pressure p95 worst gap | 427 ms | 109 ms | 3.91× |

     Every practice request matched the baseline.
   - But on 20 random traces inside the official envelope, only **9 of 20** were fully
     exact. The flipped tokens were mostly near-ties after very short (1–5 token)
     prompts. That run's stress output was not saved; the count is from the T4
     console output.
   - We dropped it, because exact output is required. Exactness on the two practice
     traces does not prove exactness on the private ones.
2. **Why batching breaks exactness** (`diag.py` sections B and D, `results/diag.json`).
   The single-request path is matched bit for bit only when RMSNorm, the MLP and the LM
   head run per request, or when the MLP is a `bmm` of 1-row products. The other
   combinations change the logits:
   - batched `F.linear` for the MLP or LM head: up to 0.031 per logit;
   - batched RMSNorm: up to 0.024;
   - a `bmm` LM head: 0.0078.

   Prefill chunks of 256 or 512 tokens are also not bit-identical to the oracle's 128,
   for both prompt lengths tested (129 and 256). So the chunk size is fixed at 128.
3. **Adaptive 128/512 prefill chunks added nothing measurable.** In the v0 run, the
   ablation (adaptive chunks on, padded decode off) gave Burst p95 TTFT 7601 ms against
   8180 ms for the baseline. That is within the run-to-run noise: in the current
   results, two identical engines differ by about 7%. And as item 2 shows, 512-token
   chunks are not exact anyway.
4. **Hybrid decode** (per-request attention and norms, `bmm` MLP) was exact, 20 of 20
   stress traces, but only about 1.25× faster per decode step. That was not enough.
5. **Scheduling changes.** A simulator of shortest-prompt-first and of more than one
   prefill chunk per step showed small or mixed gains, and extra chunks lengthen the
   worst gap. Prefill cost, not the order of work, was the lever.

What worked instead was to keep every request on the oracle's own kernels and remove
launch overhead with CUDA graphs (decode, then prefill), plus exact prefix reuse. See
[Results](#results).

## Open questions about the judge

`judge_checks.py` measures two things the rules leave open. Run it on a Colab T4 in a
fresh runtime (`python judge_checks.py`); it writes `results/judge-checks.json`.

- **Warmup cost.** The CUDA graphs are captured inside `make_engine()`, which the judge
  calls for warmup, outside the timed replays. If the judge starts a new process per
  trace, each trace pays this again. The script reports the capture time and peak
  memory, and whether a first use of a new prompt length costs extra.
- **First-token logits.** This engine applies the LM head to the last prompt position
  only (`logits_to_keep=1`), as does Hugging Face `generate()` by default. An oracle
  that computes logits for every position of the final chunk could round the last row
  differently in FP16. The script counts how often that would change the first token.

Results on the Colab T4 (14 Dec, `results/judge-checks.json`):

- **Warmup:**
  - The model load took 40 s, leaving 2945 MiB allocated.
  - The first `make_engine("optimized")`, which captures all the graphs, took 19.9 s and
    peaked at 3342 MiB, about 400 MiB more than the model alone.
  - A second `make_engine` call took 0.2 ms, because the graphs are reused.
  - The kit's warmup replay took 349 ms.
  - Running a prompt length for the first time cost the same as running it again, except
    for one length (5 tokens: 58 ms the first time, 38 ms the second).
- **First-token logits:** across 220 prompts (every public prompt plus 200 cuts and random
  prompts of 1–768 tokens):
  - The first-token argmax never differed between the two conventions (0/220).
  - The last-position logits themselves were bit-identical in only 25 of 220 prompts.
    Elsewhere they differed by up to 0.0156.
  - The smallest top-1 vs top-2 margin seen was also 0.0156.
  - So a flip is possible in principle on a near-tie, but none occurred in this sample.

## Official Qwen canary

On 21 December the organisers shared `public-oracle.json`: a 16-token prompt and the
4 greedy tokens (`[16, 13, 220, 16]`) that Qwen2.5-1.5B produces for it on a Colab T4,
with the same model revision, FP16, torch 2.12.0+cu126 and transformers 5.15.1 that
this repository pins. `adapter-canary.json` from the kit is a different thing: a
hand-checkable fixture with made-up logits that tests an adapter's commit logic, not
a Qwen run.

`python canary_check.py` runs in a fresh process, the way the judge runs each private
trace. It checks the environment against the oracle, times the model load, the first
`make_engine("optimized")` (engine init, limit 120 s) and the kit warmup (limit 90 s),
then runs the canary through Hugging Face `generate()` and every engine variant,
including the optimized engine inside a batch of 8 and released while 7 other requests
decode. It writes `results/canary.json` and ends with `CANARY PASS` or `CANARY FAIL`.

**Result on the Colab T4 (29 Dec, the code now on `main`):** `CANARY PASS` in two fresh
processes, `results/canary-first.json` (with the model download) and `results/canary.json`
(model cached). Every environment row matched the oracle. `generate()` and every engine
variant gave `[16, 13, 220, 16]`, including the batched and mid-decode cases.

| | First process | Second process | Limit |
| --- | ---: | ---: | ---: |
| Model download | 37.5 s | 0.0 s | – |
| Model load | 9.4 s | 9.8 s | – |
| First `make_engine("optimized")` (engine init) | 22.0 s | 21.8 s | 120 s |
| Kit warmup | 0.40 s | 0.22 s | 90 s |
| Peak memory after init | 3342 MiB | 3342 MiB | – |

The same run's `diag.py --coverage` is in `results/diag-29dec.json`: all 8 decode slots and
all 128 prefill lengths were captured as CUDA graphs, graph decode was bit-identical to the
model for every count of 1–8 requests, and every prefill tail length was bit-identical.
(`results/diag.json` is the 15 Dec run quoted above.)

The same 29 Dec run also repeated the practice experiment, the stress tests and the live
check on this code. Those files are in `results/29dec/`, so the 15 Dec files that the
sections above quote stay unchanged:

| Check (29 Dec, `results/29dec/`) | Result |
| --- | --- |
| Practice, every variant (`practice.json`, `summary.json`) | min exact 1.0 |
| Burst p95 TTFT, baseline → optimized (`practice-summary.json`) | 8953 → 3371 ms (2.66×) |
| Pressure p95 worst gap, baseline → optimized | 460.5 → 186.4 ms (2.47×) |
| `stress.py --traces 20` (`stress.json`) | 20/20 traces exact |
| Adversarial + every tail length, 16 tokens each (`stress-edges.json`) | 12/12 exact, 2596 tokens |
| `stress.py --variant no-prefix-cache` (`stress-no-prefix-cache.json`) | 20/20 exact |
| Live check (`live-check.json`) | 10/10 requests exact |

`results/29dec/pip-freeze.txt` lists the Colab packages of that run, and `KIT-COMMITS.txt`
names the commits it tested (their merge is the code on `main`). `drain-ab.json` and
`judge-checks.json` were not re-run.

## Known limits

- **Prefill graphs take time to build.** The engine records 128 chunk lengths × 29
  segments once per process, during warmup. This took 18.7 s on the T4
  (`results/diag.json`); `judge_checks.py` measures the whole first `make_engine` call.
- **Requests are never batched.** Batching would be faster, but it is not FP16-exact on
  this GPU. So decode costs grow linearly with the number of running streams.
- **Admission is fixed FIFO** with one prefill chunk per step. Simulations of
  shortest-prompt-first and of extra chunks per step gave small or mixed changes, and
  extra chunks lengthen the worst gap. The drain (mechanism 3) only changes which running
  request decodes twice in a step, and it helps only when requests are queued.
- **Prefix reuse helps only when prompts share full 128-token chunks** or repeat
  exactly. Prompts that diverge inside the first chunk gain nothing. Reused caches stay
  in memory until the replay ends.
- **Peak memory includes the graph pools**, which persist across replays in the same
  process.

## Environment

The scored environment is:

- torch 2.12.0+cu126;
- transformers 5.15.1;
- the pinned Qwen2.5-1.5B revision `8faed761d45a263340a0528343f099c05c9a4323`.

`requirements.txt` is empty because the kit's environment is enough. The engine also
runs on newer Transformers versions, where the cache argument is called `cache` instead
of `past_key_values`.

## Contributions

- **Nandan** chose the track, ran every Colab T4 experiment (`diag.py`,
  `stress.py`, `run_practice.sh`) that produced the measurements in this repository, and
  writes `report.pdf` by hand, without AI (added before submission).
- **AI-assisted coding.** The code in this repository (`submission.py`, `driver.py`,
  `diag.py`, `stress.py`, `live_check.py`, `summarize.py`, `judge_checks.py`, `canary_check.py`, `tests/`) and this README were
  written with substantial help from an AI coding assistant (Anthropic's Claude), working
  from Nandan's T4 results. On 15 December OpenAI's ChatGPT (Codex) proposed further
  changes: the extra stress and diagnostic cases (`stress.py --adversarial --all-tails`,
  `diag.py --coverage`), `profile_burst.py`, the slot-capacity, chunk-key and model-lifetime
  fixes in `submission.py`, and a first version of the drain schedule. Claude reviewed
  them and added the capped drain as mechanism 3. On 25 December Claude checked
  AI-written audit reports of this code against the repository and fixed the findings
  it confirmed: the fallback for models other than `Qwen2ForCausalLM`, `TWO_CLOCKS_TRACE`
  parsing and 0-token budgets in `submission.py`, and stricter checks in `driver.py`,
  `stress.py`, `live_check.py` and `summarize.py` (`tests/test_adapter.py`, `tests/test_driver.py`).
- **Reused code.**
  - `benchmark/`, `public-workloads.json` and `adapter-canary.json` are the organisers'
    participant-kit files, unchanged. `public-oracle.json` is the organisers' official
    canary, unchanged.
  - The model is Hugging Face Transformers' `Qwen2ForCausalLM`. The CUDA-graph segments in
    `submission.py` (`_Slot`) call its modules and its `apply_rotary_pos_emb` and attention
    functions in the same order as `Qwen2DecoderLayer`, so the arithmetic is unchanged.
  - CUDA graphs (`torch.cuda.CUDAGraph`) and the KV cache (`transformers.cache_utils.DynamicCache`)
    come from PyTorch and Transformers.
