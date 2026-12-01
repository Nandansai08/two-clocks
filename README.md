# Drafts on Two Clocks

IICPC Hackathon '26, Algorithmic Inference & LLM Theory track. An inference engine for
Qwen2.5-1.5B (FP16, one Colab T4) that schedules prefill and decode to cut time to first
token and the worst stall of running streams, while keeping the exact greedy output.

## Reproduce `results/practice.json` (one command)

On a Colab **T4** runtime, from the repo root:

```bash
bash run_practice.sh
```

This installs the pinned environment (`benchmark/setup_t4.py`), tokenizes the public
workloads (`benchmark/prepare_inputs.py`), then runs `driver.py`. That runs baseline,
optimized and ablation, three trials each, on both Burst and Pressure. It writes the raw
`results/practice.json` and a readable `results/summary.json` with:

- the exact-request fraction against a single-request oracle,
- the makespan,
- the p95 time to first token (TTFT),
- the p95 worst gap,
- the peak allocated MiB.

## Files

| Path | What it is |
| --- | --- |
| `submission.py` | The judge adapter: `make_engine(context, variant)` and the engine itself |
| `driver.py` | Practice replay driver, oracle, exactness check and metrics |
| `tests/test_engine.py` | CPU logic tests on a tiny random Qwen2 (no downloads) |
| `benchmark/` | The kit's input converter and T4 setup script, unchanged |
| `public-workloads.json`, `adapter-canary.json` | From the kit, unchanged |
| `report.pdf` | Hand-typed report (to be written by the team) |

## How the engine works (current version)

Each `step(arrivals, emit)` call does the following:

1. Queue the new arrivals, and admit FIFO up to 8 active requests.
2. Advance every decoding request by one token.
3. Run one prefill chunk for the oldest request still in prefill. When its last chunk
   finishes, emit its first token.
4. Retire finished requests and backfill from the queue.

Each request owns its own KV cache. Every token is `argmax` of the target logits, with the
lowest id winning a tie. EOS is treated like any other token, so every request emits its
full budget.

Every prefill chunk is 128 tokens, the same as the oracle's. `diag.py` showed that 256-
and 512-token chunks are not bit-identical, so the chunk size never changes.

**Mechanism: CUDA-graph exact decode** (`_graph_decode` and `_Slot` in `submission.py`).
On a T4, a 1-token decode of this model is dominated by Python and kernel-launch overhead,
not by GPU maths:

- Each decoding request still runs the oracle's exact kernels on its own `[1, 1, H]`
  tensors, so its tokens are bit-identical.
- Every fixed-shape part of the step is recorded once into CUDA graphs and replayed: the
  embedding, RoPE, norms, projections, MLP and LM head.
- Only the KV-cache append and the attention over the growing cache run eagerly, using the
  model's own attention call.
- If graph capture fails, the engine runs the same segments eagerly. It stays exact, just
  slower.

| Variant | Decode |
| --- | --- |
| `optimized` | CUDA-graph exact decode |
| `ablation` | mechanism off: one ordinary forward per request. With one mechanism, this equals the baseline |
| `hybrid` | experiment: per-request attention plus batched-GEMM MLP. Exact on the T4, about 1.25× |
| `padded` | experiment: one left-padded forward for all requests. About 5× per step, but **not fp16-exact** |
| `baseline` | the reference engine (practice only) |

History, useful for the report: the first version used `padded` decode and 512-token
chunks. It was exact on both practice traces and about 3× faster. But `stress.py` found
flipped tokens in 11 of 20 random traces on the T4, mostly at near-ties after very short
prompts. `diag.py` then traced the cause to matrix shapes that differ from the oracle's. On the T4,
even batched GEMMs (other than a 1-row `bmm` for the MLP) and batched RMSNorm change
rounding. So requests are not batched at all. The speed comes from removing launch overhead
instead.

## Testing

```bash
python tests/test_engine.py             # CPU, tiny model
python driver.py --tiny --trials 1      # CPU replay of both workloads, tiny model
python stress.py --traces 20            # T4: random traces inside the official envelope, exactness only
python diag.py                          # T4: which batched operations are bit-identical, and how fast
```

The CPU tests cover:

- 1-token prompts,
- 1-token and 64-token outputs,
- more than 8 queued requests,
- shared and near-matching prefixes,
- non-aligned lengths,
- staggered arrivals,
- argmax ties.

All three variants match the oracle exactly in fp32.

**Rule:** after any change, run `stress.py` on the T4. Every trace must be fully exact.

## Environment

The scored environment is torch 2.12.0+cu126, transformers 5.15.1, and the pinned Qwen2.5-1.5B
revision `8faed761d45a263340a0528343f099c05c9a4323`. `requirements.txt` is empty because the
kit's environment is enough.

## Contributions

To be filled in by the team: who did what, reused code, and AI-assisted coding.
