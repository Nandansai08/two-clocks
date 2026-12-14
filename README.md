# Drafts on Two Clocks

IICPC Hackathon '26, Algorithmic Inference & LLM Theory track. An inference engine for
Qwen2.5-1.5B (FP16, one Colab T4) that schedules prefill and decode to cut time to first
token and the worst stall of running streams, while keeping the exact greedy output.

Author: **Nandan** ([Nandansai08](https://github.com/Nandansai08)).

## Reproduce `results/practice.json` (one command)

On a Colab **T4** runtime (Runtime → Change runtime type → T4 GPU; check with `nvidia-smi`):

```bash
bash run_practice.sh
```

The whole Colab cell, from a fresh runtime:

```bash
!git clone https://github.com/Nandansai08/two-clocks.git /content/two-clocks
%cd /content/two-clocks
!bash run_practice.sh
```

The script works from any directory. It does four things:

1. Installs the pinned environment (`benchmark/setup_t4.py`, from the kit).
2. Tokenizes the public workloads (`benchmark/prepare_inputs.py`, from the kit).
3. Runs `driver.py`: baseline, optimized and ablation, three trials each, on both Burst and
   Pressure, after the warmup the problem statement prescribes. It writes the raw
   `results/practice.json` in the required format, and `results/summary.json` with the
   exact-request fraction against a single-request oracle, makespan, p95 TTFT, p95 worst
   gap and peak allocated MiB for every trial.
4. Runs `summarize.py`, which recomputes the medians from the raw file alone and writes
   `results/practice-summary.json`.

## Results on a Colab T4 (`results/practice.json`)

Medians of three trials, measured by Nandan on a Colab T4 (torch 2.12.0+cu126, transformers
5.15.1, Qwen2.5-1.5B at revision `8faed761`). Recompute them with
`python summarize.py results/practice.json`.

| Workload | Variant | Agrees with baseline | Makespan (ms) | p95 TTFT (ms) | p95 worst gap (ms) | Peak MiB |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Burst | baseline | 1.00 | 11471 | 8205 | – | 3044 |
| Burst | optimized | 1.00 | 6887 | 4890 | – | 3306 |
| Burst | ablation | 1.00 | 11466 | 7665 | – | 3306 |
| Pressure | baseline | 1.00 | 13209 | 11858 | 415 | 3321 |
| Pressure | optimized | 1.00 | 8574 | 7538 | 202 | 3321 |
| Pressure | ablation | 1.00 | 13238 | 11882 | 395 | 3321 |

- Every token of every trial matches the baseline. During the run, `driver.py` also checked
  every request against the single-request oracle.
- Optimized vs baseline: Burst p95 TTFT is 1.68× lower. Pressure p95 worst gap is 2.06× lower.
  Both makespans and the Pressure p95 TTFT are well inside the 125% guard.
- The ablation runs the same code as the baseline, so the gap between them (for example
  7665 vs 8205 ms Burst TTFT) shows the run-to-run noise.
- In Burst, ablation's peak MiB is about 260 MiB above baseline. That is because the CUDA
  graphs captured for `optimized` stay allocated in the process while ablation runs after it.

## Files

| Path | What it is |
| --- | --- |
| `submission.py` | The judge adapter: `make_engine(context, variant)` and the engine itself |
| `driver.py` | Practice replay driver, oracle, exactness check and metrics |
| `run_practice.sh` | The one command that reproduces `results/practice.json` |
| `summarize.py` | Recomputes every report metric from a raw results file (no GPU needed) |
| `live_check.py` | Rehearsal of the live check: mini-trace, exactness, timestamp table |
| `stress.py` | Random traces inside the official envelope, exactness only (T4) |
| `diag.py` | Which batched operations are bit-identical on the T4, and how fast |
| `tests/test_engine.py` | CPU logic tests on a tiny random Qwen2 (no downloads) |
| `results/practice.json` | Raw T4 output of the public practice command |
| `benchmark/` | The kit's input converter and T4 setup script, unchanged |
| `public-workloads.json`, `adapter-canary.json` | From the kit, unchanged |
| `report.pdf` | Hand-typed project report (Nandan writes it; added before submission) |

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

## Live check rehearsal

```bash
python live_check.py          # Colab T4, after run_practice.sh
python live_check.py --tiny   # CPU, tiny random model
```

It runs a mini-trace shaped like the judges' one (four short burst requests; four steady
streams then two long prompts) with the optimized adapter. It checks every token against
the oracle and prints each request's arrival, first commit, TTFT and worst gap, plus the
commit times of one steady stream. It writes `results/live-check.json`.

## Testing

```bash
python tests/test_engine.py             # CPU, tiny model
python driver.py --tiny --trials 1      # CPU replay of both workloads; writes results/tiny-practice.json
python stress.py --traces 20            # T4: random traces inside the official envelope, exactness only
python diag.py                          # T4: which batched operations are bit-identical, and how fast
```

`driver.py --variants optimized --out results/other.json` runs only some variants.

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

- **Nandan** chose the track, ran every Colab T4 experiment (`diag.py`,
  `stress.py`, `run_practice.sh`) that produced the measurements in this repository, and
  writes `report.pdf` by hand, without AI (added before submission).
- **AI-assisted coding.** The code in this repository (`submission.py`, `driver.py`,
  `diag.py`, `stress.py`, `live_check.py`, `summarize.py`, `tests/`) and this README were
  written with substantial help from an AI coding assistant (Anthropic's Claude), working
  from Nandan's T4 results.
- **Reused code.**
  - `benchmark/`, `public-workloads.json` and `adapter-canary.json` are the organisers'
    participant-kit files, unchanged.
  - The model is Hugging Face Transformers' `Qwen2ForCausalLM`. The CUDA-graph segments in
    `submission.py` (`_Slot`) call its modules and its `apply_rotary_pos_emb` and attention
    functions in the same order as `Qwen2DecoderLayer`, so the arithmetic is unchanged.
  - CUDA graphs (`torch.cuda.CUDAGraph`) and the KV cache (`transformers.cache_utils.DynamicCache`)
    come from PyTorch and Transformers.
