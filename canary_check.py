"""Official Qwen canary check, with init and warmup timing (Colab T4, about 2 minutes).

The organisers shared `public-oracle.json`: one 16-token prompt and the 4 greedy
token ids Qwen2.5-1.5B (pinned revision, FP16) produces for it on a Colab T4 with
torch 2.12.0+cu126 and transformers 5.15.1. This script:

  1. compares the oracle's target, revision, GPU, dtype and library versions with
     the ones this repository pins and the ones it is running on;
  2. times what the judge times out, in a fresh process (the organisers run every
     private trace in a fresh worker process, with 120 s for engine init and 90 s
     for warmup):
       * the model download (zero once it is in the Hugging Face cache),
       * loading the model onto the GPU,
       * the first make_engine("optimized") call, which captures the CUDA graphs,
       * the kit warmup (32 x token 17 and 160 x token 21, 3 tokens each);
  3. runs the canary through every engine variant, in a fresh engine each time,
     plus three harder cases for the optimized engine: twice in a row, inside a
     batch of 8 requests, and released while 7 other requests are decoding;
  4. runs Hugging Face generate() greedy on the same prompt as an independent
     reference, and prints the top-1 vs top-2 logit margin of each of the 4 tokens.

PASS needs: the environment to match the oracle, the exact expected tokens from
generate(), baseline, ablation and optimized in every case, engine init under 120 s
and warmup under 90 s. The script exits with status 1 otherwise.

Run it as its own process, before anything else uses the GPU in that process:

    python canary_check.py                   # Colab T4, after python benchmark/setup_t4.py
    python canary_check.py --tiny            # CPU logic check with a tiny random model

With --tiny the prompt ids are folded into the tiny vocabulary and the engine is
compared with the single-request reference instead of the oracle's token ids.

Writes results/canary.json (results/tiny-canary.json with --tiny).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

_T_START = time.perf_counter()

import torch  # noqa: E402

import driver  # noqa: E402
from driver import TARGET, TARGET_REVISION, WARMUP, load_tiny, sync  # noqa: E402
from submission import VARIANTS, make_engine  # noqa: E402

_IMPORT_S = time.perf_counter() - _T_START

INIT_LIMIT_S = 120.0
WARMUP_LIMIT_S = 90.0
PINNED = dict(torch="2.12.0+cu126", transformers="5.15.1")
# The three variants the judge can call; the rest are kept for the report.
REQUIRED = ("optimized", "ablation", "baseline")


# ------------------------------------------------------------- environment
def environment_check(oracle: dict, ctx, tiny: bool) -> tuple[dict, list[str]]:
    import transformers
    gpu = torch.cuda.get_device_name(0) if ctx.device == "cuda" else "cpu"
    dtype = str(next(ctx.target.parameters()).dtype).replace("torch.", "")
    here = dict(target=TARGET, revision=TARGET_REVISION, gpu=gpu, dtype=dtype,
                torch=torch.__version__, transformers=transformers.__version__)
    rows, mismatches = {}, []
    for key in ("target", "revision", "gpu", "dtype", "torch", "transformers"):
        want, got = oracle.get(key), here[key]
        ok = want == got
        rows[key] = dict(oracle=want, here=got, match=ok)
        if key in PINNED:
            rows[key]["pinned_in_repo"] = PINNED[key]
            if PINNED[key] != want:
                mismatches.append(f"{key}: oracle {want}, repository pins {PINNED[key]}")
        if not ok and not tiny:
            mismatches.append(f"{key}: oracle {want}, running {got}")
    return rows, mismatches


# --------------------------------------------------------------- timing
def load_timed(tiny: bool):
    """Download (if needed) and load the model; returns ctx and the two times."""
    if tiny:
        t = time.perf_counter()
        ctx = load_tiny()
        return ctx, 0.0, time.perf_counter() - t
    from huggingface_hub import snapshot_download
    t = time.perf_counter()
    snapshot_download(TARGET, revision=TARGET_REVISION)
    download_s = time.perf_counter() - t
    t = time.perf_counter()
    ctx = driver.load_real()
    sync(ctx.device)
    return ctx, download_s, time.perf_counter() - t


def run(ctx, variant: str, reqs: list[dict], late: list[dict] | None = None, late_after: int = 0,
        engine=None) -> dict:
    """Drive one engine until every request has its budget. `late` requests are
    released after `late_after` steps. Returns tokens per request and wall ms."""
    eng = engine or make_engine(ctx, variant)
    late = list(late or [])
    every = reqs + late
    toks = {r["request_id"]: [] for r in every}

    def emit(rid, tok):
        if not isinstance(tok, int) or isinstance(tok, bool):
            raise TypeError(f"emit token must be a Python int, got {type(tok)}")
        toks[rid].append(tok)

    sync(ctx.device)
    t = time.perf_counter()
    steps = 0
    arrivals = [dict(r) for r in reqs]
    while True:
        if late and steps >= late_after:
            arrivals += [dict(r) for r in late]
            late = []
        if not late and all(len(toks[r["request_id"]]) >= r["output_tokens"] for r in every):
            break
        eng.step(arrivals, emit)
        arrivals = []
        steps += 1
        if steps > 100_000:
            raise RuntimeError("engine made no progress")
    sync(ctx.device)
    return dict(tokens=toks, ms=(time.perf_counter() - t) * 1000.0, steps=steps)


def warmup_timed(ctx, variant: str) -> float:
    sync(ctx.device)
    t = time.perf_counter()
    driver.warmup(ctx, variant)
    sync(ctx.device)
    return time.perf_counter() - t


# ---------------------------------------------------------- references
def hf_generate(ctx, prompt: list[int], n: int) -> dict:
    """Greedy generate() on the same prompt: an independent reference that does not
    use this repository's engine. Also returns the top-1 vs top-2 margin per token."""
    model = ctx.target
    ids = torch.tensor([prompt], device=ctx.device)
    with torch.inference_mode():
        out = model.generate(input_ids=ids, attention_mask=torch.ones_like(ids), max_new_tokens=n,
                             min_new_tokens=n, do_sample=False, num_beams=1, pad_token_id=ctx.eos_id,
                             output_scores=True, return_dict_in_generate=True)
    tokens = out.sequences[0, len(prompt):].tolist()
    margins = []
    for s in out.scores:
        top2 = torch.topk(s[0].float(), 2).values
        margins.append(float(top2[0] - top2[1]))
    return dict(tokens=tokens, top2_margin=margins)


def fillers(vocab: int, seed: int = 0) -> list[dict]:
    """Seven other requests of mixed lengths to share the engine with the canary."""
    rng = random.Random(seed)
    top = min(vocab, 151643)
    lengths = (1, 5, 32, 127, 128, 160, 300)
    return [dict(request_id=f"other{i}", arrival_ms=0,
                 prompt_ids=[rng.randrange(1, top) for _ in range(n)], output_tokens=12)
            for i, n in enumerate(lengths)]


# ----------------------------------------------------------------- main
def check(ctx, oracle: dict, tiny: bool, download_s: float, load_s: float) -> dict:
    req = dict(oracle["request"])
    vocab = ctx.target.config.vocab_size
    if tiny:
        req["prompt_ids"] = [t % vocab for t in req["prompt_ids"]]
    n = int(req["output_tokens"])
    rid = req["request_id"]

    env, mismatches = environment_check(oracle, ctx, tiny)
    for key, row in env.items():
        flag = "ok" if row["match"] else ("differs (tiny model)" if tiny else "MISMATCH")
        print(f"  {key:12s} oracle {row['oracle']!s:42s} here {row['here']!s:42s} {flag}")

    # Engine init and warmup, in the order the judge runs them.
    if ctx.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    model_mib = torch.cuda.memory_allocated() / 2**20 if ctx.device == "cuda" else 0.0
    sync(ctx.device)
    t = time.perf_counter()
    make_engine(ctx, "optimized")
    sync(ctx.device)
    init_s = time.perf_counter() - t
    init_peak = torch.cuda.max_memory_allocated() / 2**20 if ctx.device == "cuda" else 0.0
    warm_s = warmup_timed(ctx, "optimized")
    timing = dict(imports_s=_IMPORT_S, download_s=download_s, model_load_s=load_s,
                  first_make_engine_s=init_s, kit_warmup_s=warm_s,
                  model_load_plus_make_engine_s=load_s + init_s,
                  model_mib=model_mib, peak_mib_after_init=init_peak,
                  limits=dict(engine_init_s=INIT_LIMIT_S, warmup_s=WARMUP_LIMIT_S))
    print(f"\n  imports {_IMPORT_S:.1f} s, download {download_s:.1f} s, model load {load_s:.1f} s "
          f"({model_mib:.0f} MiB)")
    print(f"  engine init (first make_engine, graph capture) {init_s:.1f} s, peak {init_peak:.0f} MiB "
          f"(limit {INIT_LIMIT_S:.0f} s)")
    print(f"  model load + engine init {load_s + init_s:.1f} s (also under {INIT_LIMIT_S:.0f} s: "
          f"{'yes' if load_s + init_s < INIT_LIMIT_S else 'NO'})")
    print(f"  kit warmup {warm_s:.2f} s (limit {WARMUP_LIMIT_S:.0f} s)")

    # Expected tokens: the oracle's on the T4, the single-request reference on --tiny.
    if tiny:
        ref = driver.oracle(ctx, [req])[rid]
        expected, source = ref, "single-request reference (tiny model)"
    else:
        expected, source = list(oracle["expected_token_ids"]), "public-oracle.json"
    print(f"\n  expected {expected} from {source}")

    results = {}

    def record(name, got, required):
        ok = got == expected
        results[name] = dict(tokens=got, exact=ok, required=required)
        print(f"  {name:34s} {got}  {'exact' if ok else 'MISMATCH'}{'' if required else '  (not required)'}")

    try:
        g = hf_generate(ctx, req["prompt_ids"], n)
        record("hf_generate", g["tokens"], True)
        results["hf_generate"]["top2_margin"] = g["top2_margin"]
        print(f"  {'':34s} top-1 vs top-2 logit margins {[round(m, 3) for m in g['top2_margin']]}")
    except Exception as e:  # keep checking the engine if generate() itself fails
        results["hf_generate"] = dict(error=repr(e), exact=False, required=True)
        print(f"  hf_generate failed: {e!r}")

    for v in VARIANTS:
        record(f"engine:{v}", run(ctx, v, [req])["tokens"][rid], v in REQUIRED)

    eng = make_engine(ctx, "optimized")
    record("optimized, same engine, run 1", run(ctx, "optimized", [req], engine=eng)["tokens"][rid], True)
    again = dict(req, request_id=rid + "-again")
    record("optimized, same engine, run 2",
           run(ctx, "optimized", [again], engine=eng)["tokens"][again["request_id"]], True)

    others = fillers(vocab)
    out = run(ctx, "optimized", [req] + others)
    record("optimized, batch of 8 at t=0", out["tokens"][rid], True)
    out_late = run(ctx, "optimized", others, late=[req], late_after=12)
    record("optimized, released mid-decode", out_late["tokens"][rid], True)
    ref_others = driver.oracle(ctx, others)
    others_exact = all(out["tokens"][o["request_id"]] == ref_others[o["request_id"]] and
                       out_late["tokens"][o["request_id"]] == ref_others[o["request_id"]] for o in others)
    results["other requests in those batches"] = dict(exact=others_exact, required=True)
    print(f"  {'other 7 requests vs their oracle':34s} {'exact' if others_exact else 'MISMATCH'}")

    failures = list(mismatches)
    failures += [f"{k}: {v.get('tokens', v.get('error'))} != {expected}" for k, v in results.items()
                 if v["required"] and not v["exact"]]
    if init_s >= INIT_LIMIT_S:
        failures.append(f"engine init {init_s:.1f} s >= {INIT_LIMIT_S:.0f} s")
    if warm_s >= WARMUP_LIMIT_S:
        failures.append(f"warmup {warm_s:.1f} s >= {WARMUP_LIMIT_S:.0f} s")
    return dict(environment=env, environment_mismatches=mismatches, timing=timing,
                expected_token_ids=expected, expected_source=source, runs=results,
                failures=failures, passed=not failures)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--oracle", type=Path, default=Path("public-oracle.json"))
    ap.add_argument("--tiny", action="store_true", help="CPU logic check with a tiny random model")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/canary.json (results/tiny-canary.json with --tiny)")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("results/tiny-canary.json" if args.tiny else "results/canary.json")

    raw = args.oracle.read_bytes()
    oracle = json.loads(raw)
    print(f"oracle {args.oracle} sha256 {hashlib.sha256(raw).hexdigest()[:16]}...")
    ctx, download_s, load_s = load_timed(args.tiny)
    report = check(ctx, oracle, args.tiny, download_s, load_s)
    report["oracle_file"] = dict(path=str(args.oracle), sha256=hashlib.sha256(raw).hexdigest())
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out}")
    if report["passed"]:
        print("CANARY PASS")
    else:
        print("CANARY FAIL:\n  " + "\n  ".join(report["failures"]))
        sys.exit(1)


if __name__ == "__main__":
    main()
