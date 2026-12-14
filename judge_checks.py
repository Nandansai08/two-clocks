"""Checks for two questions the rules leave open (Colab T4, about 5 minutes).

Run it in a FRESH runtime/process, so section A sees the true first-call cost:

    python judge_checks.py              # Colab T4, after run_practice.sh (or setup + prepare_inputs)
    python judge_checks.py --tiny       # CPU logic check with a tiny random model

A. Warmup cost. The engine captures its CUDA graphs inside make_engine(), which the
   judge calls during warmup, outside the timed replays. If the judge starts a new
   worker process per trace, every trace pays this again. This section measures:
     * the first make_engine("optimized") call (graph capture): seconds and peak MiB;
     * the kit warmup replay (32 x token 17, 160 x token 21);
     * a second make_engine call (should be near zero: graphs are reused);
     * the first and second replay of single requests with prompt lengths that the
       warmup never used, to show whether a first use costs extra inside a timed replay.

B. First-token logits convention. The oracle commits the first token from the final
   prefill chunk's logits. This engine (and its baseline/oracle) applies the LM head
   to the LAST position only (logits_to_keep=1, which is also what Hugging Face
   generate() does by default). An oracle could instead compute logits for ALL
   positions of the chunk and take the last row. In FP16 the last row can round
   differently. For many prompts this section runs the reference chunked prefill
   alone, computes the final chunk both ways from the same cache, and counts:
     * how often the last-position logits are bit-identical;
     * how often the argmax (lowest id on ties) differs;
     * the top-1 vs top-2 margin where it differs.
   Later tokens are 1-token decode steps, where both conventions are the same.

Writes results/judge-checks.json.
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import time
from pathlib import Path

import torch
from transformers.cache_utils import DynamicCache

from driver import WARMUP, load_real, load_tiny, tiny_inputs
from submission import make_engine

CHUNK = 128


def sync(device):
    if device == "cuda":
        torch.cuda.synchronize()


def peak_mib(device):
    return torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0


def run_requests(ctx, variant, reqs):
    """Run requests to completion on a fresh engine (untimed driver loop). Returns (ms, tokens)."""
    eng = make_engine(ctx, variant)
    left = {r["request_id"]: r["output_tokens"] for r in reqs}
    toks = {r["request_id"]: [] for r in reqs}

    def emit(rid, tok):
        left[rid] -= 1
        toks[rid].append(tok)

    sync(ctx.device)
    t = time.perf_counter()
    eng.step([dict(r) for r in reqs], emit)
    while any(v > 0 for v in left.values()):
        eng.step([], emit)
    sync(ctx.device)
    return (time.perf_counter() - t) * 1000.0, toks


def section_a(ctx):
    print("A. warmup cost (run in a fresh process for true first-call numbers)")
    dev = ctx.device
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    base_mib = torch.cuda.memory_allocated() / 2**20 if dev == "cuda" else 0.0
    sync(dev)
    t = time.perf_counter()
    make_engine(ctx, "optimized")
    sync(dev)
    first_s = time.perf_counter() - t
    capture_peak = peak_mib(dev)

    warm_ms, _ = run_requests(ctx, "optimized", WARMUP)

    t = time.perf_counter()
    make_engine(ctx, "optimized")
    second_s = time.perf_counter() - t

    first_use = {}
    span = min(1000, ctx.target.config.vocab_size - 1)
    for n in (1, 5, 77, 127, 200, 333):
        req = [dict(request_id="x", arrival_ms=0, prompt_ids=[(17 + 7 * i) % span + 1 for i in range(n)],
                    output_tokens=2)]
        a, _ = run_requests(ctx, "optimized", req)
        b, _ = run_requests(ctx, "optimized", req)
        first_use[n] = dict(first_ms=a, second_ms=b)
        print(f"  prompt {n:4d} tokens: first run {a:7.1f} ms, second run {b:7.1f} ms")
    out = dict(model_mib_before=base_mib, first_make_engine_s=first_s, peak_mib_during_capture=capture_peak,
               kit_warmup_replay_ms=warm_ms, second_make_engine_s=second_s,
               peak_mib_after_all=peak_mib(dev), first_use_by_prompt_len=first_use)
    print(f"  model loaded: {base_mib:.0f} MiB allocated")
    print(f"  first make_engine('optimized'): {first_s:.1f} s, peak {capture_peak:.0f} MiB")
    print(f"  kit warmup replay: {warm_ms:.0f} ms; second make_engine: {second_s * 1000:.1f} ms")
    return out


def last_chunk_both_ways(model, cache_kw, prompt, device):
    """Reference prefill alone in 128-token chunks; the final chunk computed with
    logits_to_keep=1 and with all positions, from identical caches."""
    cache = DynamicCache()
    starts = list(range(0, len(prompt), CHUNK))
    for s in starts[:-1]:
        ids = torch.tensor([prompt[s:s + CHUNK]], device=device)
        pos = torch.arange(s, s + CHUNK, device=device).unsqueeze(0)
        model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1, **{cache_kw: cache})
    s = starts[-1]
    ids = torch.tensor([prompt[s:]], device=device)
    pos = torch.arange(s, len(prompt), device=device).unsqueeze(0)
    copy = DynamicCache()
    for li, layer in enumerate(cache.layers):
        copy.update(layer.keys.clone(), layer.values.clone(), li)
    last = model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=1,
                 **{cache_kw: cache}).logits[0, -1]
    full = model(input_ids=ids, position_ids=pos, use_cache=True, logits_to_keep=0,
                 **{cache_kw: copy}).logits[0, -1]
    return last, full


def argmax_low(row):
    return int(torch.argmax(row).item())   # torch.argmax returns the first (lowest) maximum


def section_b(ctx, inputs, n_random, seed):
    print("\nB. first-token logits: last position only vs all positions")
    model, dev = ctx.target, ctx.device
    params = inspect.signature(model.forward).parameters
    cache_kw = "cache" if "cache" in params else "past_key_values"
    vocab = model.config.vocab_size
    rng = random.Random(seed)

    prompts = []
    seen = set()
    for r in inputs["burst"] + inputs["pressure"]:
        t = tuple(r["prompt_ids"])
        if t not in seen:
            seen.add(t)
            prompts.append(("public:" + r["request_id"], list(t)))
    texts = [p for _, p in prompts]
    for i in range(n_random):
        n = rng.choice([1, 2, 3, 5, 17, 64, 127, 128, 129, 200, 255, 256, 300, 384, 511, 640, 700, 767, 768]
                       + [rng.randint(1, 768)])
        if i % 2 == 0:   # a cut of real public text
            src = rng.choice(texts)
            p = (src * (n // len(src) + 1))[:n]
            prompts.append((f"text-cut:{n}", p))
        else:            # random valid token ids
            prompts.append((f"random:{n}", [rng.randrange(1, min(vocab, 151643)) for _ in range(n)]))

    rows, bit_same, arg_diff = [], 0, 0
    with torch.inference_mode():
        for name, p in prompts:
            last, full = last_chunk_both_ways(model, cache_kw, p, dev)
            same = bool(torch.equal(last, full))
            a, b = argmax_low(last), argmax_low(full)
            top2 = torch.topk(last.float(), 2).values
            rows.append(dict(prompt=name, length=len(p), bit_identical=same, argmax_last=a, argmax_all=b,
                             max_abs_diff=float((last.float() - full.float()).abs().max()),
                             top2_margin=float(top2[0] - top2[1])))
            bit_same += same
            arg_diff += a != b
            if a != b:
                print(f"  ARGMAX DIFFERS: {name} len {len(p)}: last-only {a}, all-positions {b}, "
                      f"margin {rows[-1]['top2_margin']:.4f}")
    n = len(rows)
    print(f"  {n} prompts: last-position logits bit-identical in {bit_same}/{n}; "
          f"first-token argmax differs in {arg_diff}/{n}")
    return dict(prompts=n, bit_identical=bit_same, argmax_differs=arg_diff, rows=rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--random", type=int, default=200, help="extra prompts for section B")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/judge-checks.json (results/tiny-judge-checks.json with --tiny)")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("results/tiny-judge-checks.json" if args.tiny else "results/judge-checks.json")

    t = time.perf_counter()
    if args.tiny:
        ctx, inputs = load_tiny(), tiny_inputs(Path("public-workloads.json"))
        env = dict(gpu="cpu (tiny random model)")
    else:
        import transformers
        ctx = load_real()
        inputs = json.loads(args.inputs.read_text())
        env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__)
    load_s = time.perf_counter() - t
    print(f"model load: {load_s:.1f} s ({env['gpu']})\n")

    report = dict(environment=env, model_load_s=load_s)
    report["warmup"] = section_a(ctx)
    report["first_token_convention"] = section_b(ctx, inputs, args.random, args.seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1) + "\n")
    print(f"\nwrote {args.out}")


if __name__ == "__main__":
    main()
