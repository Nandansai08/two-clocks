"""Exactness stress test over random traces inside the official envelope.

The hidden judge traces differ from the public pair: 1-24 requests, prompts of
1-768 tokens, outputs of 1-64, irregular arrivals, repeated prompts, shared
prefixes and near matches. One wrong token in a trace zeroes its latency points,
so this script replays many such traces with the chosen variant and compares
every request with the single-request oracle.

Usage (Colab T4, after run_practice.sh has installed everything):
    python stress.py --traces 20 --variant optimized
CPU logic check:
    python stress.py --tiny --traces 5
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from driver import load_real, load_tiny, oracle, replay


def pool_from_inputs(path: Path) -> list[list[int]]:
    data = json.loads(path.read_text())
    return [r["prompt_ids"] for name in ("burst", "pressure") for r in data[name]]


def make_trace(rnd: random.Random, pool: list[list[int]], vocab: int, pressure: bool) -> list[dict]:
    def prompt() -> list[int]:
        kind = rnd.random()
        n = rnd.choice([1, 2, 3, 5, rnd.randint(1, 768), rnd.randint(100, 768), 768])
        if kind < 0.35 and pool:                       # real text, possibly repeated
            src = rnd.choice(pool)
            return (src * (n // len(src) + 1))[:n]
        if kind < 0.55 and pool:                       # shared prefix + different tail
            src = rnd.choice(pool)
            cut = rnd.randint(1, min(len(src), n))
            return (src[:cut] + [rnd.randrange(vocab) for _ in range(n - cut)])[:n] or [1]
        if kind < 0.7 and pool:                        # near match: one token changed
            src = list(rnd.choice(pool)[:n]) or [1]
            src[rnd.randrange(len(src))] = rnd.randrange(vocab)
            return src
        return [rnd.randrange(vocab) for _ in range(n)]  # random ids

    reqs = []
    if pressure:
        for i in range(4):
            reqs.append(dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=prompt(),
                             output_tokens=rnd.randint(12, 64), steady=True))
        offsets = sorted([0] + [rnd.randint(0, 400) for _ in range(rnd.randint(0, 19))])
        for i, off in enumerate(offsets):
            reqs.append(dict(request_id=f"p{i}", arrival_ms=off, prompt_ids=prompt(),
                             output_tokens=rnd.randint(1, 64), steady=False))
    else:
        n = rnd.randint(1, 24)
        times = sorted(rnd.choice([0, 0, rnd.randint(0, 600)]) for _ in range(n))
        for i, t in enumerate(times):
            reqs.append(dict(request_id=f"b{i}", arrival_ms=t, prompt_ids=prompt(),
                             output_tokens=rnd.randint(1, 64), steady=False))
    return reqs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=int, default=20)
    ap.add_argument("--variant", default="optimized")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/stress.json"))
    args = ap.parse_args()

    if args.tiny:
        ctx, vocab, pool = load_tiny(), 512, []
    else:
        ctx = load_real()
        vocab = int(ctx.target.config.vocab_size) - 1000   # stay inside real token ids
        pool = pool_from_inputs(args.inputs) if args.inputs.exists() else []

    rnd = random.Random(args.seed)
    report, bad_traces = [], 0
    for t in range(args.traces):
        pressure = t % 2 == 1
        reqs = make_trace(rnd, pool, vocab, pressure)
        ref = oracle(ctx, reqs)
        trial = replay(ctx, args.variant, reqs, pressure)
        wrong = []
        for r in reqs:
            got, want = trial["token_ids"][r["request_id"]], ref[r["request_id"]]
            if got != want:
                first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                wrong.append(dict(request_id=r["request_id"], prompt_len=len(r["prompt_ids"]),
                                  first_diff_position=first, got=got[first:first + 3], want=want[first:first + 3]))
        bad_traces += bool(wrong)
        kind = "pressure" if pressure else "burst"
        print(f"trace {t:2d} {kind:8s} requests={len(reqs):2d} wrong={len(wrong)}", flush=True)
        for w in wrong:
            print("   ", w, flush=True)
        report.append(dict(trace=t, kind=kind, requests=len(reqs), wrong=wrong))

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(dict(variant=args.variant, seed=args.seed, traces=report), indent=1) + "\n")
    print(f"\n{args.traces - bad_traces}/{args.traces} traces fully exact. Wrote {args.out}")


if __name__ == "__main__":
    main()
