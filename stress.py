"""Exactness stress test over random traces inside the official envelope.

The hidden judge traces differ from the public pair: 1-24 requests, prompts of
1-768 tokens, outputs of 1-64, irregular arrivals, repeated prompts, shared
prefixes and near matches. One wrong token in a trace zeroes its latency points,
so this script replays many such traces with the chosen variant and compares
every request with the single-request oracle.

Usage (Colab T4, after run_practice.sh has installed everything):
    python stress.py --traces 20 --variant optimized
    python stress.py --traces 0 --adversarial --seed 26 --out results/edges.json
    python stress.py --traces 0 --all-tails --seed 26 --out results/tails.json
CPU logic check:
    python stress.py --tiny --traces 5
"""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

import submission
from driver import load_real, load_tiny, oracle, replay
from submission import CHUNK, VARIANTS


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


@torch.inference_mode()
def smallest_margins(ctx, rnd, pool, vocab):
    """Rank short prompts using unbatched last-position HF logits, never topk ids."""
    candidates = [p[:5] for p in pool if len(p) >= 5]
    candidates += [[rnd.randrange(vocab) for _ in range(1 + i % 5)] for i in range(80)]
    rows = {}
    for p in candidates:
        if tuple(p) in rows:
            continue
        ids = torch.tensor([p], device=ctx.device)
        pos = torch.arange(len(p), device=ctx.device)[None]
        row = ctx.target(input_ids=ids, position_ids=pos, use_cache=True,
                         logits_to_keep=1).logits[0, -1]
        top = row.float().topk(2).values
        rows[tuple(p)] = float((top[0] - top[1]).item())
    return sorted(rows.items(), key=lambda pair: pair[1])[:12]


def edge_trace(ctx, kind, seed, pool, vocab):
    rnd = random.Random(seed)
    reqs, info = [], {}

    def add(p, budget, steady=False):
        reqs.append(dict(request_id=f"e{len(reqs)}", arrival_ms=0, prompt_ids=list(p),
                         output_tokens=budget, steady=steady))

    def ids(n):
        return [rnd.randrange(vocab) for _ in range(n)]

    if kind == "margin":
        info["candidates"] = []
        for p, gap in smallest_margins(ctx, rnd, pool, vocab):
            add(p, 10)
            info["candidates"].append(dict(ids=list(p), margin=gap))
        print("minimum first-token margin", info["candidates"][0]["margin"], flush=True)
    elif kind == "shared":
        p = ids(768)
        add(p, 1)
        add(p, 64)  # fork from a one-token leader
        for n in (128, 256, 384, 512, 640, 767, 129, 257):
            add(p[:n], 3)
        for i in (0, 126, 127, 128, 255, 256, 639, 640, 767):
            q = p.copy()
            q[i] = (q[i] + 1) % vocab
            add(q, 2)
        add(p, 2)
    elif kind == "saturated":
        for n in [1, 2, 3, 4, 5, 127, 128, 129]:
            add(ids(n), 13)  # all eight decode slots live together
        for n in [255, 256, 257, 383, 384, 385, 511, 512, 513, 639, 640, 641, 766, 767, 768]:
            add(ids(n), 1)
        add(ids(768), 64)
    elif kind == "trigger":
        for n in (1, 4, 5, 129):
            add(ids(n), 12, steady=True)
        for i in range(12):
            add(reqs[i % 4]["prompt_ids"], (1, 8, 13)[i % 3])
    elif kind.startswith("tails-"):
        start = int(kind.split("-")[1])
        for n in range(start, min(start + 16, CHUNK + 1)):
            add(ids(CHUNK + n), 16)   # 16 decode steps after every tail chunk, not just one
    else:
        raise ValueError(kind)
    return reqs, info


def check_graphs(ctx, variant: str, allow_fallback: bool) -> None:
    """On CUDA, a graph variant that silently fell back to eager code would still
    be exact, so the token check alone cannot see it. Fail loudly instead."""
    if not str(ctx.device).startswith("cuda"):
        return
    decode, prefill = VARIANTS[variant][:2]
    problems = []
    if decode == "graph":
        slots = submission._SLOTS.get(ctx.target, [])
        if not slots or not all(s.use_graphs for s in slots):
            problems.append(f"decode graphs: {sum(s.use_graphs for s in slots)}/{len(slots)} slots")
    if prefill == "graph":
        slots = submission._PREFILL.get(ctx.target)
        if not slots or not all(s.use_graphs for s in slots.values()):
            problems.append("prefill graphs: " + ("none" if not slots else
                            f"{sum(s.use_graphs for s in slots.values())}/{len(slots)} lengths"))
    if problems:
        msg = f"{variant} is not running on CUDA graphs ({'; '.join(problems)})"
        if not allow_fallback:
            raise SystemExit(msg)
        print("WARNING:", msg, flush=True)
    else:
        print(f"{variant}: CUDA graphs in use for every slot", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traces", type=int, default=20)
    ap.add_argument("--variant", default="optimized")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--adversarial", action="store_true", help="append four seeded adversarial traces")
    ap.add_argument("--all-tails", action="store_true", help="exercise every final chunk after 128 tokens")
    ap.add_argument("--out", type=Path, default=Path("results/stress.json"))
    ap.add_argument("--allow-random-prompts", action="store_true",
                    help="run without --inputs (random token ids only, no real text, repeats or shared prefixes)")
    ap.add_argument("--allow-fallback", action="store_true",
                    help="do not fail when a graph variant runs without its CUDA graphs")
    args = ap.parse_args()

    if args.tiny:
        ctx, vocab, pool = load_tiny(), 512, []
    else:
        if not args.inputs.exists() and not args.allow_random_prompts:
            ap.error(f"{args.inputs} not found: run benchmark/prepare_inputs.py first "
                     "(or pass --allow-random-prompts)")
        ctx = load_real()
        vocab = int(ctx.target.config.vocab_size) - 1000   # stay inside real token ids
        pool = pool_from_inputs(args.inputs) if args.inputs.exists() else []

    rnd = random.Random(args.seed)
    report, bad_traces = [], 0
    cases = ["pressure" if i % 2 else "burst" for i in range(args.traces)]
    if args.adversarial:
        cases.extend(["margin", "shared", "saturated", "trigger"])
    if args.all_tails:
        cases.extend(f"tails-{n}" for n in range(1, CHUNK + 1, 16))
    if not cases:
        ap.error("select at least one trace")
    for t, kind in enumerate(cases):
        pressure = kind in ("pressure", "trigger")
        print(f"seed={args.seed} trace={t} kind={kind}", flush=True)
        if kind in ("pressure", "burst"):
            reqs, info = make_trace(rnd, pool, vocab, pressure), {}
        else:
            reqs, info = edge_trace(ctx, kind, args.seed, pool, vocab)
        ref = oracle(ctx, reqs)
        trial = replay(ctx, args.variant, reqs, pressure)
        if t == 0:
            check_graphs(ctx, args.variant, args.allow_fallback)
        wrong = []
        for r in reqs:
            got, want = trial["token_ids"][r["request_id"]], ref[r["request_id"]]
            if got != want:
                first = next((i for i, (a, b) in enumerate(zip(got, want)) if a != b), min(len(got), len(want)))
                wrong.append(dict(request_id=r["request_id"], prompt_len=len(r["prompt_ids"]),
                                  first_diff_position=first, got=got[first:first + 3], want=want[first:first + 3]))
        bad_traces += bool(wrong)
        print(f"trace {t:2d} {kind:8s} requests={len(reqs):2d} wrong={len(wrong)}", flush=True)
        for w in wrong:
            print("   ", w, flush=True)
        if wrong:
            info["repro_requests"] = reqs
        report.append(dict(trace=t, kind=kind, seed=args.seed, requests=len(reqs),
                           output_tokens=sum(len(v) for v in ref.values()), wrong=wrong, **info))
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(dict(variant=args.variant, seed=args.seed, traces=report), indent=1) + "\n")

    print(f"\n{len(report) - bad_traces}/{len(report)} traces fully exact. Wrote {args.out}")
    if bad_traces:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
