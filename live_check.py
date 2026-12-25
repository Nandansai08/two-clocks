"""Rehearsal for the live technical check (about one minute on a Colab T4).

The judges run a fixed mini-trace with the optimized adapter: four short burst
requests, and four steady streams followed by two long prompts. This script
builds a trace of that shape from the public inputs, runs it once, checks every
token against the single-request oracle, and prints the timestamp records
(arrival, first commit, TTFT, worst gap) plus the scheduler's per-step counters.

Usage (Colab T4, after run_practice.sh):   python live_check.py
CPU logic check:                           python live_check.py --tiny
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from driver import load_real, load_tiny, nearest_rank_p95, oracle, replay, tiny_inputs, warmup


def mini_trace(inputs: dict) -> dict:
    burst = [dict(request_id=f"m{i}", arrival_ms=t, prompt_ids=r["prompt_ids"][:128], output_tokens=24)
             for i, (r, t) in enumerate(zip(inputs["burst"][:4], (0, 0, 80, 160)))]
    steady = [r for r in inputs["pressure"] if r.get("steady")][:4]
    longs = [r for r in inputs["pressure"] if not r.get("steady")][:2]
    pressure = [dict(request_id=f"s{i}", arrival_ms=0, prompt_ids=r["prompt_ids"], output_tokens=r["output_tokens"],
                     steady=True) for i, r in enumerate(steady)]
    pressure += [dict(request_id=f"l{i}", arrival_ms=t, prompt_ids=r["prompt_ids"], output_tokens=r["output_tokens"],
                      steady=False) for i, (r, t) in enumerate(zip(longs, (0, 40)))]
    return dict(burst=burst, pressure=pressure)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--variant", default="optimized")
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--tiny", action="store_true")
    ap.add_argument("--out", type=Path, default=None,
                    help="default: results/live-check.json (results/tiny-live-check.json with --tiny)")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("results/tiny-live-check.json" if args.tiny else "results/live-check.json")

    if args.tiny:
        ctx, inputs = load_tiny(), tiny_inputs(Path("public-workloads.json"))
    else:
        ctx, inputs = load_real(), json.loads(args.inputs.read_text())
    traces = mini_trace(inputs)
    warmup(ctx, args.variant)
    record = {}
    all_exact = True
    for name, reqs in traces.items():
        pressure = name == "pressure"
        ref = oracle(ctx, reqs)
        tr = replay(ctx, args.variant, reqs, pressure, trace=True)
        exact = {r["request_id"]: tr["token_ids"][r["request_id"]] == ref[r["request_id"]] for r in reqs}
        all_exact &= all(exact.values())
        print(f"\n== {name}: {args.variant}, {sum(exact.values())}/{len(reqs)} requests exact")
        print(f"  {'request':8s} {'prompt':>6s} {'arrival':>9s} {'first':>9s} {'TTFT':>8s} {'worst gap':>9s} {'tokens':>6s}  exact")
        ttfts, gaps = [], []
        for r in reqs:
            rid = r["request_id"]
            c, a = tr["commit_ms"][rid], tr["scheduled_arrival_ms"][rid]
            gap = max((y - x for x, y in zip(c, c[1:])), default=0.0)
            ttfts.append(c[0] - a)
            if r.get("steady"):
                gaps.append(gap)
            print(f"  {rid:8s} {len(r['prompt_ids']):6d} {a:9.1f} {c[0]:9.1f} {c[0] - a:8.1f} {gap:9.1f} "
                  f"{len(c):6d}  {'yes' if exact[rid] else 'NO'}{'  (steady)' if r.get('steady') else ''}")
        print(f"  p95 TTFT {nearest_rank_p95(ttfts):.1f} ms" +
              (f", p95 worst gap of steady streams {nearest_rank_p95(gaps):.1f} ms" if gaps else ""))
        for s in tr["trace"]:
            for e in s["reuse"]:
                print(f"  prefix reuse at t={s['t_ms']:.1f} ms: {e}")
        print("  first scheduler steps (t = step start; decode first, then one prefill chunk):")
        for s in tr["trace"][:8]:
            p = s["prefill"]
            chunk = (f"prefill {p['rid']} tokens {p['start']}..{p['start'] + p['tokens']}"
                     f" [{p['path']}]{' -> first token' if p['first_token'] else ''}"
                     if p else "no prefill")
            print(f"    t={s['t_ms']:8.1f}  decode {len(s['decoded'])} req in {s['decode_ms']:6.1f} ms | "
                  f"{chunk} in {s['prefill_ms']:6.1f} ms")
        record[name] = dict(exact=exact, trial={k: v for k, v in tr.items() if k != "trace"}, steps=tr["trace"])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"\n{'ALL EXACT' if all_exact else 'MISMATCH FOUND'}. Wrote {args.out}")
    if not all_exact:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
