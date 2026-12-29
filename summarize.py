"""Recompute the report metrics from a raw practice file (CPU only, no torch needed).

    python summarize.py results/practice.json            # prints a table
    python summarize.py results/practice.json --out results/practice-summary.json

For each workload and variant it reports, per trial and as the median of the
trials (the same aggregation as the scoring rules):

  * agreement with baseline: fraction of requests whose full token list equals
    the baseline variant's (the baseline is the reference engine). driver.py also
    checks every token against the single-request oracle while it runs;
  * makespan: last commit minus earliest scheduled arrival;
  * p95 TTFT: nearest rank over every request (first commit minus scheduled arrival);
  * Pressure only: p95 worst gap over the steady streams, which are found by
    their fixture flag in public-workloads.json (s0..s3 in the public trace);
  * peak allocated MiB as recorded by the driver.

It also prints the projected latency points for the practice pair,
20 * min(1, B / (2 * T)), using the baseline median B and the optimized median T.
This is only a projection: official points come from the private traces.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def p95(values):
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def median(xs):
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def trial_metrics(trial, reference, steady):
    toks, commits, sched = trial["token_ids"], trial["commit_ms"], trial["scheduled_arrival_ms"]
    rids = list(toks)
    m = dict(
        agree_with_baseline=sum(toks[r] == reference[r] for r in rids) / len(rids),
        makespan_ms=max(c[-1] for c in commits.values()) - min(sched.values()),
        p95_ttft_ms=p95([commits[r][0] - sched[r] for r in rids]),
        peak_allocated_mib=trial["peak_allocated_mib"],
    )
    if steady:
        m["p95_worst_gap_ms"] = p95([max((b - a for a, b in zip(commits[r], commits[r][1:])), default=0.0)
                                     for r in steady])
    return m


def summarize(raw, workloads_file):
    fixture = json.loads(Path(workloads_file).read_text())
    out = dict(environment=raw["environment"], workloads={}, projected_practice_points={})
    for name, per in raw["workloads"].items():
        # Variants run on their own (e.g. results/drain-ab.json) have no baseline:
        # then agreement is measured against the first variant in the file.
        ref_variant = "baseline" if "baseline" in per else next(iter(per))
        reference = per[ref_variant]["trials"][0]["token_ids"]
        steady = [r["request_id"] for r in fixture.get(name, [])
                  if r.get("steady") and r["request_id"] in reference]
        out["workloads"][name] = {}
        out.setdefault("agreement_reference", {})[name] = ref_variant
        for variant, v in per.items():
            ms = [trial_metrics(t, reference, steady) for t in v["trials"]]
            out["workloads"][name][variant] = dict(
                median={k: median([m[k] for m in ms]) for k in ms[0]},
                min_agree_with_baseline=min(m["agree_with_baseline"] for m in ms),
                trials=ms)
        key = "p95_worst_gap_ms" if steady else "p95_ttft_ms"
        if "optimized" in per and "baseline" in per:
            b = out["workloads"][name]["baseline"]["median"][key]
            t = out["workloads"][name]["optimized"]["median"][key]
            # One wrong token in a trace zeroes its latency points.
            exact = out["workloads"][name]["optimized"]["min_agree_with_baseline"] == 1.0
            out["projected_practice_points"][name] = dict(
                metric=key, baseline_ms=b, optimized_ms=t, speedup=b / max(0.001, t), exact=exact,
                points=20 * min(1.0, b / (2 * max(0.001, t))) if exact else 0.0)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("raw", type=Path, nargs="?", default=Path("results/practice.json"))
    ap.add_argument("--workloads", type=Path, default=Path("public-workloads.json"))
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    s = summarize(json.loads(args.raw.read_text()), args.workloads)
    print("environment:", s["environment"])
    for name, ref in s["agreement_reference"].items():
        if ref != "baseline":
            print(f"{name}: no baseline variant in this file; agreement is measured against {ref!r}")
    for name, per in s["workloads"].items():
        print(f"\n{name}")
        cols = list(next(iter(per.values()))["median"])
        print("  " + f"{'variant':10s}" + "".join(f"{c:>22s}" for c in cols))
        for variant, v in per.items():
            print("  " + f"{variant:10s}" + "".join(f"{v['median'][c]:22.2f}" for c in cols))
    print()
    for name, p in s["projected_practice_points"].items():
        print(f"{name}: {p['metric']} baseline {p['baseline_ms']:.0f} ms, optimized {p['optimized_ms']:.0f} ms, "
              f"{p['speedup']:.2f}x, projected {p['points']:.2f}/20 on the practice trace")
    if args.out:
        args.out.write_text(json.dumps(s, indent=1) + "\n")
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
