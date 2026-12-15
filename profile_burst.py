"""Run after setup and input preparation. No changes to timed driver runs.

The traced pass synchronizes at phase boundaries. Host API time can overlap GPU
work and must not be added to it. Keep the Chrome trace for timeline inspection.
"""
import json
import math
import time
from pathlib import Path
from unittest.mock import patch

import torch
from torch.profiler import ProfilerActivity, profile, record_function

import driver
from submission import InferenceEngine


class Probe(InferenceEngine):
    def __init__(self, *args):
        super().__init__(*args)
        self.admissions = {}
        self.first = set()

    def _on_admit(self, r, emit):
        self.admissions[r.rid] = (time.perf_counter() - self._t0) * 1000
        return super()._on_admit(r, emit)

    def step(self, arrivals, emit):
        def mark(rid, token):
            if rid not in self.first:
                self.first.add(rid)
                with record_function("first/" + rid):
                    emit(rid, token)
            else:
                emit(rid, token)
        return super().step(arrivals, mark)


def tail(trial):
    times = sorted((c[0] - trial["scheduled_arrival_ms"][rid], rid)
                   for rid, c in trial["commit_ms"].items())
    return times[math.ceil(.95 * len(times)) - 1]


def phases(trial, admissions):
    ttft, rid = tail(trial)
    start = trial["scheduled_arrival_ms"][rid]
    end = trial["commit_ms"][rid][0]
    def overlap(a, b):
        return max(0, min(end, b) - max(start, a))
    dec = pre = 0
    for s in trial["trace"]:
        a = s["t_ms"]
        b = a + s["decode_ms"]
        dec += overlap(a, b)
        pre += overlap(b, b + s["prefill_ms"])
    return dict(rid=rid, ttft_ms=ttft, release_to_admit_ms=admissions[rid] - start,
                admit_to_token_ms=end - admissions[rid], decode_phase_ms=dec,
                prefill_phase_ms=pre, outside_phases_ms=ttft - dec - pre)


def analyze(path, trial):
    ttft, rid = tail(trial)
    events = json.loads(path.read_bytes())["traceEvents"]
    # Anchor the window at the first commit marker (Kineto timestamps in us).
    end = next(e["ts"] for e in events if e.get("name") == "first/" + rid
               and e.get("cat") == "user_annotation" and e.get("ph") == "X")
    start = end - 1000 * ttft
    zero = end - 1000 * trial["commit_ms"][rid][0]
    kernels, launches = [], []
    for e in events:
        if e.get("ph") != "X" or "dur" not in e:
            continue
        a, b = max(e["ts"], start), min(e["ts"] + e["dur"], end)
        if b <= a:
            continue
        if e.get("cat") == "kernel":
            kernels.append((a, b))
        if e.get("cat") in ("cuda_runtime", "cuda_driver") and "Launch" in e["name"]:
            launches.append((a, b))

    def union(spans):
        merged = []
        for a, b in sorted(spans):
            if merged and a <= merged[-1][1]:
                merged[-1] = (merged[-1][0], max(b, merged[-1][1]))
            else:
                merged.append((a, b))
        return merged

    def ms(spans):
        return sum(b - a for a, b in spans) / 1000

    busy, api = union(kernels), union(launches)
    pre = []
    for s in trial["trace"]:
        t = zero + (s["t_ms"] + s["decode_ms"]) * 1000
        pre.append((t, t + s["prefill_ms"] * 1000))
    return dict(kernel_count=len(kernels), launch_calls=len(launches),
                host_launch_ms=ms(api) if api else None,
                kernel_busy_ms=ms(busy) if busy else None,
                launch_outside_kernels_ms=ms(union(api + busy)) - ms(busy) if api and busy else None,
                prefill_kernel_ms=sum(max(0, min(b, y) - max(a, x)) for a, b in busy
                                      for x, y in pre) / 1000 if busy else None)


def main():
    ctx = driver.load_real()
    reqs = json.loads(Path("public-inputs.json").read_text())["burst"]
    driver.warmup(ctx, "optimized")
    ref = driver.oracle(ctx, reqs)
    normal = driver.replay(ctx, "optimized", reqs, False)
    assert normal["token_ids"] == ref
    out = Path("results")
    out.mkdir(exist_ok=True)
    path = out / "burst-chrome.json"
    result = dict(uninstrumented=driver.metrics(normal, reqs, ref, False))
    for label in ("traced", "profiled"):
        engine = Probe(ctx, "optimized")
        with patch.object(driver, "make_engine", return_value=engine):
            if label == "profiled":
                with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                    tr = driver.replay(ctx, "optimized", reqs, False, trace=True)
                prof.export_chrome_trace(str(path))
                del prof
            else:
                tr = driver.replay(ctx, "optimized", reqs, False, trace=True)
        assert tr["token_ids"] == ref
        result[label] = phases(tr, engine.admissions)
        print(label, result[label], flush=True)
        if label == "profiled":
            result[label].update(analyze(path, tr))
    print(json.dumps(result, indent=2))
    (out / "burst-profile.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
