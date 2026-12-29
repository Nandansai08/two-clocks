"""Practice replay driver for Drafts on Two Clocks.

Follows the "Run your practice experiment" section of the problem statement:

  * warm up each variant with two requests (32 x token 17, 160 x token 21, 3 tokens each);
  * then, per trial: fresh engine, reset peak-memory stats, start a host monotonic
    clock, release requests at their scheduled times (ties in fixture order),
    timestamp every commit inside the emit callback, sleep until the next release
    when no work is left, stop when every request has its full token budget;
  * Pressure: the four `steady` streams are released at 0; the first instant any of
    them commits its 4th token is the trigger, and every other request is released
    at trigger + its fixture offset;
  * 3 trials per variant per workload; every token is checked against a
    single-request oracle (the reference engine run on one request at a time).

Writes the required raw file (results/practice.json), a readable summary
(results/summary.json) with exact fraction, makespan, p95 TTFT and p95 worst gap,
and results/trace.json: one extra, untimed-for-scoring replay per variant with the
engine's per-step counters switched on (what each step decoded, which prefill
chunk it ran, whether that chunk was replayed from CUDA graphs, time per phase).

Usage (Colab T4, after `python benchmark/setup_t4.py` and preparing inputs):
    python driver.py --inputs public-inputs.json --out results/practice.json

CPU smoke test with a tiny random Qwen2 model (no downloads; checks logic only):
    python driver.py --tiny --out results/tiny-practice.json

Extra variants for the report (separate file, same format):
    python driver.py --variants decode-graphs --out results/decode-graphs.json
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from types import SimpleNamespace

import torch

from submission import make_engine

TARGET = "Qwen/Qwen2.5-1.5B"
TARGET_REVISION = "8faed761d45a263340a0528343f099c05c9a4323"
VARIANTS = ("baseline", "optimized", "ablation")
WARMUP = [
    dict(request_id="warm0", arrival_ms=0, prompt_ids=[17] * 32, output_tokens=3),
    dict(request_id="warm1", arrival_ms=0, prompt_ids=[21] * 160, output_tokens=3),
]


# ---------------------------------------------------------------- utilities
def nearest_rank_p95(values: list[float]) -> float:
    s = sorted(values)
    return s[max(0, math.ceil(0.95 * len(s)) - 1)]


def sync(device: str) -> None:
    if device == "cuda":
        torch.cuda.synchronize()


def strip(req: dict) -> dict:
    """What the engine is allowed to see: no `steady` label."""
    return dict(request_id=req["request_id"], arrival_ms=req["arrival_ms"],
                prompt_ids=req["prompt_ids"], output_tokens=req["output_tokens"])


# ------------------------------------------------------------------ replay
def replay(ctx, variant: str, requests: list[dict], pressure: bool, trace: bool = False) -> dict:
    """One timed replay with a fresh engine. Returns the raw trial record.
    With trace=True the engine also records per-step counters (returned under
    "trace"); this adds GPU synchronisations, so traced runs are not timed runs."""
    engine = make_engine(ctx, variant)
    if trace:
        engine.enable_trace()
    budget = {r["request_id"]: r["output_tokens"] for r in requests}
    tokens = {rid: [] for rid in budget}
    commits = {rid: [] for rid in budget}

    if pressure:
        steady = [r for r in requests if r.get("steady")]
        delayed = [r for r in requests if not r.get("steady")]
        sched = {r["request_id"]: float(r["arrival_ms"]) for r in steady}
        pending = list(steady)          # released by absolute time
        held = list(delayed)            # released relative to the trigger
    else:
        sched = {r["request_id"]: float(r["arrival_ms"]) for r in requests}
        pending = list(requests)
        held = []
    trigger = {"t": None}
    steady_ids = {r["request_id"] for r in requests if r.get("steady")}
    released: set[str] = set()
    step_commits: dict[str, int] = {}   # commits per request in the current step

    if ctx.device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    sync(ctx.device)
    t0 = time.monotonic()
    if trace:
        engine._t0 = time.perf_counter()   # step times in the trace use the replay's zero

    def now_ms() -> float:
        return (time.monotonic() - t0) * 1000.0

    def emit(rid: str, tok: int) -> None:
        if not isinstance(tok, int) or isinstance(tok, bool):
            raise TypeError(f"emit token must be a Python int, got {type(tok)}")
        if rid not in released:
            raise RuntimeError(f"{rid} committed a token before it was released")
        step_commits[rid] = step_commits.get(rid, 0) + 1
        if step_commits[rid] > 8:
            raise RuntimeError(f"{rid} committed more than 8 tokens in one step")
        t = now_ms()
        tokens[rid].append(tok)
        commits[rid].append(t)
        if len(tokens[rid]) > budget[rid]:
            raise RuntimeError(f"{rid} emitted more than its budget")
        if pressure and trigger["t"] is None and rid in steady_ids and len(tokens[rid]) == 4:
            trigger["t"] = t
            for r in held:
                sched[r["request_id"]] = t + float(r["arrival_ms"])
            pending.extend(held)
            held.clear()

    order = {r["request_id"]: i for i, r in enumerate(requests)}
    while True:
        done = all(len(tokens[rid]) == budget[rid] for rid in budget)
        if done:
            break
        t = now_ms()
        due = sorted([r for r in pending if sched[r["request_id"]] <= t],
                     key=lambda r: (sched[r["request_id"]], order[r["request_id"]]))
        for r in due:
            pending.remove(r)
            released.add(r["request_id"])
        busy = any(len(tokens[rid]) < budget[rid] for rid in released)
        if not due and not busy:
            if not pending:
                raise RuntimeError("deadlock: no work and nothing pending (trigger never fired?)")
            wait = min(sched[r["request_id"]] for r in pending) - now_ms()
            if wait > 0:
                time.sleep(wait / 1000.0)
            continue
        # Delayed Pressure requests carry their absolute release time (trigger + offset).
        step_commits.clear()
        engine.step([dict(strip(r), arrival_ms=sched[r["request_id"]]) for r in due], emit)
        if now_ms() > 90_000:
            raise TimeoutError("replay exceeded the 90 s deadline")

    peak = torch.cuda.max_memory_allocated() / 2**20 if ctx.device == "cuda" else 0.0
    out = dict(peak_allocated_mib=peak, token_ids=tokens,
               scheduled_arrival_ms=sched, commit_ms=commits)
    if trace:
        out["trace"] = engine.trace
    return out


def trace_summary(steps: list[dict]) -> dict:
    """Aggregate counters from one traced replay."""
    dec = [s for s in steps if s["decoded"]]
    pre = [s for s in steps if s["prefill"]]
    full = [s for s in pre if s["prefill"]["tokens"] == 128]
    # decode_ms also covers the drain's extra decode (s["extra"]), so count that token too.
    decode_tokens = sum(len(s["decoded"]) + bool(s.get("extra")) for s in dec)
    return dict(
        steps=len(steps),
        decode_tokens=decode_tokens,
        extra_decode_tokens=sum(bool(s.get("extra")) for s in dec),
        decode_ms_per_request=sum(s["decode_ms"] for s in dec) / max(1, decode_tokens),
        prefill_chunks=len(pre),
        prefill_chunks_graphed=sum(s["prefill"]["path"] == "graph" for s in pre),
        prefill_ms_per_full_chunk=sum(s["prefill_ms"] for s in full) / max(1, len(full)),
        max_step_ms=max((s["decode_ms"] + s["prefill_ms"] for s in steps), default=0.0),
        reused_prompt_tokens=sum(e["tokens"] for s in steps for e in s.get("reuse", []) if e["kind"] == "chunks"),
        followers=sum(e["kind"] == "follow" for s in steps for e in s.get("reuse", [])),
        copied_tokens=sum(sum(s.get("followed", {}).values()) for s in steps),
    )


def warmup(ctx, variant: str) -> None:
    engine = make_engine(ctx, variant)
    left = {r["request_id"]: r["output_tokens"] for r in WARMUP}
    def emit(rid, tok):
        left[rid] -= 1
    engine.step([dict(r) for r in WARMUP], emit)
    while any(v > 0 for v in left.values()):
        engine.step([], emit)
    sync(ctx.device)


# ------------------------------------------------------------------ oracle
def oracle(ctx, requests: list[dict]) -> dict:
    """Each request alone through the reference engine (128-token chunks, greedy)."""
    out = {}
    for r in requests:
        engine = make_engine(ctx, "baseline")
        toks: list[int] = []
        engine.step([strip(r)], lambda rid, tok: toks.append(tok))
        while len(toks) < r["output_tokens"]:
            engine.step([], lambda rid, tok: toks.append(tok))
        out[r["request_id"]] = toks
    return out


# ----------------------------------------------------------------- metrics
def metrics(trial: dict, requests: list[dict], ref: dict, pressure: bool) -> dict:
    sched, commits, toks = trial["scheduled_arrival_ms"], trial["commit_ms"], trial["token_ids"]
    rids = [r["request_id"] for r in requests]
    exact = sum(toks[rid] == ref[rid] for rid in rids) / len(rids)
    ttft = [commits[rid][0] - sched[rid] for rid in rids]
    makespan = max(c[-1] for c in commits.values()) - min(sched.values())
    m = dict(exact_fraction=exact, makespan_ms=makespan, p95_ttft_ms=nearest_rank_p95(ttft),
             peak_allocated_mib=trial["peak_allocated_mib"])
    if pressure:
        gaps = []
        for r in requests:
            if r.get("steady"):
                c = commits[r["request_id"]]
                gaps.append(max(b - a for a, b in zip(c, c[1:])) if len(c) > 1 else 0.0)
        m["p95_worst_gap_ms"] = nearest_rank_p95(gaps)
    return m


def median(xs):
    s = sorted(xs)
    return s[len(s) // 2] if len(s) % 2 else 0.5 * (s[len(s) // 2 - 1] + s[len(s) // 2])


# ------------------------------------------------------------------- setup
def load_real():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    model = AutoModelForCausalLM.from_pretrained(TARGET, revision=TARGET_REVISION, dtype=torch.float16,
                                                 attn_implementation="sdpa").to("cuda").eval()
    tok = AutoTokenizer.from_pretrained(TARGET, revision=TARGET_REVISION)
    return SimpleNamespace(target=model, device="cuda", eos_id=int(tok.eos_token_id), max_active=8)


def load_tiny(seed: int = 0):
    """Tiny random Qwen2 on CPU, fp32. Checks scheduling and exactness logic only."""
    from transformers import Qwen2Config, Qwen2ForCausalLM
    torch.manual_seed(seed)
    cfg = Qwen2Config(vocab_size=512, hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=1024)
    model = Qwen2ForCausalLM(cfg).eval()
    return SimpleNamespace(target=model, device="cpu", eos_id=0, max_active=8)


def tiny_inputs(kit_workloads: Path, seed: int = 0) -> dict:
    """Same lengths/arrivals/steady flags as the public fixture, random token ids."""
    g = torch.Generator().manual_seed(seed)
    manifest = json.loads(kit_workloads.read_text())
    out = {}
    for name in ("burst", "pressure"):
        out[name] = [dict(request_id=r["request_id"], arrival_ms=r["arrival_ms"],
                          prompt_ids=torch.randint(1, 512, (r["prompt_tokens"],), generator=g).tolist(),
                          output_tokens=r["output_tokens"], steady=r.get("steady", False))
                     for r in manifest[name]]
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--inputs", type=Path, default=Path("public-inputs.json"))
    ap.add_argument("--out", type=Path, default=None,
                    help="raw output (default: results/practice.json, or results/tiny-practice.json with --tiny)")
    ap.add_argument("--trials", type=int, default=3)
    ap.add_argument("--variants", default=",".join(VARIANTS),
                    help="comma-separated engine variants (default: baseline,optimized,ablation)")
    ap.add_argument("--trace-out", type=Path, default=None,
                    help="where to write the per-step counters (default: trace.json next to --out); "
                         "pass 'none' to skip the traced replays")
    ap.add_argument("--tiny", action="store_true", help="CPU logic test with a tiny random model")
    ap.add_argument("--workloads", type=Path, default=Path("public-workloads.json"),
                    help="kit fixture, used by --tiny to copy lengths and arrivals")
    args = ap.parse_args()
    if args.out is None:
        args.out = Path("results/tiny-practice.json" if args.tiny else "results/practice.json")

    if args.tiny:
        ctx = load_tiny()
        inputs = tiny_inputs(args.workloads)
        import transformers
        env = dict(gpu="cpu (tiny random model)", torch=torch.__version__,
                   transformers=transformers.__version__, target_revision="tiny-random")
    else:
        import transformers
        ctx = load_real()
        inputs = json.loads(args.inputs.read_text())
        env = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__,
                   transformers=transformers.__version__, target_revision=TARGET_REVISION)

    variants = [v for v in args.variants.split(",") if v]
    trace_out = args.trace_out or args.out.with_name(args.out.stem.replace("practice", "trace") + ".json")
    if trace_out == args.out:
        trace_out = args.out.with_suffix(".trace.json")
    do_trace = args.trace_out is None or str(args.trace_out).lower() != "none"
    result = dict(environment=env, workloads={})
    summary = dict(environment=env, workloads={})
    traces = dict(environment=env, workloads={})
    for name in [n for n in ("burst", "pressure") if n in inputs]:
        reqs, pressure = inputs[name], name == "pressure"
        print(f"[{name}] computing oracle ...", flush=True)
        ref = oracle(ctx, reqs)
        result["workloads"][name] = {}
        summary["workloads"][name] = {}
        traces["workloads"][name] = {}
        for variant in variants:
            warmup(ctx, variant)
            trials, ms = [], []
            for i in range(args.trials):
                tr = replay(ctx, variant, reqs, pressure)
                trials.append(tr)
                ms.append(metrics(tr, reqs, ref, pressure))
                print(f"[{name}] {variant:9s} trial {i}: {ms[-1]}", flush=True)
            result["workloads"][name][variant] = dict(trials=trials)
            keys = ms[0].keys()
            summary["workloads"][name][variant] = dict(
                median={k: median([m[k] for m in ms]) for k in keys},
                min_exact_fraction=min(m["exact_fraction"] for m in ms),
                trials=ms)
            if do_trace:
                tr = replay(ctx, variant, reqs, pressure, trace=True)
                agg = trace_summary(tr["trace"])
                traces["workloads"][name][variant] = dict(
                    summary=agg, metrics=metrics(tr, reqs, ref, pressure), steps=tr["trace"],
                    commit_ms=tr["commit_ms"], scheduled_arrival_ms=tr["scheduled_arrival_ms"])
                print(f"[{name}] {variant:9s} traced: {agg}", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1) + "\n")
    summary_path = args.out.with_name(args.out.stem.replace("practice", "summary") + ".json")
    if summary_path == args.out:
        summary_path = args.out.with_suffix(".summary.json")
    summary_path.write_text(json.dumps(summary, indent=1) + "\n")
    print(f"wrote {args.out} and {summary_path}")
    if do_trace:
        trace_out.write_text(json.dumps(traces, indent=1) + "\n")
        print(f"wrote {trace_out}")
    inexact = []
    for name, per in summary["workloads"].items():
        for variant, s in per.items():
            print(name, variant, {k: round(v, 3) for k, v in s["median"].items()},
                  "min exact", s["min_exact_fraction"])
            if s["min_exact_fraction"] < 1.0:
                inexact.append(f"{name}/{variant}")
    if inexact:
        print("NOT EXACT:", ", ".join(inexact))
        raise SystemExit(1)


if __name__ == "__main__":
    main()
