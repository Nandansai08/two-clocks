"""Mechanism 3 (drain one): exact, within the rules, and never a longer step."""
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from driver import load_tiny, oracle, strip  # noqa: E402
from submission import make_engine  # noqa: E402


def burst_like(seed=0):
    """Like the public Burst trace: 12 requests, 8 topics, prompts that share
    full chunks or repeat exactly, so some late requests need no prefill."""
    rnd = random.Random(seed)
    topic = [[rnd.randrange(1, 512) for _ in range(512)] for _ in range(8)]
    rows = [(0, 128), (1, 512), (2, 512), (3, 256), (4, 128), (5, 512), (6, 256),
            (7, 512), (0, 128), (1, 256), (2, 512), (3, 128)]
    return [dict(request_id=f"b{i}", arrival_ms=0, prompt_ids=topic[t][:n], output_tokens=24)
            for i, (t, n) in enumerate(rows)]


def run(ctx, variant, reqs):
    eng = make_engine(ctx, variant)
    eng.enable_trace()
    got = {r["request_id"]: [] for r in reqs}
    per_step = []
    arrivals = [strip(r) for r in reqs]
    while any(len(got[r["request_id"]]) < r["output_tokens"] for r in reqs):
        step = Counter()
        def emit(rid, tok):
            got[rid].append(tok)
            step[rid] += 1
        eng.step(arrivals, emit)
        arrivals = []
        per_step.append(step)
    return got, eng.trace, per_step


def test_drain_exact_and_within_rules():
    ctx = load_tiny()
    for seed in (0, 1):
        reqs = burst_like(seed)
        ref = oracle(ctx, reqs)
        for variant in ("optimized", "ablation", "no-drain"):
            got, trace, per_step = run(ctx, variant, reqs)
            assert got == ref, (variant, seed)
            extras = [s for s in trace if s["extra"]]
            if variant == "no-drain":
                assert not extras
                continue
            assert extras, variant                       # the queue backs up, so it fires
            for s in extras:
                assert s["prefill"] is None              # never in a step with a prefill chunk
                assert len(s["decoded"]) + 1 <= 8        # at most max_active decodes in the step
                assert s["extra"] in s["decoded"]
            for step in per_step:                        # rules: at most 8 commits per request per step
                assert all(n <= 8 for n in step.values())


def test_drain_frees_slots_no_later():
    """Counted in steps, the last request's first token never comes later."""
    ctx = load_tiny()
    reqs = burst_like(0)

    def last_first_token_step(variant):
        _, _, per_step = run(ctx, variant, reqs)
        first = {}
        for i, step in enumerate(per_step):
            for rid in step:
                first.setdefault(rid, i)
        return max(first.values())

    assert last_first_token_step("optimized") <= last_first_token_step("no-drain")


def test_drain_idle_without_queue():
    ctx = load_tiny()
    reqs = burst_like(0)[:8]                             # fits in the active slots
    _, trace, _ = run(ctx, "optimized", reqs)
    assert not any(s["extra"] for s in trace)
