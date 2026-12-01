"""CPU logic tests with a tiny random Qwen2 model (no downloads).

Run:  python -m pytest -q tests      (or)  python tests/test_engine.py

These check scheduling and exactness LOGIC only. Real exactness must be
confirmed on the Colab T4 in fp16 with driver.py, because batching and chunk
sizes change floating-point rounding there.
"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from driver import load_tiny, oracle, strip  # noqa: E402
from submission import make_engine  # noqa: E402


def run_engine(ctx, variant, reqs, release_every_steps=None):
    """Release requests in groups across steps, return emitted tokens."""
    eng = make_engine(ctx, variant)
    toks = {r["request_id"]: [] for r in reqs}
    per_step = {}
    def emit(rid, tok):
        assert isinstance(tok, int)
        toks[rid].append(tok)
        per_step[rid] = per_step.get(rid, 0) + 1
    pending = list(reqs)
    steps = 0
    while any(len(toks[r["request_id"]]) < r["output_tokens"] for r in reqs):
        if release_every_steps:
            due = pending[:release_every_steps]
            del pending[:release_every_steps]
        else:
            due, pending = pending, []
        per_step.clear()
        eng.step([strip(r) for r in due], emit)
        assert all(v <= 8 for v in per_step.values()), "more than 8 commits for a request in one step"
        steps += 1
        assert steps < 10_000
    return toks


def make_reqs(n, seed=1):
    rnd = random.Random(seed)
    base = [rnd.randrange(1, 512) for _ in range(300)]
    reqs = []
    for i in range(n):
        kind = i % 4
        if kind == 0:
            p = [rnd.randrange(1, 512)]                      # 1-token prompt
        elif kind == 1:
            p = base[: rnd.randrange(2, 300)]                # shared prefix
        elif kind == 2:
            p = base[:150] + [rnd.randrange(1, 512)]         # near match
        else:
            p = [rnd.randrange(1, 512) for _ in range(rnd.randrange(129, 700))]  # non-aligned long
        reqs.append(dict(request_id=f"r{i}", arrival_ms=0, prompt_ids=p,
                         output_tokens=rnd.choice([1, 2, 7, 64])))
    return reqs


def test_all_variants_exact_with_queueing():
    ctx = load_tiny()
    reqs = make_reqs(14)              # > 8 active, so the queue is exercised
    ref = oracle(ctx, reqs)
    for variant in ("baseline", "optimized", "ablation", "hybrid", "padded"):
        for every in (None, 3):       # all at once, and staggered arrivals
            got = run_engine(ctx, variant, reqs, every)
            for r in reqs:
                rid = r["request_id"]
                assert len(got[rid]) == r["output_tokens"], (variant, rid)
                assert got[rid] == ref[rid], (variant, every, rid)


def test_argmax_tie_lowest_id():
    from submission import InferenceEngine
    row = torch.tensor([[0, 0, 4, 0, 0, 0, 4, 0]], dtype=torch.float16)
    assert InferenceEngine._argmax(row) == 2


def test_unknown_variant_rejected():
    ctx = load_tiny()
    try:
        make_engine(ctx, "turbo")
    except ValueError:
        return
    raise AssertionError("expected ValueError")


if __name__ == "__main__":
    test_argmax_tie_lowest_id()
    test_unknown_variant_rejected()
    test_all_variants_exact_with_queueing()
    print("all tests passed")
