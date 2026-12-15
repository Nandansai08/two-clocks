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
    for variant in ("baseline", "optimized", "ablation", "no-prefix-cache", "no-drain", "decode-graphs", "hybrid", "padded"):
        for every in (None, 3):       # all at once, and staggered arrivals
            got = run_engine(ctx, variant, reqs, every)
            for r in reqs:
                rid = r["request_id"]
                assert len(got[rid]) == r["output_tokens"], (variant, rid)
                assert got[rid] == ref[rid], (variant, every, rid)


def test_graph_prefill_every_chunk_length():
    """Prompt lengths around every chunk boundary, so the graph prefill uses
    full 128-token chunks, 1-token chunks and odd-sized last chunks."""
    ctx = load_tiny()
    rnd = random.Random(7)
    lengths = [1, 2, 3, 127, 128, 129, 255, 256, 257, 300, 640, 767, 768]
    reqs = [dict(request_id=f"L{n}", arrival_ms=0, prompt_ids=[rnd.randrange(1, 512) for _ in range(n)],
                 output_tokens=rnd.choice([1, 5, 16])) for n in lengths]
    ref = oracle(ctx, reqs)
    for variant in ("optimized", "decode-graphs"):
        got = run_engine(ctx, variant, reqs, 2)
        for r in reqs:
            assert got[r["request_id"]] == ref[r["request_id"]], (variant, r["request_id"])


def test_prefix_reuse_exact():
    """Repeated prompts (shorter, equal and longer budgets than the first copy),
    prompts that are chunk-aligned prefixes of earlier ones, near matches and
    non-aligned shared prefixes, released together and staggered."""
    ctx = load_tiny()
    rnd = random.Random(11)
    a = [rnd.randrange(1, 512) for _ in range(700)]
    b = [rnd.randrange(1, 512) for _ in range(300)]
    near = list(a[:400]); near[300] = (near[300] + 1) % 512
    specs = [("a512", a[:512], 10), ("a512x", a[:512], 4), ("a512y", a[:512], 30),   # repeats: follow + fork
             ("a256", a[:256], 6),                                                  # whole prompt = 2 donor chunks
             ("a300", a[:300], 5), ("a700", a[:700], 3),                            # partial reuse, longer
             ("near", near, 5), ("b300", b, 7), ("b300x", b, 7), ("b1", b[:1], 3),
             ("a128", a[:128], 64), ("a128x", a[:128], 64)]
    reqs = [dict(request_id=rid, arrival_ms=0, prompt_ids=p, output_tokens=n) for rid, p, n in specs]
    ref = oracle(ctx, reqs)
    for variant in ("optimized", "ablation"):
        for every in (None, 1, 4):
            got = run_engine(ctx, variant, reqs, every)
            for r in reqs:
                assert got[r["request_id"]] == ref[r["request_id"]], (variant, every, r["request_id"])


def test_prefix_reuse_events():
    ctx = load_tiny()
    rnd = random.Random(3)
    a = [rnd.randrange(1, 512) for _ in range(512)]
    reqs = [dict(request_id="x", arrival_ms=0, prompt_ids=a, output_tokens=5),
            dict(request_id="y", arrival_ms=0, prompt_ids=a[:256], output_tokens=5),
            dict(request_id="z", arrival_ms=0, prompt_ids=a, output_tokens=9)]
    eng = make_engine(ctx, "optimized")
    eng.enable_trace()
    left = {r["request_id"]: r["output_tokens"] for r in reqs}
    def emit(rid, tok):
        left[rid] -= 1
    eng.step([strip(reqs[0])], emit)
    while left["x"] > 0:
        eng.step([], emit)
    eng.step([strip(r) for r in reqs[1:]], emit)
    held = [r for r in eng.active if r.rid in ("y", "z")]
    assert len(held) == 2
    while any(v > 0 for v in left.values()):
        eng.step([], emit)
    # The KV state of a request that reused chunks (y) or forked from a leader
    # (z) must equal, bit for bit, the state of the same request run alone.
    for r in held:
        solo = make_engine(ctx, "baseline")
        solo.step([dict(request_id=r.rid, arrival_ms=0, prompt_ids=r.prompt_ids,
                        output_tokens=r.output_tokens)], lambda *x: None)
        mine = solo.active[0]
        while not mine.done:
            solo.step([], lambda *x: None)
        for li in range(solo.n_layers):
            assert torch.equal(mine.cache.layers[li].keys, r.cache.layers[li].keys), (r.rid, li)
            assert torch.equal(mine.cache.layers[li].values, r.cache.layers[li].values), (r.rid, li)
    ev = [e for s in eng.trace for e in s["reuse"]]
    kinds = {(e["rid"], e["kind"]) for e in ev}
    assert ("y", "chunks") in kinds and ("z", "follow") in kinds and ("z", "fork") in kinds, ev
    prefilled = sum(s["prefill"]["tokens"] for s in eng.trace if s["prefill"])
    assert prefilled == 512, prefilled          # only x's prompt was ever computed


def test_trace_counters():
    ctx = load_tiny()
    reqs = make_reqs(5)
    eng = make_engine(ctx, "no-prefix-cache")
    eng.enable_trace()
    left = {r["request_id"]: r["output_tokens"] for r in reqs}
    def emit(rid, tok):
        left[rid] -= 1
    eng.step([strip(r) for r in reqs], emit)
    while any(v > 0 for v in left.values()):
        eng.step([], emit)
    chunks = [s["prefill"] for s in eng.trace if s["prefill"]]
    assert sum(c["tokens"] for c in chunks) == sum(len(r["prompt_ids"]) for r in reqs)
    assert all(c["path"] == "segments" for c in chunks)   # graph path, run eagerly on CPU
    assert sum(c["first_token"] for c in chunks) == len(reqs)
    assert sum(len(s["decoded"]) for s in eng.trace) == sum(r["output_tokens"] - 1 for r in reqs)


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
    test_graph_prefill_every_chunk_length()
    test_trace_counters()
    test_prefix_reuse_exact()
    test_prefix_reuse_events()
    print("all tests passed")
