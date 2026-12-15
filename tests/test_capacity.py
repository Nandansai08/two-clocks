"""Reusing the same target across different admission limits."""
from driver import load_tiny, oracle
from submission import make_engine


def test_wider_replay_after_small_warmup():
    ctx = load_tiny()
    ctx.max_active = 1
    assert make_engine(ctx, "optimized").max_active == 1
    reqs = [dict(request_id=str(i), arrival_ms=0, prompt_ids=[i], output_tokens=10)
            for i in range(10)]
    ctx.max_active = 8
    ref = oracle(ctx, reqs)
    for limit in (8, 12):
        ctx.max_active = limit
        engine = make_engine(ctx, "optimized")
        got = {rid: [] for rid in ref}
        peak = 0
        for step in range(30):
            engine.step([] if step else reqs, lambda rid, tok: got[rid].append(tok))
            assert len(engine.active) <= 8
            peak = max(peak, sum(r.decoding for r in engine.active))
            if not engine.active and not engine.queue:
                break
        assert peak == 8
        assert got == ref
