import gc
import weakref
from unittest.mock import patch

import submission
from driver import load_tiny, oracle


def test_graphs_and_masks_belong_to_live_model():
    req = dict(request_id="r", arrival_ms=0, prompt_ids=[7] * 129, output_tokens=2)
    # Force the same module-local integer id without relying on allocator luck.
    with patch.object(submission, "id", new=lambda _: 42, create=True):
        for seed in (2, 3):
            ctx = load_tiny(seed)
            engine = submission.make_engine(ctx, "optimized")
            slots = submission._graph_slots(engine)
            assert slots[0].base is ctx.target.model
            assert submission._prefill_slots(engine)[1].base is ctx.target.model
            again = submission.make_engine(ctx, "optimized")
            assert submission._graph_slots(again)[0] is slots[0]
            got = []
            for i in range(3):
                engine.step([] if i else [req], lambda rid, t: got.append(t))
            assert got == oracle(ctx, [req])["r"]
            target, slot = weakref.ref(ctx.target), weakref.ref(slots[0])
            del ctx, slots, engine, again
            gc.collect()
            assert target() is None and slot() is None
