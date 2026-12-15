import random
from unittest.mock import patch

import submission
from driver import load_tiny, oracle, replay


def test_collision_across_and_within_chunk_depths():
    ctx = load_tiny()
    rnd = random.Random(26)
    p = [rnd.randrange(512) for _ in range(384)]
    q = p.copy()
    q[127] ^= 1
    for length in (256, 257, 384):
        reqs = [dict(request_id=str(i), arrival_ms=0, prompt_ids=ids, output_tokens=3)
                for i, ids in enumerate((p[:length], q[:length], p[:128]))]
        ref = oracle(ctx, reqs)
        # Only the hash chain collides. Python dict equality still works.
        with patch.object(submission, "hash", return_value=0, create=True):
            for variant in ("ablation", "optimized"):
                assert replay(ctx, variant, reqs, False)["token_ids"] == ref
