"""Paired, untimed-for-scoring scheduling experiments. Run after setup_t4.py."""
import json
import statistics
from pathlib import Path
from unittest.mock import patch

import driver
import submission


class DrainOne(submission.InferenceEngine):
    """One extra decode for the shortest remaining stream when the queue backs up."""
    idle_only = False

    def _graph_decode(self, reqs, emit):
        out = super()._graph_decode(reqs, emit)
        if self.queue and (not self.idle_only or not any(r.in_prefill for r in self.active)):
            live = [r for r in reqs if r.decoding]
            if live:
                r = min(live, key=lambda x: x.output_tokens - x.produced)
                super()._graph_decode([r], emit)
        return out


class IdleOnly(DrainOne):
    idle_only = True


def main():
    ctx = driver.load_real()
    driver.warmup(ctx, "optimized")
    data = json.loads(Path("public-inputs.json").read_text())
    results = {}
    for name in ("burst", "pressure"):
        reqs = data[name]
        ref = driver.oracle(ctx, reqs)
        paths = [submission.InferenceEngine, DrainOne, IdleOnly]
        results[name] = runs = {p.__name__: [] for p in paths}
        for i in range(3):
            for cls in paths[i:] + paths[:i]:
                with patch.object(driver, "make_engine", cls):
                    tr = driver.replay(ctx, "optimized", reqs, name == "pressure")
                m = driver.metrics(tr, reqs, ref, name == "pressure")
                assert tr["token_ids"] == ref, (name, cls, i)
                runs[cls.__name__].append(m)
                print(name, cls.__name__, i, m, flush=True)
                Path("results/schedules.json").write_text(json.dumps(results, indent=2))
        for k, trials in runs.items():
            print("MEDIAN", name, k, {f: round(statistics.median(t[f] for t in trials), 2)
                                      for f in trials[0]}, flush=True)


if __name__ == "__main__":
    main()
