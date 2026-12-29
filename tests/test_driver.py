"""The practice driver must reject rule breaks that exactness alone cannot see.

Run:  python -m pytest -q tests/test_driver.py
"""
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import driver  # noqa: E402

CTX = SimpleNamespace(target=None, device="cpu", eos_id=0, max_active=8)


class Fake:
    """Commits `per_step` tokens per call for every request it was given."""

    def __init__(self, per_step, extra_rid=None):
        self.per_step, self.extra_rid, self.reqs = per_step, extra_rid, []

    def step(self, arrivals, emit):
        self.reqs += [dict(a, left=a["output_tokens"]) for a in arrivals]
        if self.extra_rid:
            emit(self.extra_rid, 1)
        for r in self.reqs:
            for _ in range(min(self.per_step, r["left"])):
                emit(r["request_id"], 1)
                r["left"] -= 1


def run(monkeypatch, engine, reqs):
    monkeypatch.setattr(driver, "make_engine", lambda ctx, variant: engine)
    return driver.replay(CTX, "fake", reqs, pressure=False)


REQS = [dict(request_id="a", arrival_ms=0, prompt_ids=[1], output_tokens=9),
        dict(request_id="b", arrival_ms=50, prompt_ids=[2], output_tokens=2)]


def test_eight_commits_per_step_is_allowed(monkeypatch):
    out = run(monkeypatch, Fake(8), REQS)
    assert out["token_ids"] == {"a": [1] * 9, "b": [1] * 2}


def test_nine_commits_in_one_step_raise(monkeypatch):
    with pytest.raises(RuntimeError, match="more than 8"):
        run(monkeypatch, Fake(9), REQS)


def test_commit_before_release_raises(monkeypatch):
    with pytest.raises(RuntimeError, match="before it was released"):
        run(monkeypatch, Fake(1, extra_rid="b"), REQS)


def test_trace_summary_counts_drain_tokens():
    steps = [dict(decoded=["a", "b"], extra="a", decode_ms=30.0, prefill=None, prefill_ms=0.0),
             dict(decoded=["a"], extra=None, decode_ms=10.0, prefill=None, prefill_ms=0.0)]
    s = driver.trace_summary(steps)
    assert s["decode_tokens"] == 4 and s["extra_decode_tokens"] == 1
    assert s["decode_ms_per_request"] == 10.0
