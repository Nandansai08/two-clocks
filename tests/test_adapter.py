"""The kit's adapter canary on every judged variant, with stand-in models.

adapter-canary.json gives the next-token logits after the prompt and after each
committed token. A stand-in model that returns those rows must get the expected
tokens from "baseline", "optimized" and "ablation" alike, including the tie
(4 == 4 -> lowest id) and EOS treated as an ordinary token. The graph paths copy
Qwen2ForCausalLM.forward's code, so for any other model the engine must fall
back to that model's own forward instead of crashing or bypassing it.

Run:  python -m pytest -q tests/test_adapter.py
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen2Config, Qwen2ForCausalLM

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import submission  # noqa: E402
from driver import load_tiny, oracle, strip  # noqa: E402
from submission import make_engine  # noqa: E402

FIXTURE = json.loads((ROOT / "adapter-canary.json").read_text())
ROWS = FIXTURE["next_token_logits"]
PROMPT_LEN = len(FIXTURE["request"]["prompt_ids"])
VARIANTS = ("baseline", "optimized", "ablation", "no-prefix-cache", "no-drain")


def canned_logits(position_ids) -> SimpleNamespace:
    # Row i is the distribution after the prompt plus i committed tokens.
    i = int(position_ids[0, -1]) - (PROMPT_LEN - 1)
    return SimpleNamespace(logits=torch.tensor([[ROWS[i]]], dtype=torch.float32))


class DuckModel:
    """Only forward(); no Qwen2 modules at all."""

    def __init__(self, with_config: bool):
        if with_config:
            self.config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=2, hidden_size=8)

    def forward(self, input_ids=None, position_ids=None, **kw):
        return canned_logits(position_ids)

    __call__ = forward


class OverridingQwen2(Qwen2ForCausalLM):
    """A real Qwen2ForCausalLM whose forward() is replaced by the canary rows."""

    def forward(self, input_ids=None, position_ids=None, **kw):
        return canned_logits(position_ids)


def tiny_overriding_model():
    cfg = Qwen2Config(vocab_size=8, hidden_size=16, intermediate_size=32, num_hidden_layers=1,
                      num_attention_heads=2, num_key_value_heads=1, max_position_embeddings=64)
    return OverridingQwen2(cfg).eval()


def run_canary(model, variant):
    ctx = SimpleNamespace(target=model, device="cpu", eos_id=FIXTURE["eos_id"], max_active=8)
    eng = make_engine(ctx, variant)
    got = []
    emit = lambda rid, tok: got.append(tok)  # noqa: E731
    eng.step([dict(FIXTURE["request"])], emit)
    steps = 0
    while len(got) < FIXTURE["request"]["output_tokens"]:
        eng.step([], emit)
        steps += 1
        assert steps < 100
    return eng, got


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("make_model", [lambda: DuckModel(True), lambda: DuckModel(False),
                                        tiny_overriding_model],
                         ids=["duck-with-config", "duck-no-config", "qwen2-subclass-forward"])
def test_adapter_canary(variant, make_model):
    eng, got = run_canary(make_model(), variant)
    assert got == FIXTURE["expected_token_ids"], (variant, got)
    assert eng.decode_mode != "graph" and eng.prefill_mode != "graph"


def test_real_qwen2_keeps_graph_paths():
    eng = make_engine(load_tiny(), "optimized")
    assert (eng.decode_mode, eng.prefill_mode) == ("graph", "graph")


def test_slot_build_failure_falls_back_exactly(monkeypatch):
    ctx = load_tiny(seed=3)            # a new model object, so no slots are cached for it

    def broken(*a, **kw):
        raise RuntimeError("simulated slot failure")
    monkeypatch.setattr(submission, "_Slot", broken)
    eng = make_engine(ctx, "optimized")
    assert (eng.decode_mode, eng.prefill_mode) == ("single", "model")
    reqs = [dict(request_id=f"r{i}", arrival_ms=0, prompt_ids=list(range(1, 3 + 70 * i)), output_tokens=5)
            for i in range(3)]
    got = {r["request_id"]: [] for r in reqs}
    eng.step([strip(r) for r in reqs], lambda rid, tok: got[rid].append(tok))
    while any(len(got[r["request_id"]]) < 5 for r in reqs):
        eng.step([], lambda rid, tok: got[rid].append(tok))
    assert got == oracle(ctx, reqs)


@pytest.mark.parametrize("value,on", [("0", False), ("", False), ("false", False), ("1", True), ("true", True)])
def test_trace_env_parsing(monkeypatch, value, on):
    monkeypatch.setenv("TWO_CLOCKS_TRACE", value)
    eng = make_engine(load_tiny(), "baseline")
    assert (eng.trace is not None) == on


@pytest.mark.parametrize("variant", ("baseline", "optimized"))
def test_zero_token_budget_emits_nothing(variant):
    ctx = load_tiny()
    p = list(range(1, 140))
    reqs = [dict(request_id="a", arrival_ms=0, prompt_ids=p, output_tokens=3),
            dict(request_id="b", arrival_ms=0, prompt_ids=p, output_tokens=0),      # would follow "a"
            dict(request_id="c", arrival_ms=0, prompt_ids=[5, 6], output_tokens=0)]
    eng = make_engine(ctx, variant)
    got = {r["request_id"]: [] for r in reqs}
    eng.step([strip(r) for r in reqs], lambda rid, tok: got[rid].append(tok))
    for _ in range(20):
        eng.step([], lambda rid, tok: got[rid].append(tok))
    assert got["b"] == [] and got["c"] == []
    assert got["a"] == oracle(ctx, reqs[:1])["a"]
    assert not eng.active and not eng.queue
