"""canary_check.py: the repository pins what the official oracle used, and the
check itself runs end to end (CPU, tiny random model; the real tokens need a T4)."""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import canary_check  # noqa: E402
from driver import TARGET, TARGET_REVISION, load_tiny  # noqa: E402

ORACLE = json.loads((ROOT / "public-oracle.json").read_text())


def test_oracle_matches_repository_pins():
    assert ORACLE["target"] == TARGET
    assert ORACLE["revision"] == TARGET_REVISION
    assert ORACLE["dtype"] == "float16"
    assert ORACLE["gpu"] == "Tesla T4"
    reqs = (ROOT / "benchmark" / "requirements-t4.txt").read_text() + \
        (ROOT / "benchmark" / "requirements.txt").read_text()
    assert f"torch=={ORACLE['torch']}" in reqs
    assert f"transformers=={ORACLE['transformers']}" in reqs
    setup = (ROOT / "benchmark" / "setup_t4.py").read_text()
    assert f"'{ORACLE['torch']}'" in setup and f"'{ORACLE['transformers']}'" in setup
    req = ORACLE["request"]
    assert len(req["prompt_ids"]) == 16 and req["output_tokens"] == len(ORACLE["expected_token_ids"]) == 4


def test_environment_check_flags_a_changed_pin():
    ctx = load_tiny()
    _, mismatches = canary_check.environment_check(ORACLE, ctx, tiny=True)
    assert mismatches == []
    _, mismatches = canary_check.environment_check(dict(ORACLE, transformers="5.16.0"), ctx, tiny=True)
    assert any(m.startswith("transformers") for m in mismatches)


def test_canary_check_runs_on_tiny_model():
    report = canary_check.check(load_tiny(), ORACLE, tiny=True, download_s=0.0, load_s=0.0)
    assert report["passed"], report["failures"]
    assert report["runs"]["optimized, released mid-decode"]["exact"]
