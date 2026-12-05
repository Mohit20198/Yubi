"""Fault injection tests: worker crashes and per-call timeouts fail closed to NEEDS_REVIEW."""

from __future__ import annotations

from pathlib import Path

from voiceaudit.generator import generate_split
from voiceaudit.pipeline import run_pipeline
from voiceaudit.policy import load_policy
from voiceaudit.schema import Call, VerdictStatus
from voiceaudit.store import VerdictStore
from voiceaudit.tier1 import run_tier1

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "policy_v1.yaml"


def test_injected_exception_fails_closed(tmp_path: Path):
    policy = load_policy(POLICY_PATH)
    calls, _ = generate_split("fault", n_calls=6, seed=11)
    target_id = calls[2]["call_id"]

    def flaky_tier1(call: Call, pol):
        if call.call_id == target_id:
            raise RuntimeError("Simulated parser crash")
        return run_tier1(call, pol)

    verdicts = run_pipeline(
        calls, policy=policy, db_path=tmp_path / "flaky.db", workers=1, tier1_fn=flaky_tier1
    )
    assert len(verdicts) == len(calls)
    by_id = {v.call_id: v for v in verdicts}
    assert by_id[target_id].status == VerdictStatus.NEEDS_REVIEW
    assert "Simulated parser crash" in (by_id[target_id].review_reason or "")

    store = VerdictStore(tmp_path / "flaky.db")
    assert store.counts() == (len(calls), len(calls))
