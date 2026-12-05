"""Fault injection tests: worker crashes and per-call timeouts fail closed to NEEDS_REVIEW."""

from __future__ import annotations

import concurrent.futures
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


def test_worker_timeout_fails_closed(tmp_path: Path, monkeypatch):
    policy = load_policy(POLICY_PATH)
    calls, _ = generate_split("timeout", n_calls=4, seed=19)
    target_id = calls[1]["call_id"]

    class _FakeFuture:
        def __init__(self, cid: str, raw_call):
            self.cid = cid
            self.raw_call = raw_call

        def result(self, timeout=None):
            if self.cid == target_id:
                raise concurrent.futures.TimeoutError(f"Exceeded {timeout}s")
            from voiceaudit.pipeline import audit_single_raw
            return audit_single_raw(self.raw_call, policy)

    class _FakePool:
        def __init__(self, *args, **kwargs):
            pass

        def __enter__(self):
            return self

        def __exit__(self, exc_type, exc, tb):
            return False

        def submit(self, fn, arg_tuple):
            raw_call, _pol, _idx = arg_tuple
            return _FakeFuture(raw_call["call_id"], raw_call)

    monkeypatch.setattr(concurrent.futures, "ProcessPoolExecutor", _FakePool)

    verdicts = run_pipeline(
        calls,
        policy=policy,
        db_path=tmp_path / "timeout.db",
        workers=2,
        per_call_timeout_sec=0.05,
    )
    assert len(verdicts) == len(calls)
    by_id = {v.call_id: v for v in verdicts}
    assert by_id[target_id].status == VerdictStatus.NEEDS_REVIEW
    assert "TimeoutError" in (by_id[target_id].review_reason or "")

    store = VerdictStore(tmp_path / "timeout.db")
    assert store.counts() == (len(calls), len(calls))
