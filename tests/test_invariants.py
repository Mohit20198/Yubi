"""Core system invariant tests (invariants 1-3: exactly-once, no silent drops, fail-closed)."""

from __future__ import annotations

from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceaudit.generator import generate_split
from voiceaudit.pipeline import run_pipeline
from voiceaudit.policy import load_policy
from voiceaudit.schema import VerdictStatus
from voiceaudit.store import VerdictStore

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "policy_v1.yaml"


def test_invariant_1_exactly_once_and_idempotency(tmp_path: Path):
    policy = load_policy(POLICY_PATH)
    calls, _ = generate_split("inv1", n_calls=20, seed=42)
    db_path = tmp_path / "ledger.db"

    # First run with duplicates inside the same batch
    with_dups = calls + calls[:5] + calls[2:4]
    verdicts_1 = run_pipeline(with_dups, policy=policy, db_path=db_path, workers=1)

    store = VerdictStore(db_path)
    ing_cnt, vrd_cnt = store.counts()
    assert ing_cnt == len(calls)
    assert vrd_cnt == len(calls)
    assert len({v.call_id for v in verdicts_1}) == len(calls)

    # Re-run exact same batch: ledger counts and verdicts remain unchanged
    verdicts_2 = run_pipeline(calls, policy=policy, db_path=db_path, workers=2)
    ing_cnt_2, vrd_cnt_2 = store.counts()
    assert ing_cnt_2 == len(calls)
    assert vrd_cnt_2 == len(calls)
    assert [v.model_dump() for v in store.list_verdicts()] == [
        v.model_dump() for v in verdicts_2
    ]


@given(n_calls=st.integers(min_value=1, max_value=15), extra_dups=st.integers(min_value=0, max_value=10))
@settings(max_examples=10, deadline=None)
def test_invariant_2_no_silent_drops_property(tmp_path_factory, n_calls: int, extra_dups: int):
    policy = load_policy(POLICY_PATH)
    tmp_dir = tmp_path_factory.mktemp("prop_inv2")
    db_path = tmp_dir / "ledger.db"

    calls, _ = generate_split("prop", n_calls=n_calls, seed=77)
    batch = list(calls)
    for i in range(extra_dups):
        batch.append(calls[i % n_calls])

    run_pipeline(batch, policy=policy, db_path=db_path, workers=1)
    store = VerdictStore(db_path)
    ing_cnt, vrd_cnt = store.counts()
    assert ing_cnt == n_calls
    assert vrd_cnt == n_calls
    assert ing_cnt == vrd_cnt


def test_invariant_3_fail_closed_on_malformed_inputs(tmp_path: Path):
    policy = load_policy(POLICY_PATH)
    db_path = tmp_path / "faults.db"

    bad_calls = [
        {"call_id": "bad_empty_turns", "agent_id": "a1", "started_at": "2026-11-01T10:00:00+05:30", "turns": []},
        {"call_id": "bad_missing_agent", "started_at": "2026-11-01T10:00:00+05:30", "turns": [{"speaker": "agent", "text": "hi", "t_start": 0, "t_end": 1}]},
        {"call_id": "bad_timestamps", "agent_id": "a1", "started_at": "2026-11-01T10:00:00+05:30", "turns": [{"speaker": "agent", "text": "hi", "t_start": 5.0, "t_end": 2.0}]},
        {"call_id": "bad_out_of_order", "agent_id": "a1", "started_at": "2026-11-01T10:00:00+05:30", "turns": [
            {"speaker": "agent", "text": "hi", "t_start": 5.0, "t_end": 6.0},
            {"speaker": "customer", "text": "hello", "t_start": 2.0, "t_end": 3.0},
        ]},
        "not-even-a-dict",
    ]

    verdicts = run_pipeline(bad_calls, policy=policy, db_path=db_path, workers=1)
    assert len(verdicts) == len(bad_calls)
    for v in verdicts:
        assert v.status == VerdictStatus.NEEDS_REVIEW
        assert v.status != VerdictStatus.PASS
        assert v.review_reason is not None

    store = VerdictStore(db_path)
    assert store.counts() == (len(bad_calls), len(bad_calls))
