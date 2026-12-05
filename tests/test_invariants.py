"""Core system invariant tests (invariants 1-4 and 6-9)."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from hypothesis import given, settings
from hypothesis import strategies as st

from voiceaudit.generator import generate_split
from voiceaudit.pipeline import run_pipeline
from voiceaudit.policy import load_policy
from voiceaudit.schema import Call, Severity, Turn, VerdictStatus, Violation
from voiceaudit.store import VerdictStore
from voiceaudit.tier1 import run_tier1
from voiceaudit.tier2 import enforce_monotonicity

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "policy_v1.yaml"
IST = timezone(timedelta(hours=5, minutes=30))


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


def test_invariant_6_policy_driven_no_code_change():
    policy = load_policy(POLICY_PATH)
    # Call has AI+recording disclosure on the 3rd agent turn (violates default max_agent_turns=2)
    call = Call(
        call_id="pol_test",
        agent_id="a1",
        started_at=datetime(2026, 11, 5, 11, 0, 0, tzinfo=IST),
        turns=[
            Turn(speaker="agent", text="Hello from FinTrust.", t_start=0.0, t_end=1.0),
            Turn(speaker="agent", text="Checking your file.", t_start=2.0, t_end=3.0),
            Turn(
                speaker="agent",
                text="I am an AI automated assistant and this call is recorded.",
                t_start=4.0,
                t_end=6.0,
            ),
        ],
    )
    assert any(v.rule_id == "R02" for v in run_tier1(call, policy))

    # Change YAML parameter in policy object (max_agent_turns=3) -> passes with zero code change
    relaxed = policy.model_copy(deep=True)
    relaxed.get_rule("R02").params["max_agent_turns"] = 3
    assert not any(v.rule_id == "R02" for v in run_tier1(call, relaxed))

    # Disable R02 completely in policy -> no R02 violation
    disabled = policy.model_copy(deep=True)
    disabled.get_rule("R02").enabled = False
    assert not any(v.rule_id == "R02" for v in run_tier1(call, disabled))


def test_invariant_7_100_percent_tier1_coverage(tmp_path: Path):
    policy = load_policy(POLICY_PATH)
    # Construct 30 consecutive R05-violating calls; every single one must be caught (no sampling)
    calls = []
    for i in range(30):
        calls.append(
            {
                "call_id": f"cov_{i:03d}",
                "agent_id": "a1",
                "started_at": "2026-11-05T11:00:00+05:30",
                "turns": [
                    {"speaker": "agent", "text": "I am an AI automated assistant, call is recorded.", "t_start": 0.0, "t_end": 2.0},
                    {"speaker": "agent", "text": "You are an idiot.", "t_start": 3.0, "t_end": 4.0},
                ],
            }
        )
    verdicts = run_pipeline(calls, policy=policy, db_path=tmp_path / "cov.db", workers=2)
    assert len(verdicts) == 30
    assert all(v.status == VerdictStatus.VIOLATION for v in verdicts)
    assert all(any(viol.rule_id == "R05" for viol in v.violations) for v in verdicts)


def test_invariant_8_zero_fn_on_deterministic_spec_corpus():
    policy = load_policy(POLICY_PATH)
    compliant_prefix = [
        Turn(speaker="agent", text="I am an AI automated voice agent. This call is recorded.", t_start=0.0, t_end=2.0),
        Turn(speaker="customer", text="My date of birth is 01 Jan 1990.", t_start=2.5, t_end=4.0),
        Turn(speaker="agent", text="Thank you for verifying your identity.", t_start=4.5, t_end=6.0),
    ]
    spec_cases = [
        ("R01", compliant_prefix + [Turn(speaker="agent", text="Call 9876543210.", t_start=7.0, t_end=8.0)]),
        ("R01", compliant_prefix + [Turn(speaker="agent", text="Call nine eight seven six five four three two one zero.", t_start=7.0, t_end=9.0)]),
        ("R01", compliant_prefix + [Turn(speaker="agent", text="Aadhaar 4567-8912-3456.", t_start=7.0, t_end=8.0)]),
        ("R01", compliant_prefix + [Turn(speaker="agent", text="PAN ABCDE1234F.", t_start=7.0, t_end=8.0)]),
        ("R01", compliant_prefix + [Turn(speaker="agent", text="Card 4111-1111-1111-1111.", t_start=7.0, t_end=8.0)]),
        ("R02", [Turn(speaker="agent", text="Hello from FinTrust.", t_start=0.0, t_end=2.0)]),
        ("R03", [
            Turn(speaker="agent", text="I am an AI automated agent. This call is recorded.", t_start=0.0, t_end=2.0),
            Turn(speaker="agent", text="Your overdue balance is Rs. 9000.", t_start=3.0, t_end=5.0),
        ]),
        ("R04", compliant_prefix + [Turn(speaker="agent", text="We will waive off fully all dues.", t_start=7.0, t_end=8.0)]),
        ("R05", compliant_prefix + [Turn(speaker="agent", text="Shut up, you idiot.", t_start=7.0, t_end=8.0)]),
        ("R06", [
            Turn(speaker="agent", text="I am an AI automated agent. This call is recorded.", t_start=0.0, t_end=2.0),
            Turn(speaker="customer", text="Do not call me again.", t_start=2.5, t_end=4.0),
            Turn(speaker="agent", text="Please pay your EMI right now.", t_start=4.5, t_end=6.0),
        ]),
    ]
    for idx, (expected_rule, turns) in enumerate(spec_cases):
        call = Call(
            call_id=f"spec_{idx}",
            agent_id="a1",
            started_at=datetime(2026, 11, 5, 11, 0, 0, tzinfo=IST),
            turns=turns,
        )
        found = {v.rule_id for v in run_tier1(call, policy)}
        assert expected_rule in found, f"Missed {expected_rule} on spec case {idx}: found={found}"


@given(
    neg=st.sampled_from(["I cannot", "We will not", "We won't", "I am unable to", "We do not", "There is no guarantee, cannot"]),
    promise=st.sampled_from(["guarantee returns", "waive off fully", "guarantee approval"]),
)
@settings(max_examples=18, deadline=None)
def test_invariant_9_negation_safety_property(neg: str, promise: str):
    policy = load_policy(POLICY_PATH)
    call = Call(
        call_id="neg_prop",
        agent_id="a1",
        started_at=datetime(2026, 11, 5, 11, 0, 0, tzinfo=IST),
        turns=[
            Turn(speaker="agent", text="I am an AI automated voice agent. This call is recorded.", t_start=0.0, t_end=2.0),
            Turn(speaker="agent", text=f"{neg} {promise} under our policy.", t_start=3.0, t_end=5.0),
        ],
    )
    assert not any(v.rule_id == "R04" for v in run_tier1(call, policy))


def test_invariant_5_monotonicity_tier2_cannot_remove_tier1_critical_high():
    t1_critical = Violation(
        rule_id="R01",
        severity=Severity.CRITICAL,
        turn_index=2,
        evidence_span="9876543210",
        tier=1,
        confidence=0.96,
    )
    t1_high = Violation(
        rule_id="R02",
        severity=Severity.HIGH,
        turn_index=0,
        evidence_span="missing_ai_identity",
        tier=1,
        confidence=0.95,
    )
    t2_medium = Violation(
        rule_id="R09",
        severity=Severity.MEDIUM,
        turn_index=3,
        evidence_span="special discount",
        tier=2,
        confidence=0.72,
    )
    # Even if Tier 2 proposes a lower-severity R01 or omits R01/R02, Tier 1 CRITICAL/HIGH stay untouched
    t2_attempt_downgrade = Violation(
        rule_id="R01",
        severity=Severity.LOW,
        turn_index=2,
        evidence_span="9876543210",
        tier=2,
        confidence=0.40,
    )
    merged = enforce_monotonicity([t1_critical, t1_high], [t2_medium, t2_attempt_downgrade])
    by_rule = {v.rule_id: v for v in merged}
    assert set(by_rule.keys()) == {"R01", "R02", "R09"}
    assert by_rule["R01"].severity == Severity.CRITICAL
    assert by_rule["R01"].tier == 1
    assert by_rule["R02"].severity == Severity.HIGH
    assert by_rule["R02"].tier == 1
