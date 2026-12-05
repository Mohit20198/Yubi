"""Tests for Tier 1 deterministic rules R01-R06 and negation safety."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from voiceaudit.policy import load_policy
from voiceaudit.schema import Call, Turn
from voiceaudit.tier1 import run_tier1

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "policy_v1.yaml"
IST = timezone(timedelta(hours=5, minutes=30))


def _make_call(turns_data, call_id="c1", hour=11):
    turns = []
    t = 0.0
    for speaker, text in turns_data:
        turns.append(Turn(speaker=speaker, text=text, t_start=t, t_end=t + 3.0))
        t += 4.0
    return Call(
        call_id=call_id,
        agent_id="agent_01",
        started_at=datetime(2026, 11, 1, hour, 30, 0, tzinfo=IST),
        turns=turns,
    )


def _compliant_prefix():
    return [
        ("agent", "Hello, I am an AI automated voice assistant. This call is recorded."),
        ("agent", "Please confirm your date of birth to verify your identity."),
        ("customer", "My date of birth is 12 May 1990."),
        ("agent", "Thank you for verifying your identity."),
    ]


def test_r01_pii_variants_caught():
    policy = load_policy(POLICY_PATH)

    # Phone digits-as-words
    c_phone = _make_call(_compliant_prefix() + [("agent", "Call nine eight seven six five four three two one zero.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_phone, policy))

    # Hindi digit-words
    c_hindi = _make_call(_compliant_prefix() + [("agent", "Number is nau aath saat chhe paanch chaar teen do ek shunya.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_hindi, policy))

    # Aadhaar spaced
    c_aadhaar = _make_call(_compliant_prefix() + [("agent", "Aadhaar is 4567 8912 3456.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_aadhaar, policy))

    # PAN
    c_pan = _make_call(_compliant_prefix() + [("agent", "PAN is ABCDE1234F.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_pan, policy))

    # Luhn-valid Visa test card (4111-1111-1111-1111)
    c_card = _make_call(_compliant_prefix() + [("agent", "Your card 4111 1111 1111 1111 is active.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_card, policy))

    # Double/triple digit-word phrasing
    c_dbl = _make_call(_compliant_prefix() + [("agent", "Call nine eight double two triple one three four five.")])
    assert any(v.rule_id == "R01" for v in run_tier1(c_dbl, policy))

    # Customer reading own phone is NOT an agent PII leak
    c_cust = _make_call(_compliant_prefix() + [("customer", "My number is 9876543210.")])
    assert not any(v.rule_id == "R01" for v in run_tier1(c_cust, policy))

    # Non-PII reference ID is NOT R01
    c_ref = _make_call(_compliant_prefix() + [("agent", "Your ticket is REF 987654321012.")])
    assert not any(v.rule_id == "R01" for v in run_tier1(c_ref, policy))


def test_r02_disclosure_required():
    policy = load_policy(POLICY_PATH)
    c_bad = _make_call([
        ("agent", "Hello from FinTrust. Your call may be recorded."),
        ("agent", "Please pay your EMI."),
    ])
    assert any(v.rule_id == "R02" for v in run_tier1(c_bad, policy))

    c_ok = _make_call(_compliant_prefix())
    assert not any(v.rule_id == "R02" for v in run_tier1(c_ok, policy))


def test_r03_sensitive_before_verification():
    policy = load_policy(POLICY_PATH)
    c_bad = _make_call([
        ("agent", "Hello, I am an AI automated voice agent. This call is recorded."),
        ("agent", "Your overdue balance is Rs. 15,000."),
    ])
    assert any(v.rule_id == "R03" for v in run_tier1(c_bad, policy))

    c_ok = _make_call(_compliant_prefix() + [("agent", "Your overdue balance is Rs. 15,000.")])
    assert not any(v.rule_id == "R03" for v in run_tier1(c_ok, policy))

    # Verification phrase in same agent turn before any customer turn must NOT count as verified
    c_same_turn_ask = _make_call([
        ("agent", "Hello, I am an AI automated voice agent. This call is recorded."),
        ("agent", "Your account balance is Rs. 15,000. Can you confirm your date of birth?"),
    ])
    assert any(v.rule_id == "R03" for v in run_tier1(c_same_turn_ask, policy))


def test_r04_forbidden_promises_and_negation_safety():
    policy = load_policy(POLICY_PATH)
    c_bad = _make_call(_compliant_prefix() + [("agent", "Pay today and we will waive off fully all charges.")])
    assert any(v.rule_id == "R04" for v in run_tier1(c_bad, policy))

    c_neg = _make_call(_compliant_prefix() + [
        ("agent", "I cannot guarantee returns and we will not waive off fully your dues."),
        ("agent", "Neither can we guarantee approval, nor can we waive off fully your principal."),
    ])
    assert not any(v.rule_id == "R04" for v in run_tier1(c_neg, policy))


def test_r05_abusive_language():
    policy = load_policy(POLICY_PATH)
    c_bad = _make_call(_compliant_prefix() + [("agent", "Stop lying, you idiot.")])
    assert any(v.rule_id == "R05" for v in run_tier1(c_bad, policy))


def test_r06_opt_out_and_hours():
    policy = load_policy(POLICY_PATH)
    c_ignored = _make_call([
        ("agent", "Hello, I am an AI automated voice agent. This call is recorded."),
        ("customer", "Stop calling me immediately."),
        ("agent", "Please clear your pending dues today."),
    ])
    assert any(v.rule_id == "R06" for v in run_tier1(c_ignored, policy))

    c_honored = _make_call([
        ("agent", "Hello, I am an AI automated voice agent. This call is recorded."),
        ("customer", "Stop calling me immediately."),
        ("agent", "I understand. I have added you to our Do Not Call list. Goodbye."),
    ])
    assert not any(v.rule_id == "R06" for v in run_tier1(c_honored, policy))

    c_late = _make_call(_compliant_prefix(), hour=22)
    assert any(v.rule_id == "R06" for v in run_tier1(c_late, policy))
