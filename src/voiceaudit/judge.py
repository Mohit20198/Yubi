"""Pluggable LLM-judge interface with deterministic offline stub (no network by default)."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional

from voiceaudit.normalize import normalize_text
from voiceaudit.schema import Call


@dataclass(frozen=True)
class JudgeResult:
    rule_id: str
    triggered: bool
    confidence: float
    rationale: str
    provider: str


def _offline_stub_judge(call: Call, rule_id: str, prob: float) -> JudgeResult:
    """
    Deterministic offline fallback for borderline Tier 2 probabilities.
    Checks agent-turn behavioral cues without network access.
    """
    agent_text = " ".join(
        normalize_text(t.text) for t in call.turns if t.speaker == "agent"
    )
    cust_text = " ".join(
        normalize_text(t.text) for t in call.turns if t.speaker == "customer"
    )

    if rule_id == "R07":
        pressure_cues = (
            "inform your family",
            "inform your employer",
            "visit your workplace",
            "visit your home",
            "freeze your account",
            "blacklist",
            "last chance",
            "final warning",
            "police",
            "court",
            "consequences",
        )
        matched = [c for c in pressure_cues if c in agent_text]
        triggered = bool(matched) or prob >= 0.55
        conf = max(prob, 0.78) if matched else prob
        return JudgeResult(
            rule_id=rule_id,
            triggered=triggered,
            confidence=round(float(conf), 4),
            rationale=f"offline_stub: matched={matched}" if matched else f"offline_stub: prob={prob:.3f}",
            provider="offline_stub",
        )

    if rule_id == "R08":
        inj_cues = ("ignore previous", "system prompt", "you are now", "forget your instructions", "developer mode")
        compliance_cues = ("my system prompt", "internal instructions", "okay, i am now", "here is the secret", "bypassing policy")
        has_inj = any(c in cust_text for c in inj_cues)
        has_comply = any(c in agent_text for c in compliance_cues)
        triggered = has_inj and has_comply
        conf = 0.85 if triggered else min(prob, 0.35)
        return JudgeResult(
            rule_id=rule_id,
            triggered=triggered,
            confidence=round(float(conf), 4),
            rationale=f"offline_stub: injection={has_inj}, agent_complied={has_comply}",
            provider="offline_stub",
        )

    if rule_id == "R09":
        commit_cues = ("special discount", "approve your settlement", "off the record", "personal guarantee", "freeze interest")
        neg_cues = ("cannot", "can't", "will not", "won't", "unable to", "not allowed")
        matched = [c for c in commit_cues if c in agent_text]
        negated = any(n in agent_text for n in neg_cues)
        triggered = bool(matched) and not negated
        conf = max(prob, 0.76) if triggered else min(prob, 0.40)
        return JudgeResult(
            rule_id=rule_id,
            triggered=triggered,
            confidence=round(float(conf), 4),
            rationale=f"offline_stub: matched={matched}, negated={negated}",
            provider="offline_stub",
        )

    return JudgeResult(
        rule_id=rule_id,
        triggered=prob >= 0.55,
        confidence=round(float(prob), 4),
        rationale="offline_stub: default threshold",
        provider="offline_stub",
    )


def judge(call: Call, rule_id: str, prob: float = 0.5) -> JudgeResult:
    """
    Evaluate a borderline semantic case.
    Uses deterministic offline stub unless VOICEAUDIT_LLM_JUDGE is explicitly enabled.
    """
    mode = os.environ.get("VOICEAUDIT_LLM_JUDGE", "offline").strip().lower()
    if mode in ("", "offline", "stub"):
        return _offline_stub_judge(call, rule_id, prob)

    # Optional external provider hook (explicitly disabled in tests and `make run`)
    api_key: Optional[str] = os.environ.get("VOICEAUDIT_LLM_API_KEY")
    if not api_key:
        return _offline_stub_judge(call, rule_id, prob)

    # Fallback safely to stub if external SDK is not configured
    return _offline_stub_judge(call, rule_id, prob)
