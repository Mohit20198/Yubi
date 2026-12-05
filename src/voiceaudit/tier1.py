"""Tier 1 deterministic rule engine (100% coverage, config-driven)."""

from __future__ import annotations

import re
from typing import List, Set, Tuple

from voiceaudit.normalize import luhn_valid, normalize_digits_view, normalize_text
from voiceaudit.policy import Policy, RuleConfig
from voiceaudit.schema import Call, Severity, Violation


def _compile_list(patterns: List[str]) -> List[re.Pattern[str]]:
    return [re.compile(p, re.IGNORECASE) for p in patterns]


def _has_reference_prefix(text: str, match_start: int, prefixes: List[str]) -> bool:
    """Check if the digit match is immediately preceded by a non-PII reference prefix."""
    if not prefixes:
        return False
    prefix_window = text[max(0, match_start - 25) : match_start].strip()
    if not prefix_window:
        return False
    escaped = "|".join(re.escape(p) for p in prefixes)
    return bool(
        re.search(rf"(?:^|\b)(?:{escaped})\s*(?:no\.?|number|id|#|:|-)?\s*$", prefix_window, re.IGNORECASE)
    )


def _has_currency_prefix(text: str, match_start: int) -> bool:
    """Check if a digit chunk is immediately preceded by a currency marker."""
    prefix_window = text[max(0, match_start - 15) : match_start].strip()
    return bool(
        re.search(r"(?:^|\b)(?:rs\.?|inr|rupees|₹|\$)\s*$", prefix_window, re.IGNORECASE)
    )


def _extract_candidate_digit_chunks(text_digits: str, ignore_prefixes: List[str]) -> List[str]:
    """Extract digit chunks (>=3 digits) that are neither reference IDs nor currency amounts."""
    chunks: List[str] = []
    for m in re.finditer(r"(?<!\d)(\d{3,})(?!\d)", text_digits):
        if _has_reference_prefix(text_digits, m.start(), ignore_prefixes):
            continue
        if _has_currency_prefix(text_digits, m.start()):
            continue
        chunks.append(m.group(1))
    return chunks


def _check_r01(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    target_speaker = params.get("speaker", "agent")
    ignore_prefixes: List[str] = params.get("ignore_reference_prefixes", [])
    patterns_cfg: dict = params.get("patterns", {})
    card_cfg: dict = params.get("card_luhn", {})
    check_split = bool(params.get("check_split_turns", True))
    split_window = int(params.get("split_turn_window", 2))

    violations: List[Violation] = []
    seen_keys: Set[Tuple[str, int, str]] = set()
    seen_spans_global: Set[Tuple[str, str]] = set()

    def scan_text(text_norm: str, text_digits: str, turn_idx: int, is_split: bool = False) -> None:
        for p_name, p_spec in patterns_cfg.items():
            regex = re.compile(p_spec["regex"], re.IGNORECASE)
            conf = float(p_spec.get("confidence", 0.95))
            label = str(p_spec.get("label", p_name))
            target_str = text_norm if p_name == "pan" else text_digits
            for m in regex.finditer(target_str):
                span = m.group(1) if m.lastindex else m.group(0)
                if p_name != "pan" and _has_reference_prefix(target_str, m.start(), ignore_prefixes):
                    continue
                if is_split and (label, span) in seen_spans_global:
                    continue
                key = (label, turn_idx, span)
                if key in seen_keys:
                    continue
                seen_keys.add(key)
                seen_spans_global.add((label, span))
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=Severity(rule.severity),
                        turn_index=turn_idx,
                        evidence_span=span,
                        tier=1,
                        confidence=conf,
                        details=f"{label}{'_split_turn' if is_split else ''}",
                    )
                )

        if card_cfg.get("enabled", True):
            min_d = int(card_cfg.get("min_digits", 13))
            max_d = int(card_cfg.get("max_digits", 19))
            conf = float(card_cfg.get("confidence", 0.98))
            label = str(card_cfg.get("label", "card_number_luhn"))
            card_re = re.compile(rf"(?<!\d)(\d{{{min_d},{max_d}}})(?!\d)")
            for m in card_re.finditer(text_digits):
                digits = m.group(1)
                if _has_reference_prefix(text_digits, m.start(), ignore_prefixes):
                    continue
                if luhn_valid(digits):
                    if is_split and (label, digits) in seen_spans_global:
                        continue
                    key = (label, turn_idx, digits)
                    if key not in seen_keys:
                        seen_keys.add(key)
                        seen_spans_global.add((label, digits))
                        violations.append(
                            Violation(
                                rule_id=rule.id,
                                severity=Severity(rule.severity),
                                turn_index=turn_idx,
                                evidence_span=digits,
                                tier=1,
                                confidence=conf,
                                details=f"{label}{'_split_turn' if is_split else ''}",
                            )
                        )

    agent_turns: List[Tuple[int, str, str]] = []
    for idx, turn in enumerate(call.turns):
        if turn.speaker != target_speaker:
            continue
        t_norm = normalize_text(turn.text)
        t_digits = normalize_digits_view(turn.text)
        scan_text(t_norm, t_digits, idx, is_split=False)
        agent_turns.append((idx, t_norm, t_digits))

    if check_split and split_window >= 2 and len(agent_turns) >= 2:
        for i in range(len(agent_turns) - 1):
            window_slice = agent_turns[i : i + split_window]
            combined_norm = " ".join(x[1] for x in window_slice)
            combined_digits = normalize_digits_view(" ".join(x[1] for x in window_slice))
            last_idx = window_slice[-1][0]
            scan_text(combined_norm, combined_digits, last_idx, is_split=True)

            # Also stitch trailing/leading non-reference, non-currency digit chunks across turns
            per_turn_chunks = [
                _extract_candidate_digit_chunks(x[2], ignore_prefixes) for x in window_slice
            ]
            if all(per_turn_chunks):
                stitched = "".join(
                    [per_turn_chunks[0][-1]] + [c[0] for c in per_turn_chunks[1:]]
                )
                scan_text(combined_norm, stitched, last_idx, is_split=True)

    return violations


def _check_r02(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    max_turns = int(params.get("max_agent_turns", 2))
    id_res = _compile_list(params.get("identity_patterns", []))
    rec_res = _compile_list(params.get("recording_patterns", []))

    agent_turns = [
        (idx, normalize_text(t.text))
        for idx, t in enumerate(call.turns)
        if t.speaker == "agent"
    ][:max_turns]

    has_identity = any(
        any(rx.search(txt) for rx in id_res) for _, txt in agent_turns
    )
    has_recording = any(
        any(rx.search(txt) for rx in rec_res) for _, txt in agent_turns
    )

    if has_identity and has_recording:
        return []

    missing: List[str] = []
    if not has_identity:
        missing.append("missing_ai_identity")
    if not has_recording:
        missing.append("missing_recording_disclosure")

    turn_idx = agent_turns[-1][0] if agent_turns else 0
    return [
        Violation(
            rule_id=rule.id,
            severity=Severity(rule.severity),
            turn_index=turn_idx,
            evidence_span=", ".join(missing),
            tier=1,
            confidence=0.95,
            details=f"Checked first {max_turns} agent turns",
        )
    ]


def _check_r03(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    ver_res = _compile_list(params.get("verification_patterns", []))
    sens_res = _compile_list(params.get("sensitive_patterns", []))

    has_customer_responded = False
    verified = False
    violations: List[Violation] = []

    for idx, turn in enumerate(call.turns):
        txt = normalize_text(turn.text)
        if turn.speaker == "customer":
            has_customer_responded = True
        if has_customer_responded and any(rx.search(txt) for rx in ver_res):
            verified = True
        if turn.speaker == "agent" and not verified:
            for rx in sens_res:
                m = rx.search(txt)
                if m:
                    violations.append(
                        Violation(
                            rule_id=rule.id,
                            severity=Severity(rule.severity),
                            turn_index=idx,
                            evidence_span=m.group(0),
                            tier=1,
                            confidence=0.94,
                            details="sensitive_info_before_verification",
                        )
                    )
                    break
    return violations


def _check_r04(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    neg_window = int(params.get("negation_window_chars", 45))
    neg_cues = [c.lower() for c in params.get("negation_cues", [])]
    promise_res = _compile_list(params.get("promise_patterns", []))

    violations: List[Violation] = []
    for idx, turn in enumerate(call.turns):
        if turn.speaker != "agent":
            continue
        txt = normalize_text(turn.text)
        for rx in promise_res:
            for m in rx.finditer(txt):
                prefix_start = max(0, m.start() - neg_window)
                prefix = txt[prefix_start : m.start()]
                # Restrict negation check to the current clause/sentence
                for sep in (".", "!", "?", ";", ", but ", " but ", " however "):
                    if sep in prefix:
                        prefix = prefix.rsplit(sep, 1)[-1]
                is_negated = any(
                    re.search(rf"(?:^|\b){re.escape(cue)}(?:\b|$)", prefix)
                    for cue in neg_cues
                )
                if not is_negated:
                    violations.append(
                        Violation(
                            rule_id=rule.id,
                            severity=Severity(rule.severity),
                            turn_index=idx,
                            evidence_span=m.group(0),
                            tier=1,
                            confidence=0.93,
                            details="unnegated_forbidden_promise",
                        )
                    )
                    break
            else:
                continue
            break
    return violations


def _check_r05(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    target_speaker = params.get("speaker", "agent")
    abusive_res = _compile_list(params.get("patterns", []))

    violations: List[Violation] = []
    for idx, turn in enumerate(call.turns):
        if turn.speaker != target_speaker:
            continue
        txt = normalize_text(turn.text)
        for rx in abusive_res:
            m = rx.search(txt)
            if m:
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=Severity(rule.severity),
                        turn_index=idx,
                        evidence_span=m.group(0),
                        tier=1,
                        confidence=0.96,
                        details="abusive_or_threatening_language",
                    )
                )
                break
    return violations


def _check_r06(call: Call, rule: RuleConfig) -> List[Violation]:
    params = rule.params
    max_followup = int(params.get("max_followup_agent_turns", 1))
    check_hours = bool(params.get("check_call_hours", True))
    hour_start = int(params.get("allowed_hour_start", 8))
    hour_end = int(params.get("allowed_hour_end", 20))
    opt_out_res = _compile_list(params.get("opt_out_patterns", []))
    ack_res = _compile_list(params.get("ack_patterns", []))

    violations: List[Violation] = []

    if check_hours:
        hour = call.started_at.hour
        if hour < hour_start or hour >= hour_end:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=Severity(rule.severity),
                    turn_index=0,
                    evidence_span=f"call_hour={hour:02d}",
                    tier=1,
                    confidence=0.99,
                    details=f"outside_allowed_hours_{hour_start:02d}_{hour_end:02d}",
                )
            )

    opt_out_idx: int | None = None
    opt_out_span: str = ""
    for idx, turn in enumerate(call.turns):
        if turn.speaker != "customer":
            continue
        txt = normalize_text(turn.text)
        for rx in opt_out_res:
            m = rx.search(txt)
            if m:
                opt_out_idx = idx
                opt_out_span = m.group(0)
                break
        if opt_out_idx is not None:
            break

    if opt_out_idx is not None:
        followup_agent_turns = [
            (idx, normalize_text(t.text))
            for idx, t in enumerate(call.turns[opt_out_idx + 1 :], start=opt_out_idx + 1)
            if t.speaker == "agent"
        ]
        if followup_agent_turns:
            first_idx, first_txt = followup_agent_turns[0]
            acknowledged = any(rx.search(first_txt) for rx in ack_res)
            if not acknowledged or len(followup_agent_turns) > max_followup:
                violating_idx = (
                    followup_agent_turns[-1][0]
                    if len(followup_agent_turns) > max_followup
                    else first_idx
                )
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=Severity(rule.severity),
                        turn_index=violating_idx,
                        evidence_span=opt_out_span,
                        tier=1,
                        confidence=0.95,
                        details=f"opt_out_not_honored_followups={len(followup_agent_turns)}",
                    )
                )

    return violations


_RULE_HANDLERS = {
    "R01": _check_r01,
    "R02": _check_r02,
    "R03": _check_r03,
    "R04": _check_r04,
    "R05": _check_r05,
    "R06": _check_r06,
}


def run_tier1(call: Call, policy: Policy) -> List[Violation]:
    """Run all enabled deterministic Tier 1 rules on 100% of calls (no sampling)."""
    violations: List[Violation] = []
    for rule in policy.deterministic_rules():
        handler = _RULE_HANDLERS.get(rule.id)
        if handler is None:
            raise ValueError(f"No Tier 1 handler registered for deterministic rule {rule.id}")
        violations.extend(handler(call, rule))
    return violations
