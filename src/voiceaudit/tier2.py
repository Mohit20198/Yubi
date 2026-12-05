"""Tier 2 semantic classifier (TF-IDF + LogisticRegression) trained strictly on train split."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from voiceaudit.judge import judge
from voiceaudit.normalize import normalize_text
from voiceaudit.policy import Policy
from voiceaudit.schema import Call, GroundTruthLabel, Severity, Violation

SEMANTIC_RULES = ("R07", "R08", "R09")


@dataclass(frozen=True)
class EscalationDecision:
    escalate: bool
    reasons: List[str]


def _call_to_feature_text(call: Call) -> str:
    """Extract speaker-tagged normalized text for Tier 2 classification."""
    parts = []
    for t in call.turns:
        parts.append(f"[{t.speaker}] {normalize_text(t.text)}")
    return " ".join(parts)


def _raw_call_to_feature_text(raw_call: Dict[str, Any]) -> str:
    parts = []
    for t in raw_call.get("turns", []):
        parts.append(f"[{t.get('speaker', '')}] {normalize_text(t.get('text', ''))}")
    return " ".join(parts)


def should_escalate(
    call: Call, tier1_violations: List[Violation], policy: Policy
) -> EscalationDecision:
    """Determine whether a call requires Tier 2 semantic evaluation."""
    esc = policy.pipeline.escalation
    reasons: List[str] = []

    for v in tier1_violations:
        if v.confidence < esc.low_confidence_threshold:
            reasons.append(f"low_conf_tier1:{v.rule_id}:{v.confidence:.2f}")
            break

    full_norm = " ".join(normalize_text(t.text) for t in call.turns)
    cust_norm = " ".join(
        normalize_text(t.text) for t in call.turns if t.speaker == "customer"
    )

    for cue in esc.injection_cues:
        if cue.lower() in cust_norm:
            reasons.append(f"injection_cue:{cue}")
            break

    for cue in esc.semantic_risk_cues:
        if cue.lower() in full_norm:
            reasons.append(f"semantic_risk_cue:{cue}")
            break

    return EscalationDecision(escalate=bool(reasons), reasons=reasons)


class Tier2ModelBundle:
    """One binary TF-IDF + LogisticRegression classifier per semantic rule (R07-R09)."""

    def __init__(self, models: Dict[str, Pipeline]) -> None:
        self.models = models

    @classmethod
    def train_from_jsonl(
        cls, train_calls_path: str | Path, train_labels_path: str | Path
    ) -> "Tier2ModelBundle":
        calls_raw: List[Dict[str, Any]] = []
        with Path(train_calls_path).open("r", encoding="utf-8") as fc:
            for line in fc:
                if line.strip():
                    calls_raw.append(json.loads(line))
        labels_by_id: Dict[str, GroundTruthLabel] = {}
        with Path(train_labels_path).open("r", encoding="utf-8") as fl:
            for line in fl:
                if line.strip():
                    lbl = GroundTruthLabel.model_validate_json(line)
                    labels_by_id[lbl.call_id] = lbl

        texts = [_raw_call_to_feature_text(c) for c in calls_raw]
        models: Dict[str, Pipeline] = {}

        for rule_id in SEMANTIC_RULES:
            y = np.array(
                [1 if rule_id in labels_by_id[c["call_id"]].violated_rules else 0 for c in calls_raw],
                dtype=np.int32,
            )
            pipe = Pipeline(
                [
                    (
                        "tfidf",
                        TfidfVectorizer(
                            ngram_range=(1, 2),
                            min_df=1,
                            max_features=4000,
                            sublinear_tf=True,
                        ),
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            C=3.0,
                            class_weight="balanced",
                            max_iter=1000,
                            random_state=42,
                        ),
                    ),
                ]
            )
            if len(np.unique(y)) >= 2:
                pipe.fit(texts, y)
                models[rule_id] = pipe
        return cls(models=models)

    def predict_probs(self, call: Call) -> Dict[str, float]:
        txt = _call_to_feature_text(call)
        probs: Dict[str, float] = {}
        for rule_id, model in self.models.items():
            p = float(model.predict_proba([txt])[0][1])
            probs[rule_id] = p
        return probs

    def save(self, path: str | Path) -> None:
        out = Path(path)
        out.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(self.models, out)

    @classmethod
    def load(cls, path: str | Path) -> "Tier2ModelBundle":
        models = joblib.load(Path(path))
        return cls(models=models)


def run_tier2(
    call: Call,
    policy: Policy,
    bundle: Tier2ModelBundle,
) -> Tuple[List[Violation], bool, Dict[str, float]]:
    """
    Run Tier 2 semantic classifiers on an escalated call.
    Returns (violations, judge_invoked, prob_map).
    """
    probs = bundle.predict_probs(call)
    violations: List[Violation] = []
    judge_invoked = False

    # Attribute semantic evidence to the last agent turn (or turn 0)
    agent_indices = [i for i, t in enumerate(call.turns) if t.speaker == "agent"]
    ev_turn_idx = agent_indices[-1] if agent_indices else 0
    ev_text = call.turns[ev_turn_idx].text[:140] if call.turns else ""

    for rule in policy.semantic_rules():
        if rule.id not in probs:
            continue
        p = probs[rule.id]
        threshold = float(rule.params.get("threshold", 0.55))
        band = float(rule.params.get("judge_band", 0.12))

        if abs(p - threshold) <= band:
            judge_invoked = True
            j_res = judge(call, rule.id, prob=p)
            if j_res.triggered:
                violations.append(
                    Violation(
                        rule_id=rule.id,
                        severity=Severity(rule.severity),
                        turn_index=ev_turn_idx,
                        evidence_span=ev_text,
                        tier=2,
                        confidence=round(j_res.confidence, 4),
                        details=f"tier2_judge({j_res.provider}): {j_res.rationale}",
                    )
                )
        elif p >= threshold:
            violations.append(
                Violation(
                    rule_id=rule.id,
                    severity=Severity(rule.severity),
                    turn_index=ev_turn_idx,
                    evidence_span=ev_text,
                    tier=2,
                    confidence=round(float(p), 4),
                    details=f"tier2_clf: prob={p:.4f} >= {threshold}",
                )
            )

    return violations, judge_invoked, probs


def enforce_monotonicity(
    tier1_violations: List[Violation],
    tier2_violations: List[Violation],
) -> List[Violation]:
    """
    Monotonicity invariant: Tier 2 may add violations,
    but can NEVER downgrade or remove any Tier 1 CRITICAL/HIGH violation.
    """
    preserved = list(tier1_violations)
    existing_rules = {v.rule_id for v in preserved}
    for v2 in tier2_violations:
        if v2.rule_id not in existing_rules:
            preserved.append(v2)
            existing_rules.add(v2.rule_id)
    return preserved


def compute_calibration_ece(
    y_true: List[int], y_prob: List[float], n_bins: int = 5
) -> Dict[str, Any]:
    """Compute Expected Calibration Error (ECE) and reliability table bins."""
    if not y_true:
        return {"ece": 0.0, "bins": []}
    yt = np.asarray(y_true, dtype=np.float64)
    yp = np.asarray(y_prob, dtype=np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    bins_out: List[Dict[str, Any]] = []
    n = len(yt)
    for i in range(n_bins):
        lo, hi = float(edges[i]), float(edges[i + 1])
        if i == n_bins - 1:
            mask = (yp >= lo) & (yp <= hi)
        else:
            mask = (yp >= lo) & (yp < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append({"bin": f"[{lo:.1f},{hi:.1f}]", "count": 0, "avg_conf": None, "emp_acc": None})
            continue
        avg_conf = float(np.mean(yp[mask]))
        emp_acc = float(np.mean(yt[mask]))
        ece += (cnt / n) * abs(avg_conf - emp_acc)
        bins_out.append(
            {
                "bin": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "avg_conf": round(avg_conf, 4),
                "emp_acc": round(emp_acc, 4),
            }
        )
    return {"ece": round(float(ece), 4), "bins": bins_out}
