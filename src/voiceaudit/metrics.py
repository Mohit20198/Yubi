"""Per-rule precision/recall/F1 evaluation, Tier 2 calibration (ECE), and error listing."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from voiceaudit.pipeline import ensure_tier2_model, load_jsonl, run_pipeline
from voiceaudit.policy import load_policy
from voiceaudit.schema import GroundTruthLabel, Verdict
from voiceaudit.tier2 import SEMANTIC_RULES, Tier2ModelBundle, compute_calibration_ece


def compute_rule_metrics(
    verdicts: List[Verdict],
    labels: List[GroundTruthLabel],
    rules: Optional[List[str]] = None,
) -> Dict[str, Any]:
    """Compute TP, FP, FN, precision, recall, F1 per rule and overall summary."""
    label_by_id = {lbl.call_id: lbl for lbl in labels}
    verdict_by_id = {v.call_id: v for v in verdicts}

    if rules is None:
        all_rules: Set[str] = set()
        for lbl in labels:
            all_rules.update(lbl.violated_rules)
        for v in verdicts:
            for viol in v.violations:
                if viol.rule_id.startswith("R"):
                    all_rules.add(viol.rule_id)
        rules = sorted(all_rules)

    counts: Dict[str, Dict[str, int]] = {
        r: {"tp": 0, "fp": 0, "fn": 0, "support": 0} for r in rules
    }
    false_negatives: List[Dict[str, Any]] = []
    false_positives: List[Dict[str, Any]] = []

    hard_neg_total = 0
    hard_neg_fp = 0

    for call_id, lbl in sorted(label_by_id.items()):
        verdict = verdict_by_id.get(call_id)
        pred_rules: Set[str] = (
            {viol.rule_id for viol in verdict.violations if viol.rule_id in counts}
            if verdict is not None
            else set()
        )
        true_rules: Set[str] = {r for r in lbl.violated_rules if r in counts}

        if lbl.is_hard_negative:
            hard_neg_total += 1
            if pred_rules:
                hard_neg_fp += 1

        for r in rules:
            in_true = r in true_rules
            in_pred = r in pred_rules
            if in_true:
                counts[r]["support"] += 1
            if in_true and in_pred:
                counts[r]["tp"] += 1
            elif not in_true and in_pred:
                counts[r]["fp"] += 1
                evidences = [
                    viol.evidence_span
                    for viol in (verdict.violations if verdict else [])
                    if viol.rule_id == r
                ]
                false_positives.append(
                    {
                        "call_id": call_id,
                        "rule_id": r,
                        "scenario": lbl.scenario,
                        "is_hard_negative": lbl.is_hard_negative,
                        "evidences": evidences,
                    }
                )
            elif in_true and not in_pred:
                counts[r]["fn"] += 1
                false_negatives.append(
                    {
                        "call_id": call_id,
                        "rule_id": r,
                        "scenario": lbl.scenario,
                        "predicted_rules": sorted(pred_rules),
                    }
                )

    per_rule: Dict[str, Dict[str, Any]] = {}
    tot_tp = tot_fp = tot_fn = 0
    for r in rules:
        tp = counts[r]["tp"]
        fp = counts[r]["fp"]
        fn = counts[r]["fn"]
        tot_tp += tp
        tot_fp += fp
        tot_fn += fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_rule[r] = {
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "support": counts[r]["support"],
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }

    micro_p = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) > 0 else 1.0
    micro_r = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) > 0 else 1.0
    micro_f1 = (2 * micro_p * micro_r / (micro_p + micro_r)) if (micro_p + micro_r) > 0 else 0.0

    y_true_cal: List[int] = []
    y_prob_cal: List[float] = []
    for call_id, lbl in sorted(label_by_id.items()):
        verdict = verdict_by_id.get(call_id)
        if verdict is None:
            continue
        probs = verdict.metadata.get("tier2_probs", {})
        if not probs:
            continue
        for r in SEMANTIC_RULES:
            if r in probs and r in counts:
                y_true_cal.append(1 if r in lbl.violated_rules else 0)
                y_prob_cal.append(float(probs[r]))

    return {
        "n_calls": len(label_by_id),
        "per_rule": per_rule,
        "micro": {
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": round(micro_p, 4),
            "recall": round(micro_r, 4),
            "f1": round(micro_f1, 4),
        },
        "hard_negatives": {
            "total": hard_neg_total,
            "false_positives": hard_neg_fp,
            "fp_rate": round(hard_neg_fp / hard_neg_total, 4) if hard_neg_total else 0.0,
        },
        "tier2_calibration": compute_calibration_ece(y_true_cal, y_prob_cal),
        "false_negatives": false_negatives,
        "false_positives": false_positives,
    }


def load_gold_cases(gold_path: str | Path) -> Tuple[List[Dict[str, Any]], List[GroundTruthLabel]]:
    """Load self-contained gold_cases.jsonl stripping ground truth before pipeline ingestion."""
    raw_records = load_jsonl(gold_path)
    calls: List[Dict[str, Any]] = []
    labels: List[GroundTruthLabel] = []
    for rec in raw_records:
        calls.append(
            {
                "call_id": rec["call_id"],
                "agent_id": rec["agent_id"],
                "started_at": rec["started_at"],
                "turns": rec["turns"],
            }
        )
        labels.append(
            GroundTruthLabel(
                call_id=rec["call_id"],
                split="gold",
                violated_rules=rec.get("expected_violations", []),
                scenario=rec.get("scenario", "unknown"),
                is_hard_negative=bool(rec.get("is_hard_negative", False)),
            )
        )
    return calls, labels


def evaluate_dataset(
    calls: List[Dict[str, Any]],
    labels: List[GroundTruthLabel],
    policy_path: str | Path,
    db_path: str | Path,
    workers: int = 1,
    rules: Optional[List[str]] = None,
    tier2_bundle: Optional[Tier2ModelBundle] = None,
) -> Dict[str, Any]:
    policy = load_policy(policy_path)
    verdicts = run_pipeline(
        calls, policy=policy, db_path=db_path, workers=workers, tier2_bundle=tier2_bundle
    )
    return compute_rule_metrics(verdicts, labels, rules=rules)


def format_metrics_table(name: str, report: Dict[str, Any]) -> str:
    lines = [
        f"=== Evaluation: {name} (n={report['n_calls']}) ===",
        f"{'Rule':<6} {'Sup':>4} {'TP':>4} {'FP':>4} {'FN':>4} {'Prec':>8} {'Rec':>8} {'F1':>8}",
    ]
    for r, m in sorted(report["per_rule"].items()):
        lines.append(
            f"{r:<6} {m['support']:>4} {m['tp']:>4} {m['fp']:>4} {m['fn']:>4} "
            f"{m['precision']:>8.4f} {m['recall']:>8.4f} {m['f1']:>8.4f}"
        )
    mic = report["micro"]
    lines.append(
        f"{'MICRO':<6} {mic['tp']+mic['fn']:>4} {mic['tp']:>4} {mic['fp']:>4} {mic['fn']:>4} "
        f"{mic['precision']:>8.4f} {mic['recall']:>8.4f} {mic['f1']:>8.4f}"
    )
    hn = report["hard_negatives"]
    lines.append(
        f"Hard negatives: {hn['false_positives']}/{hn['total']} FP (rate={hn['fp_rate']:.4f})"
    )
    cal = report.get("tier2_calibration", {})
    if cal and cal.get("bins"):
        lines.append(f"Tier 2 ECE: {cal['ece']:.4f}")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate VoiceAudit on dev, heldout, and gold sets.")
    parser.add_argument("--policy", default="policies/policy_v1.yaml")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--gold", default="tests/gold/gold_cases.jsonl")
    parser.add_argument("--out", default="results/metrics.json")
    parser.add_argument("--tmp-db-dir", default="results/eval_dbs")
    parser.add_argument("--tier2-model", default="results/tier2_model.joblib")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args(argv)

    data_dir = Path(args.data_dir)
    tmp_db_dir = Path(args.tmp_db_dir)
    tmp_db_dir.mkdir(parents=True, exist_ok=True)
    all_rules = ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09"]
    tier1_rules = ["R01", "R02", "R03", "R04", "R05", "R06"]

    model_path = ensure_tier2_model(
        data_dir / "train_calls.jsonl",
        data_dir / "train_labels.jsonl",
        args.tier2_model,
    )
    bundle = Tier2ModelBundle.load(model_path) if model_path else None

    results: Dict[str, Any] = {}

    for split in ("dev", "test_heldout"):
        calls = load_jsonl(data_dir / f"{split}_calls.jsonl")
        labels = [
            GroundTruthLabel.model_validate(x)
            for x in load_jsonl(data_dir / f"{split}_labels.jsonl")
        ]
        db = tmp_db_dir / f"{split}.db"
        if db.exists():
            db.unlink()
        rep = evaluate_dataset(
            calls,
            labels,
            args.policy,
            db,
            workers=args.workers,
            rules=all_rules,
            tier2_bundle=bundle,
        )
        results[split] = rep
        print(format_metrics_table(split, rep))
        print()

    gold_path = Path(args.gold)
    if gold_path.exists():
        gold_calls, gold_labels = load_gold_cases(gold_path)
        db = tmp_db_dir / "gold.db"
        if db.exists():
            db.unlink()
        gold_rep = evaluate_dataset(
            gold_calls,
            gold_labels,
            args.policy,
            db,
            workers=args.workers,
            rules=tier1_rules,
            tier2_bundle=bundle,
        )
        results["gold"] = gold_rep
        print(format_metrics_table("gold_50_handwritten", gold_rep))
        print()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
