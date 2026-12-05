"""Continuous monitoring: rolling per-rule/per-agent violation rates and EWMA drift alerts."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional

from voiceaudit.pipeline import load_jsonl
from voiceaudit.schema import Verdict


@dataclass
class DriftAlert:
    agent_id: str
    rule_id: str
    window_index: int
    call_id: str
    ewma: float
    baseline: float
    threshold: float


class DriftMonitor:
    """EWMA drift detector tracking per-(agent_id, rule_id) violation rates."""

    def __init__(
        self,
        alpha: float = 0.25,
        baseline_rate: float = 0.05,
        alert_threshold: float = 0.25,
        min_samples: int = 8,
    ) -> None:
        self.alpha = alpha
        self.baseline_rate = baseline_rate
        self.alert_threshold = alert_threshold
        self.min_samples = min_samples
        self._ewma: Dict[tuple, float] = defaultdict(lambda: self.baseline_rate)
        self._counts: Dict[tuple, int] = defaultdict(int)
        self._positives: Dict[tuple, int] = defaultdict(int)
        self.alerts: List[DriftAlert] = []

    def observe(self, verdict: Verdict, tracked_rules: Optional[List[str]] = None) -> List[DriftAlert]:
        agent_id = str(verdict.metadata.get("agent_id", "unknown"))
        rules = tracked_rules or ["R01", "R02", "R03", "R04", "R05", "R06", "R07", "R08", "R09"]
        violated = {v.rule_id for v in verdict.violations}

        new_alerts: List[DriftAlert] = []
        for r in rules:
            key = (agent_id, r)
            x = 1.0 if r in violated else 0.0
            self._counts[key] += 1
            if x > 0:
                self._positives[key] += 1
            prev = self._ewma[key]
            curr = self.alpha * x + (1.0 - self.alpha) * prev
            self._ewma[key] = curr

            if self._counts[key] >= self.min_samples and curr >= self.alert_threshold and prev < self.alert_threshold:
                alert = DriftAlert(
                    agent_id=agent_id,
                    rule_id=r,
                    window_index=self._counts[key],
                    call_id=verdict.call_id,
                    ewma=round(curr, 4),
                    baseline=self.baseline_rate,
                    threshold=self.alert_threshold,
                )
                self.alerts.append(alert)
                new_alerts.append(alert)
        return new_alerts

    def summary(self) -> Dict[str, Any]:
        per_agent_rule: Dict[str, Dict[str, Any]] = defaultdict(dict)
        for (agent_id, rule_id), cnt in sorted(self._counts.items()):
            pos = self._positives[(agent_id, rule_id)]
            per_agent_rule[agent_id][rule_id] = {
                "calls": cnt,
                "violations": pos,
                "rate": round(pos / cnt, 4) if cnt else 0.0,
                "ewma": round(self._ewma[(agent_id, rule_id)], 4),
            }
        return {
            "alpha": self.alpha,
            "baseline_rate": self.baseline_rate,
            "alert_threshold": self.alert_threshold,
            "alerts": [asdict(a) for a in self.alerts],
            "per_agent_rule": dict(per_agent_rule),
        }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run EWMA drift monitor over verdicts JSONL.")
    parser.add_argument("--verdicts", default="results/verdicts.jsonl")
    parser.add_argument("--out", default="results/monitor.json")
    args = parser.parse_args(argv)

    records = load_jsonl(args.verdicts)
    mon = DriftMonitor()
    for rec in records:
        v = Verdict.model_validate(rec)
        mon.observe(v)

    rep = mon.summary()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"Drift monitor: {len(records)} verdicts analyzed, {len(rep['alerts'])} alerts -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
