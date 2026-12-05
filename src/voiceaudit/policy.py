"""Policy YAML loader and validator."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional

import yaml
from pydantic import BaseModel, Field


class EscalationConfig(BaseModel):
    low_confidence_threshold: float = Field(default=0.85, ge=0.0, le=1.0)
    semantic_risk_cues: List[str] = Field(default_factory=list)
    injection_cues: List[str] = Field(default_factory=list)


class PipelineConfig(BaseModel):
    max_turns: int = Field(default=200, ge=1)
    max_transcript_chars: int = Field(default=100000, ge=100)
    per_call_timeout_sec: float = Field(default=5.0, gt=0.0)
    default_workers: int = Field(default=2, ge=1)
    escalation: EscalationConfig = Field(default_factory=EscalationConfig)


class RuleConfig(BaseModel):
    id: str
    name: str
    description: str
    severity: Literal["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    type: Literal["deterministic", "semantic"]
    enabled: bool = True
    params: Dict[str, Any] = Field(default_factory=dict)


class Policy(BaseModel):
    policy_version: str
    domain: str = "lending_collections_support"
    pipeline: PipelineConfig = Field(default_factory=PipelineConfig)
    rules: List[RuleConfig]

    def get_rule(self, rule_id: str) -> Optional[RuleConfig]:
        for rule in self.rules:
            if rule.id == rule_id:
                return rule
        return None

    def deterministic_rules(self) -> List[RuleConfig]:
        return [r for r in self.rules if r.type == "deterministic" and r.enabled]

    def semantic_rules(self) -> List[RuleConfig]:
        return [r for r in self.rules if r.type == "semantic" and r.enabled]


def load_policy(path: str | Path) -> Policy:
    """Load and validate a YAML policy file."""
    policy_path = Path(path)
    if not policy_path.exists():
        raise FileNotFoundError(f"Policy file not found: {policy_path}")
    with policy_path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError(f"Policy YAML must be a mapping, got {type(raw).__name__}")
    return Policy.model_validate(raw)
