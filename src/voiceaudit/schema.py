"""Pydantic data models for calls, violations, verdicts, and synthetic labels."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class VerdictStatus(str, Enum):
    PASS = "PASS"
    VIOLATION = "VIOLATION"
    NEEDS_REVIEW = "NEEDS_REVIEW"


class Turn(BaseModel):
    speaker: Literal["agent", "customer"]
    text: str
    t_start: float = Field(..., ge=0.0)
    t_end: float = Field(..., ge=0.0)
    asr_confidence: Optional[float] = Field(default=None, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def validate_timestamps(self) -> "Turn":
        if self.t_end < self.t_start:
            raise ValueError(
                f"t_end ({self.t_end}) must be >= t_start ({self.t_start})"
            )
        return self


class Call(BaseModel):
    call_id: str = Field(..., min_length=1)
    agent_id: str = Field(..., min_length=1)
    started_at: datetime
    turns: List[Turn] = Field(..., min_length=1)

    @field_validator("call_id", "agent_id")
    @classmethod
    def non_blank(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("Identifier must not be blank")
        return v

    @model_validator(mode="after")
    def validate_turn_order(self) -> "Call":
        prev_start = -1.0
        for idx, turn in enumerate(self.turns):
            if turn.t_start < prev_start:
                raise ValueError(
                    f"Out-of-order turn at index {idx}: "
                    f"t_start={turn.t_start} < prev_t_start={prev_start}"
                )
            prev_start = turn.t_start
        return self


class Violation(BaseModel):
    rule_id: str
    severity: Severity
    turn_index: int = Field(..., ge=-1)
    evidence_span: str
    tier: Literal[1, 2]
    confidence: float = Field(..., ge=0.0, le=1.0)
    details: Optional[str] = None


class Verdict(BaseModel):
    call_id: str
    status: VerdictStatus
    violations: List[Violation] = Field(default_factory=list)
    policy_version: str
    audited_at: datetime = Field(
        default_factory=lambda: datetime.now(timezone.utc)
    )
    pipeline_version: str
    tier2_invoked: bool = False
    judge_invoked: bool = False
    review_reason: Optional[str] = None
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GroundTruthLabel(BaseModel):
    call_id: str
    split: str
    violated_rules: List[str] = Field(default_factory=list)
    scenario: str = "compliant"
    is_hard_negative: bool = False
