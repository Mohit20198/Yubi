"""Invariant 4: Determinism across worker counts (1 vs 4) and input permutations."""

from __future__ import annotations

from pathlib import Path

from voiceaudit.generator import generate_split
from voiceaudit.pipeline import run_pipeline
from voiceaudit.policy import load_policy

POLICY_PATH = Path(__file__).resolve().parents[1] / "policies" / "policy_v1.yaml"


def test_invariant_4_determinism_across_workers(tmp_path: Path):
    policy = load_policy(POLICY_PATH)
    calls, _ = generate_split("det", n_calls=40, seed=303)

    v1 = run_pipeline(calls, policy=policy, db_path=tmp_path / "w1.db", workers=1)
    v4 = run_pipeline(list(reversed(calls)), policy=policy, db_path=tmp_path / "w4.db", workers=4)

    s1 = "\n".join(v.model_dump_json() for v in v1)
    s4 = "\n".join(v.model_dump_json() for v in v4)
    assert s1 == s4
