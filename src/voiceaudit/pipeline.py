"""End-to-end audit pipeline: validate -> dedupe -> Tier 1 -> Tier 2 -> monotonicity -> fail-closed store."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import multiprocessing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

from voiceaudit import __version__ as PIPELINE_VERSION
from voiceaudit.policy import Policy, load_policy
from voiceaudit.schema import Call, Verdict, VerdictStatus
from voiceaudit.store import VerdictStore, compute_payload_hash
from voiceaudit.tier1 import run_tier1
from voiceaudit.tier2 import (
    Tier2ModelBundle,
    enforce_monotonicity,
    run_tier2,
    should_escalate,
)

_FIXED_AUDIT_TS = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)
_WORKER_BUNDLE_CACHE: Dict[str, Tier2ModelBundle] = {}


def _get_worker_bundle(model_path: Optional[str]) -> Optional[Tier2ModelBundle]:
    if not model_path:
        return None
    if model_path not in _WORKER_BUNDLE_CACHE:
        _WORKER_BUNDLE_CACHE[model_path] = Tier2ModelBundle.load(model_path)
    return _WORKER_BUNDLE_CACHE[model_path]


def _extract_call_id(raw: Any, fallback_idx: int) -> str:
    if isinstance(raw, dict):
        cid = raw.get("call_id")
        if isinstance(cid, str) and cid.strip():
            return cid.strip()
    return f"__malformed_{fallback_idx:06d}"


def _fail_closed_verdict(
    call_id: str,
    policy_version: str,
    reason: str,
) -> Verdict:
    return Verdict(
        call_id=call_id,
        status=VerdictStatus.NEEDS_REVIEW,
        violations=[],
        policy_version=policy_version,
        audited_at=_FIXED_AUDIT_TS,
        pipeline_version=PIPELINE_VERSION,
        review_reason=reason,
    )


def audit_single_raw(
    raw_call: Any,
    policy: Policy,
    fallback_idx: int = 0,
    tier1_fn: Optional[Callable[[Call, Policy], Any]] = None,
    tier2_bundle: Optional[Tier2ModelBundle] = None,
) -> Tuple[Verdict, str]:
    """
    Audit a single raw call dictionary. Fail-closed on any validation error,
    size limit violation, or runtime exception.
    Returns (Verdict, payload_hash).
    """
    call_id = _extract_call_id(raw_call, fallback_idx)
    try:
        payload_hash = compute_payload_hash(
            raw_call if isinstance(raw_call, dict) else {"raw": str(raw_call)}
        )
    except Exception:
        payload_hash = compute_payload_hash({"malformed": call_id, "idx": fallback_idx})

    try:
        if not isinstance(raw_call, dict):
            raise ValueError(f"Expected dict payload, got {type(raw_call).__name__}")

        call = Call.model_validate(raw_call)
        if len(call.turns) > policy.pipeline.max_turns:
            raise ValueError(
                f"Transcript turns ({len(call.turns)}) exceed max_turns ({policy.pipeline.max_turns})"
            )
        total_chars = sum(len(t.text) for t in call.turns)
        if total_chars > policy.pipeline.max_transcript_chars:
            raise ValueError(
                f"Transcript chars ({total_chars}) exceed max_transcript_chars ({policy.pipeline.max_transcript_chars})"
            )

        t1_runner = tier1_fn or run_tier1
        tier1_violations = list(t1_runner(call, policy))

        tier2_invoked = False
        judge_invoked = False
        escalation_reasons: List[str] = []
        tier2_probs: Dict[str, float] = {}
        final_violations = tier1_violations

        if tier2_bundle is not None and policy.semantic_rules():
            esc = should_escalate(call, tier1_violations, policy)
            if esc.escalate:
                tier2_invoked = True
                escalation_reasons = esc.reasons
                t2_violations, judge_invoked, tier2_probs = run_tier2(
                    call, policy, tier2_bundle
                )
                final_violations = enforce_monotonicity(tier1_violations, t2_violations)

        status = VerdictStatus.VIOLATION if final_violations else VerdictStatus.PASS

        verdict = Verdict(
            call_id=call.call_id,
            status=status,
            violations=final_violations,
            policy_version=policy.policy_version,
            audited_at=_FIXED_AUDIT_TS,
            pipeline_version=PIPELINE_VERSION,
            tier2_invoked=tier2_invoked,
            judge_invoked=judge_invoked,
            metadata={
                "agent_id": call.agent_id,
                "turn_count": len(call.turns),
                "escalation_reasons": escalation_reasons,
                "tier2_probs": {k: round(v, 4) for k, v in tier2_probs.items()},
            },
        )
        return verdict, payload_hash
    except Exception as exc:
        return (
            _fail_closed_verdict(
                call_id=call_id,
                policy_version=policy.policy_version,
                reason=f"{type(exc).__name__}: {exc}",
            ),
            payload_hash,
        )


def _worker_audit_item(args: Tuple[Any, Policy, int, Optional[str]]) -> Tuple[Verdict, str]:
    raw_call, policy, idx, model_path = args
    bundle = _get_worker_bundle(model_path)
    return audit_single_raw(raw_call, policy, fallback_idx=idx, tier2_bundle=bundle)


def run_pipeline(
    calls: List[Dict[str, Any]],
    policy: Policy,
    db_path: str | Path,
    workers: int = 1,
    per_call_timeout_sec: Optional[float] = None,
    tier1_fn: Optional[Callable[[Call, Policy], Any]] = None,
    tier2_bundle: Optional[Tier2ModelBundle] = None,
    tier2_model_path: Optional[str | Path] = None,
) -> List[Verdict]:
    """
    Audit a batch of raw calls and persist verdicts into SQLite ledger.
    Deterministic output ordering (sorted by call_id) regardless of worker count.
    """
    store = VerdictStore(db_path)
    timeout = (
        per_call_timeout_sec
        if per_call_timeout_sec is not None
        else policy.pipeline.per_call_timeout_sec
    )

    if tier2_bundle is None and tier2_model_path is not None and Path(tier2_model_path).exists():
        tier2_bundle = Tier2ModelBundle.load(tier2_model_path)

    model_path_str: Optional[str] = None
    if tier2_model_path is not None and Path(tier2_model_path).exists():
        model_path_str = str(tier2_model_path)

    indexed_items = list(enumerate(calls))
    indexed_items.sort(key=lambda pair: (_extract_call_id(pair[1], pair[0]), pair[0]))

    results: List[Tuple[Verdict, str]] = []

    if workers <= 1 or tier1_fn is not None or (tier2_bundle is not None and model_path_str is None):
        for idx, raw_call in indexed_items:
            cid = _extract_call_id(raw_call, idx)
            try:
                p_hash = compute_payload_hash(
                    raw_call if isinstance(raw_call, dict) else {"raw": str(raw_call)}
                )
            except Exception:
                p_hash = compute_payload_hash({"malformed": cid, "idx": idx})

            existing_hash = store.get_ingested_hash(cid)
            if existing_hash is not None and existing_hash == p_hash:
                existing_v = store.get_verdict(cid)
                if existing_v is not None:
                    results.append((existing_v, p_hash))
                    continue

            results.append(
                audit_single_raw(
                    raw_call,
                    policy,
                    fallback_idx=idx,
                    tier1_fn=tier1_fn,
                    tier2_bundle=tier2_bundle,
                )
            )
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map: List[Tuple[concurrent.futures.Future[Tuple[Verdict, str]], Any, int]] = []
            for idx, raw_call in indexed_items:
                fut = pool.submit(_worker_audit_item, (raw_call, policy, idx, model_path_str))
                future_map.append((fut, raw_call, idx))

            for fut, raw_call, idx in future_map:
                cid = _extract_call_id(raw_call, idx)
                try:
                    p_hash = compute_payload_hash(
                        raw_call if isinstance(raw_call, dict) else {"raw": str(raw_call)}
                    )
                except Exception:
                    p_hash = compute_payload_hash({"malformed": cid, "idx": idx})
                try:
                    verdict, p_hash = fut.result(timeout=timeout)
                    results.append((verdict, p_hash))
                except Exception as exc:
                    results.append(
                        (
                            _fail_closed_verdict(
                                call_id=cid,
                                policy_version=policy.policy_version,
                                reason=f"WorkerError({type(exc).__name__}): {exc}",
                            ),
                            p_hash,
                        )
                    )

    stored_verdicts: List[Verdict] = []
    for verdict, p_hash in results:
        saved, _ = store.upsert_verdict(verdict, p_hash)
        stored_verdicts.append(saved)

    stored_verdicts.sort(key=lambda v: v.call_id)
    return stored_verdicts


def load_jsonl(path: str | Path) -> List[Dict[str, Any]]:
    records: List[Dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                records.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                records.append({"call_id": f"__json_err_{line_no:06d}", "_raw_error": str(exc)})
    return records


def ensure_tier2_model(
    train_calls: str | Path = "data/train_calls.jsonl",
    train_labels: str | Path = "data/train_labels.jsonl",
    model_out: str | Path = "results/tier2_model.joblib",
) -> Optional[Path]:
    tc = Path(train_calls)
    tl = Path(train_labels)
    mp = Path(model_out)
    if tc.exists() and tl.exists():
        bundle = Tier2ModelBundle.train_from_jsonl(tc, tl)
        bundle.save(mp)
        return mp
    if mp.exists():
        return mp
    return None


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run VoiceAudit pipeline on JSONL calls.")
    parser.add_argument("--calls", required=True, help="Path to calls.jsonl")
    parser.add_argument("--policy", default="policies/policy_v1.yaml", help="Path to policy YAML")
    parser.add_argument("--db", default="results/ledger.db", help="Path to SQLite ledger DB")
    parser.add_argument("--out", default="results/verdicts.jsonl", help="Path to output verdicts JSONL")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes")
    parser.add_argument("--train-calls", default="data/train_calls.jsonl")
    parser.add_argument("--train-labels", default="data/train_labels.jsonl")
    parser.add_argument("--tier2-model", default="results/tier2_model.joblib")
    parser.add_argument("--no-tier2", action="store_true")
    args = parser.parse_args(argv)

    policy = load_policy(args.policy)
    workers = args.workers if args.workers is not None else policy.pipeline.default_workers
    calls = load_jsonl(args.calls)

    model_path = None
    if not args.no_tier2:
        model_path = ensure_tier2_model(args.train_calls, args.train_labels, args.tier2_model)

    verdicts = run_pipeline(
        calls,
        policy=policy,
        db_path=args.db,
        workers=workers,
        tier2_model_path=model_path,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for v in verdicts:
            f.write(v.model_dump_json() + "\n")

    store = VerdictStore(args.db)
    ing_cnt, vrd_cnt = store.counts()
    pass_cnt = sum(1 for v in verdicts if v.status == VerdictStatus.PASS)
    viol_cnt = sum(1 for v in verdicts if v.status == VerdictStatus.VIOLATION)
    rev_cnt = sum(1 for v in verdicts if v.status == VerdictStatus.NEEDS_REVIEW)
    t2_cnt = sum(1 for v in verdicts if v.tier2_invoked)
    j_cnt = sum(1 for v in verdicts if v.judge_invoked)

    print("=== VoiceAudit Pipeline Summary ===")
    print(f"Policy version : {policy.policy_version}")
    print(f"Calls processed: {len(calls)} (workers={workers})")
    print(f"Ledger counts  : ingested={ing_cnt}, verdicts={vrd_cnt}")
    print(f"Statuses       : PASS={pass_cnt}, VIOLATION={viol_cnt}, NEEDS_REVIEW={rev_cnt}")
    print(f"Escalations    : tier2_invoked={t2_cnt}, judge_invoked={j_cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
