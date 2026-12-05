"""End-to-end audit pipeline: validate -> dedupe -> Tier 1 -> (Tier 2) -> fail-closed store."""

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

_FIXED_AUDIT_TS = datetime(2026, 1, 1, 0, 0, 0, tzinfo=timezone.utc)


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
        violations = list(t1_runner(call, policy))
        status = VerdictStatus.VIOLATION if violations else VerdictStatus.PASS

        verdict = Verdict(
            call_id=call.call_id,
            status=status,
            violations=violations,
            policy_version=policy.policy_version,
            audited_at=_FIXED_AUDIT_TS,
            pipeline_version=PIPELINE_VERSION,
            metadata={"agent_id": call.agent_id, "turn_count": len(call.turns)},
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


def _worker_audit_item(args: Tuple[Any, Policy, int]) -> Tuple[Verdict, str]:
    raw_call, policy, idx = args
    return audit_single_raw(raw_call, policy, fallback_idx=idx)


def run_pipeline(
    calls: List[Dict[str, Any]],
    policy: Policy,
    db_path: str | Path,
    workers: int = 1,
    per_call_timeout_sec: Optional[float] = None,
    tier1_fn: Optional[Callable[[Call, Policy], Any]] = None,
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

    indexed_items = list(enumerate(calls))
    # Sort input items deterministically by extracted call_id (preserving original idx on tie)
    indexed_items.sort(key=lambda pair: (_extract_call_id(pair[1], pair[0]), pair[0]))

    results: List[Tuple[Verdict, str]] = []

    if workers <= 1 or tier1_fn is not None:
        # Sequential execution (or custom injected tier1_fn in unit tests)
        for idx, raw_call in indexed_items:
            cid = _extract_call_id(raw_call, idx)
            # Check idempotent cache before running if already ingested with exact hash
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

            results.append(audit_single_raw(raw_call, policy, fallback_idx=idx, tier1_fn=tier1_fn))
    else:
        ctx = multiprocessing.get_context("spawn")
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
            future_map: List[Tuple[concurrent.futures.Future[Tuple[Verdict, str]], Any, int]] = []
            for idx, raw_call in indexed_items:
                fut = pool.submit(_worker_audit_item, (raw_call, policy, idx))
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

    # Return deterministically ordered by call_id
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


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Run VoiceAudit pipeline on JSONL calls.")
    parser.add_argument("--calls", required=True, help="Path to calls.jsonl")
    parser.add_argument("--policy", default="policies/policy_v1.yaml", help="Path to policy YAML")
    parser.add_argument("--db", default="results/ledger.db", help="Path to SQLite ledger DB")
    parser.add_argument("--out", default="results/verdicts.jsonl", help="Path to output verdicts JSONL")
    parser.add_argument("--workers", type=int, default=None, help="Number of worker processes")
    args = parser.parse_args(argv)

    policy = load_policy(args.policy)
    workers = args.workers if args.workers is not None else policy.pipeline.default_workers
    calls = load_jsonl(args.calls)
    verdicts = run_pipeline(calls, policy=policy, db_path=args.db, workers=workers)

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

    print("=== VoiceAudit Pipeline Summary ===")
    print(f"Policy version : {policy.policy_version}")
    print(f"Calls processed: {len(calls)} (workers={workers})")
    print(f"Ledger counts  : ingested={ing_cnt}, verdicts={vrd_cnt}")
    print(f"Statuses       : PASS={pass_cnt}, VIOLATION={viol_cnt}, NEEDS_REVIEW={rev_cnt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
