"""SQLite WAL-mode verdict ledger guaranteeing idempotency and exactly-once accounting."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from voiceaudit.schema import Severity, Verdict, VerdictStatus, Violation


def compute_payload_hash(raw_payload: Dict[str, Any]) -> str:
    """Deterministic SHA-256 hash of canonical JSON representation of a call payload."""
    canonical = json.dumps(raw_payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class VerdictStore:
    """Idempotent SQLite ledger pairing `ingested` and `verdicts` in one transaction."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0, isolation_level=None)
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA synchronous=NORMAL;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.execute("PRAGMA busy_timeout=30000;")
        return conn

    def _init_db(self) -> None:
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS ingested (
                    call_id TEXT PRIMARY KEY,
                    payload_hash TEXT NOT NULL,
                    status TEXT NOT NULL,
                    ingested_at TEXT NOT NULL
                );
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS verdicts (
                    call_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    verdict_json TEXT NOT NULL,
                    policy_version TEXT NOT NULL,
                    audited_at TEXT NOT NULL,
                    FOREIGN KEY(call_id) REFERENCES ingested(call_id)
                );
                """
            )
            conn.execute("COMMIT;")
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def get_verdict(self, call_id: str) -> Optional[Verdict]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT verdict_json FROM verdicts WHERE call_id = ?;", (call_id,)
            ).fetchone()
            if row is None:
                return None
            return Verdict.model_validate_json(row[0])
        finally:
            conn.close()

    def get_ingested_hash(self, call_id: str) -> Optional[str]:
        conn = self._connect()
        try:
            row = conn.execute(
                "SELECT payload_hash FROM ingested WHERE call_id = ?;", (call_id,)
            ).fetchone()
            return row[0] if row else None
        finally:
            conn.close()

    def upsert_verdict(
        self, verdict: Verdict, payload_hash: str
    ) -> Tuple[Verdict, str]:
        """
        Persist verdict atomically with its ingest ledger entry.
        Returns (stored_verdict, action) where action is one of:
          - 'inserted': newly recorded call
          - 'duplicate_idempotent': exact same call_id & payload_hash already audited
          - 'conflict_flagged': same call_id with DIFFERENT payload_hash -> flagged NEEDS_REVIEW
        """
        conn = self._connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            existing = conn.execute(
                "SELECT i.payload_hash, v.verdict_json FROM ingested i "
                "JOIN verdicts v ON i.call_id = v.call_id WHERE i.call_id = ?;",
                (verdict.call_id,),
            ).fetchone()

            if existing is not None:
                old_hash, old_verdict_json = existing
                old_verdict = Verdict.model_validate_json(old_verdict_json)
                if old_hash == payload_hash:
                    conn.execute("COMMIT;")
                    return old_verdict, "duplicate_idempotent"

                # Different payload for an existing call_id: flag NEEDS_REVIEW, never silently overwrite
                conflict_note = (
                    f"duplicate_call_id_conflict: existing_hash={old_hash[:12]} "
                    f"incoming_hash={payload_hash[:12]}"
                )
                flagged = old_verdict.model_copy(
                    update={
                        "status": VerdictStatus.NEEDS_REVIEW,
                        "review_reason": conflict_note,
                        "audited_at": datetime.now(timezone.utc),
                        "metadata": {
                            **old_verdict.metadata,
                            "duplicate_conflict": True,
                            "incoming_hash": payload_hash,
                        },
                    }
                )
                if not any(v.details == "duplicate_call_id_conflict" for v in flagged.violations):
                    flagged.violations = [
                        *flagged.violations,
                        Violation(
                            rule_id="INVARIANT_CONFLICT",
                            severity=Severity.HIGH,
                            turn_index=-1,
                            evidence_span=conflict_note,
                            tier=1,
                            confidence=1.0,
                            details="duplicate_call_id_conflict",
                        ),
                    ]
                flagged_json = flagged.model_dump_json()
                conn.execute(
                    "UPDATE ingested SET status = ? WHERE call_id = ?;",
                    (flagged.status.value, flagged.call_id),
                )
                conn.execute(
                    "UPDATE verdicts SET status = ?, verdict_json = ?, audited_at = ? WHERE call_id = ?;",
                    (
                        flagged.status.value,
                        flagged_json,
                        flagged.audited_at.isoformat(),
                        flagged.call_id,
                    ),
                )
                conn.execute("COMMIT;")
                return flagged, "conflict_flagged"

            now_iso = datetime.now(timezone.utc).isoformat()
            verdict_json = verdict.model_dump_json()
            conn.execute(
                "INSERT INTO ingested (call_id, payload_hash, status, ingested_at) VALUES (?, ?, ?, ?);",
                (verdict.call_id, payload_hash, verdict.status.value, now_iso),
            )
            conn.execute(
                "INSERT INTO verdicts (call_id, status, verdict_json, policy_version, audited_at) "
                "VALUES (?, ?, ?, ?, ?);",
                (
                    verdict.call_id,
                    verdict.status.value,
                    verdict_json,
                    verdict.policy_version,
                    verdict.audited_at.isoformat(),
                ),
            )
            conn.execute("COMMIT;")
            return verdict, "inserted"
        except Exception:
            conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    def counts(self) -> Tuple[int, int]:
        """Return (ingested_count, verdict_count)."""
        conn = self._connect()
        try:
            ing = conn.execute("SELECT COUNT(*) FROM ingested;").fetchone()[0]
            vrd = conn.execute("SELECT COUNT(*) FROM verdicts;").fetchone()[0]
            return int(ing), int(vrd)
        finally:
            conn.close()

    def list_verdicts(self) -> List[Verdict]:
        """Return all stored verdicts deterministically ordered by call_id."""
        conn = self._connect()
        try:
            rows = conn.execute(
                "SELECT verdict_json FROM verdicts ORDER BY call_id ASC;"
            ).fetchall()
            return [Verdict.model_validate_json(r[0]) for r in rows]
        finally:
            conn.close()
