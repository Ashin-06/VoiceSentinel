"""Tamper-evident HMAC-chained DuckDB forensic audit ledger."""

from __future__ import annotations

import hashlib
import hmac
import json
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterator

import duckdb

from voicesentinel.models import AuditEntry

GENESIS_HASH = "0" * 64


class AuditLedger:
    """Append-only HMAC-SHA256 hash-chained audit ledger backed by DuckDB."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        hmac_secret: str = "voicesentinel-dev-secret-key",
    ) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._secret = hmac_secret.encode("utf-8")
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        # Keep persistent connection only for :memory: DB; open/close per call for file DBs
        # to avoid Windows file lock issues.
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            con = duckdb.connect(self.db_path)
            try:
                yield con
            finally:
                con.close()

    def _init_schema(self) -> None:
        with self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS audit_logs (
                    seq BIGINT PRIMARY KEY,
                    timestamp VARCHAR NOT NULL,
                    session_id VARCHAR NOT NULL,
                    event_type VARCHAR NOT NULL,
                    payload_json VARCHAR NOT NULL,
                    prev_hash VARCHAR NOT NULL,
                    entry_hash VARCHAR NOT NULL
                )
                """
            )

    def _compute_hash(
        self, seq: int, timestamp: str, session_id: str, event_type: str, payload_json: str, prev_hash: str
    ) -> str:
        msg = f"{seq}|{timestamp}|{session_id}|{event_type}|{payload_json}|{prev_hash}".encode("utf-8")
        return hmac.new(self._secret, msg, hashlib.sha256).hexdigest()

    def append(self, session_id: str, event_type: str, payload: dict[str, Any]) -> AuditEntry:
        payload_json = json.dumps(payload, sort_keys=True, ensure_ascii=False, default=str)
        ts = datetime.now(timezone.utc).isoformat()
        with self._conn() as con:
            row = con.execute(
                "SELECT seq, entry_hash FROM audit_logs ORDER BY seq DESC LIMIT 1"
            ).fetchone()
            if row is None:
                seq = 1
                prev_hash = GENESIS_HASH
            else:
                seq = int(row[0]) + 1
                prev_hash = str(row[1])

            entry_hash = self._compute_hash(seq, ts, session_id, event_type, payload_json, prev_hash)
            con.execute(
                "INSERT INTO audit_logs VALUES (?, ?, ?, ?, ?, ?, ?)",
                [seq, ts, session_id, event_type, payload_json, prev_hash, entry_hash],
            )
        return AuditEntry(
            seq=seq,
            timestamp=ts,
            session_id=session_id,
            event_type=event_type,
            payload_json=payload_json,
            prev_hash=prev_hash,
            entry_hash=entry_hash,
        )

    def list_entries(self, limit: int = 100) -> list[AuditEntry]:
        with self._conn() as con:
            rows = con.execute(
                "SELECT seq, timestamp, session_id, event_type, payload_json, prev_hash, entry_hash "
                "FROM audit_logs ORDER BY seq ASC LIMIT ?",
                [limit],
            ).fetchall()
        return [
            AuditEntry(
                seq=int(r[0]),
                timestamp=str(r[1]),
                session_id=str(r[2]),
                event_type=str(r[3]),
                payload_json=str(r[4]),
                prev_hash=str(r[5]),
                entry_hash=str(r[6]),
            )
            for r in rows
        ]

    def verify_chain(self) -> tuple[bool, list[str]]:
        """Recompute all HMAC hashes and links to detect tampering, deletion, or reordering."""
        entries = self.list_entries(limit=100_000)
        errors: list[str] = []
        expected_prev = GENESIS_HASH
        expected_seq = 1

        for entry in entries:
            if entry.seq != expected_seq:
                errors.append(f"Sequence gap/mismatch at seq={entry.seq} (expected {expected_seq})")
            if entry.prev_hash != expected_prev:
                errors.append(f"Broken prev_hash link at seq={entry.seq}")
            recomputed = self._compute_hash(
                entry.seq,
                entry.timestamp,
                entry.session_id,
                entry.event_type,
                entry.payload_json,
                entry.prev_hash,
            )
            if not hmac.compare_digest(recomputed, entry.entry_hash):
                errors.append(f"HMAC signature mismatch at seq={entry.seq} (payload or metadata tampered)")
            expected_prev = entry.entry_hash
            expected_seq = entry.seq + 1

        return (len(errors) == 0), errors

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
