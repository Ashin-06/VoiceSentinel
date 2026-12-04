"""Persistent Atomic DuckDB Token Lifecycle Store (VS-31: durable one-time consumption & revocation)."""

from __future__ import annotations

import logging
import threading
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb

from voicesentinel.models import AuthorizationToken

logger = logging.getLogger(__name__)


class TokenLifecycleStore:
    """Shared durable DuckDB store backing AuthorizationToken issuance, revocation, and one-time use."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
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
        with self._lock, self._conn() as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS authorization_tokens (
                    token_id VARCHAR PRIMARY KEY,
                    session_id VARCHAR NOT NULL,
                    speaker_id VARCHAR NOT NULL,
                    canonical_action VARCHAR NOT NULL,
                    arguments_hash VARCHAR NOT NULL,
                    issued_at DOUBLE NOT NULL,
                    expires_at DOUBLE NOT NULL,
                    consumed BOOLEAN NOT NULL DEFAULT FALSE,
                    consumed_at DOUBLE,
                    revoked BOOLEAN NOT NULL DEFAULT FALSE,
                    revoke_reason VARCHAR
                )
                """
            )

    def _prune_unlocked(self, con: duckdb.DuckDBPyConnection, now: float, max_tracked: int) -> None:
        con.execute("DELETE FROM authorization_tokens WHERE expires_at < ?", [now])
        row = con.execute("SELECT COUNT(*) FROM authorization_tokens").fetchone()
        cnt = int(row[0]) if row else 0
        if cnt > max_tracked:
            overflow = cnt - max_tracked
            con.execute(
                """
                DELETE FROM authorization_tokens
                WHERE token_id IN (
                    SELECT token_id FROM authorization_tokens ORDER BY issued_at ASC LIMIT ?
                )
                """,
                [overflow],
            )

    def record_issued(self, token: AuthorizationToken, max_tracked: int = 1000) -> None:
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO authorization_tokens
                (token_id, session_id, speaker_id, canonical_action, arguments_hash, issued_at, expires_at, consumed, consumed_at, revoked, revoke_reason)
                VALUES (?, ?, ?, ?, ?, ?, ?, FALSE, NULL, FALSE, NULL)
                """,
                [
                    token.token_id,
                    token.session_id,
                    token.speaker_id,
                    token.tool_name,
                    token.arguments_hash,
                    token.issued_at,
                    token.expires_at,
                ],
            )
            self._prune_unlocked(con, now, max_tracked)

    def revoke(self, token_id: str, reason: str = "owner_revoked", default_ttl_s: float = 300.0) -> bool:
        now = time.time()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT 1 FROM authorization_tokens WHERE token_id = ?",
                [token_id],
            ).fetchone()
            if row is not None:
                con.execute(
                    "UPDATE authorization_tokens SET revoked = TRUE, revoke_reason = ? WHERE token_id = ?",
                    [reason, token_id],
                )
                return True
            con.execute(
                """
                INSERT INTO authorization_tokens
                (token_id, session_id, speaker_id, canonical_action, arguments_hash, issued_at, expires_at, consumed, consumed_at, revoked, revoke_reason)
                VALUES (?, 'revoked', 'revoked', 'revoked', '', ?, ?, FALSE, NULL, TRUE, ?)
                """,
                [token_id, now, now + default_ttl_s, reason],
            )
            return False

    def atomic_check_and_consume(self, token_id: str, consume_once: bool = True) -> tuple[bool, str]:
        """Atomically verify token revocation/consumption state and mark consumed when valid."""
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                row = con.execute(
                    "SELECT consumed, revoked, revoke_reason, expires_at FROM authorization_tokens WHERE token_id = ?",
                    [token_id],
                ).fetchone()
                if row is not None:
                    consumed, revoked, revoke_reason, _exp = row
                    if bool(revoked):
                        con.execute("ROLLBACK")
                        return False, f"TOKEN_REVOKED:{revoke_reason or 'revoked'}"
                    if bool(consumed):
                        con.execute("ROLLBACK")
                        return False, "TOKEN_ALREADY_CONSUMED"
                    if consume_once:
                        con.execute(
                            "UPDATE authorization_tokens SET consumed = TRUE, consumed_at = ? WHERE token_id = ?",
                            [now, token_id],
                        )
                elif consume_once:
                    con.execute(
                        """
                        INSERT INTO authorization_tokens
                        (token_id, session_id, speaker_id, canonical_action, arguments_hash, issued_at, expires_at, consumed, consumed_at, revoked, revoke_reason)
                        VALUES (?, 'external', 'external', 'external', '', ?, ?, TRUE, ?, FALSE, NULL)
                        """,
                        [token_id, now, now + 60.0, now],
                    )
                con.execute("COMMIT")
                return True, "AUTHORIZED"
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logger.debug("Token rollback skipped: %s", rb_exc)
                raise

    def count_active(self) -> int:
        now = time.time()
        with self._lock, self._conn() as con:
            self._prune_unlocked(con, now, max_tracked=10_000)
            row = con.execute("SELECT COUNT(*) FROM authorization_tokens").fetchone()
        return int(row[0]) if row else 0

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None
