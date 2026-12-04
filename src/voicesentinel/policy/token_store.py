"""Persistent Atomic DuckDB Token & Step-Up Confirmation Lifecycle Store (VS-31, VS-36, VS-37)."""

from __future__ import annotations

import json
import logging
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import duckdb

from voicesentinel.models import AuthorizationToken, TransactionConfirmation

logger = logging.getLogger(__name__)


class TokenLifecycleStore:
    """Shared durable DuckDB store backing AuthorizationToken and StepUpConfirmation lifecycles."""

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

    def _run_with_retry(self, op: Callable[[], Any], *, max_retries: int = 8, base_delay_s: float = 0.02) -> Any:
        for attempt in range(max_retries):
            try:
                return op()
            except duckdb.Error as exc:
                msg = str(exc).lower()
                transient = any(tok in msg for tok in ("lock", "conflict", "busy", "cannot open file", "io error"))
                if not transient or attempt + 1 >= max_retries:
                    raise
                time.sleep(base_delay_s * (2 ** min(attempt, 4)) + random.uniform(0.0, 0.015))
        return op()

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
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS step_up_confirmations (
                    confirmation_id VARCHAR PRIMARY KEY,
                    session_id VARCHAR NOT NULL,
                    canonical_action VARCHAR NOT NULL,
                    tool_name VARCHAR NOT NULL,
                    sensitivity VARCHAR NOT NULL,
                    human_summary VARCHAR NOT NULL,
                    structured_fields_json VARCHAR NOT NULL,
                    arguments_hash VARCHAR NOT NULL,
                    challenge_nonce VARCHAR NOT NULL,
                    approval_phrase VARCHAR NOT NULL,
                    required_terms_json VARCHAR NOT NULL,
                    state VARCHAR NOT NULL,
                    issued_token_id VARCHAR,
                    created_at DOUBLE NOT NULL,
                    expires_at DOUBLE NOT NULL,
                    updated_at DOUBLE NOT NULL,
                    state_reason VARCHAR
                )
                """
            )
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS execution_outcomes (
                    envelope_id VARCHAR PRIMARY KEY,
                    idempotency_key VARCHAR UNIQUE NOT NULL,
                    token_id VARCHAR NOT NULL,
                    confirmation_id VARCHAR,
                    canonical_action VARCHAR NOT NULL,
                    arguments_hash VARCHAR NOT NULL,
                    status VARCHAR NOT NULL,
                    output_sha256 VARCHAR,
                    external_ref VARCHAR,
                    error_detail VARCHAR,
                    started_at DOUBLE NOT NULL,
                    updated_at DOUBLE NOT NULL
                )
                """
            )

    def _prune_unlocked(self, con: duckdb.DuckDBPyConnection, now: float, max_tracked: int) -> None:
        """Prune ONLY expired rows (VS-37: never delete unexpired valid/consumed/revoked tokens)."""
        _ = max_tracked
        con.execute("DELETE FROM authorization_tokens WHERE expires_at < ?", [now])
        con.execute(
            """
            DELETE FROM step_up_confirmations
            WHERE expires_at < ? AND state NOT IN ('PENDING', 'APPROVED', 'TOKEN_ISSUED')
            """,
            [now - 300.0],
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
        """Fail-closed atomic verification & one-time consumption against recorded store state (VS-37)."""
        now = time.time()
        with self._lock, self._conn() as con:
            try:
                con.execute("BEGIN TRANSACTION")
                row = con.execute(
                    "SELECT consumed, revoked, revoke_reason, expires_at FROM authorization_tokens WHERE token_id = ?",
                    [token_id],
                ).fetchone()
                if row is None:
                    con.execute("ROLLBACK")
                    return False, "TOKEN_UNKNOWN_OR_UNRECORDED"
                consumed, revoked, revoke_reason, exp = row
                if bool(revoked):
                    con.execute("ROLLBACK")
                    return False, f"TOKEN_REVOKED:{revoke_reason or 'revoked'}"
                if bool(consumed):
                    con.execute("ROLLBACK")
                    return False, "TOKEN_ALREADY_CONSUMED"
                if float(exp) < now:
                    con.execute("ROLLBACK")
                    return False, "TOKEN_EXPIRED"
                if consume_once:
                    con.execute(
                        "UPDATE authorization_tokens SET consumed = TRUE, consumed_at = ? WHERE token_id = ?",
                        [now, token_id],
                    )
                    con.execute(
                        """
                        UPDATE step_up_confirmations
                        SET state = 'EXECUTED', updated_at = ?, state_reason = 'token_consumed'
                        WHERE issued_token_id = ? AND state = 'TOKEN_ISSUED'
                        """,
                        [now, token_id],
                    )
                con.execute("COMMIT")
                return True, "AUTHORIZED"
            except duckdb.Error as db_exc:
                logger.warning("Token lifecycle store error (fail-closed): %s", db_exc)
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logger.debug("Token rollback skipped: %s", rb_exc)
                return False, "TOKEN_STORE_ERROR"

    def save_confirmation(
        self,
        confirmation: TransactionConfirmation,
        *,
        session_id: str,
        tool_name: str,
    ) -> None:
        now = time.time()

        def _write() -> None:
            with self._lock, self._conn() as con:
                existing = con.execute(
                    "SELECT 1 FROM step_up_confirmations WHERE confirmation_id = ?",
                    [confirmation.confirmation_id],
                ).fetchone()
                if existing is not None:
                    raise ValueError(
                        f"CONFIRMATION_ID_ALREADY_EXISTS: '{confirmation.confirmation_id}' cannot be overwritten."
                    )
                con.execute(
                    """
                    INSERT INTO step_up_confirmations (
                        confirmation_id, session_id, canonical_action, tool_name, sensitivity,
                        human_summary, structured_fields_json, arguments_hash,
                        challenge_nonce, approval_phrase, required_terms_json,
                        state, issued_token_id, created_at, expires_at, updated_at, state_reason
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'PENDING', NULL, ?, ?, ?, 'registered')
                    """,
                    [
                        confirmation.confirmation_id,
                        session_id,
                        confirmation.canonical_action,
                        tool_name,
                        confirmation.sensitivity.value,
                        confirmation.human_summary,
                        json.dumps(confirmation.structured_fields, sort_keys=True, default=str),
                        confirmation.arguments_hash,
                        confirmation.challenge_nonce,
                        confirmation.approval_phrase,
                        json.dumps(confirmation.required_terms),
                        now,
                        confirmation.expires_at,
                        now,
                    ],
                )

        self._run_with_retry(_write)

    def get_confirmation(self, confirmation_id: str) -> dict[str, Any] | None:
        now = time.time()
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT confirmation_id, session_id, canonical_action, tool_name, sensitivity,
                       human_summary, structured_fields_json, arguments_hash,
                       challenge_nonce, approval_phrase, required_terms_json,
                       state, issued_token_id, created_at, expires_at, updated_at, state_reason
                FROM step_up_confirmations WHERE confirmation_id = ?
                """,
                [confirmation_id],
            ).fetchone()
            if row is None:
                return None
            state = str(row[11])
            exp = float(row[14])
            if state == "PENDING" and now > exp:
                con.execute(
                    "UPDATE step_up_confirmations SET state = 'EXPIRED', updated_at = ?, state_reason = 'ttl_elapsed' WHERE confirmation_id = ? AND state = 'PENDING'",
                    [now, confirmation_id],
                )
                state = "EXPIRED"
        return {
            "confirmation_id": str(row[0]),
            "session_id": str(row[1]),
            "canonical_action": str(row[2]),
            "tool_name": str(row[3]),
            "sensitivity": str(row[4]),
            "human_summary": str(row[5]),
            "structured_fields": json.loads(str(row[6])),
            "arguments_hash": str(row[7]),
            "challenge_nonce": str(row[8]),
            "approval_phrase": str(row[9]),
            "required_terms": json.loads(str(row[10])),
            "state": state,
            "issued_token_id": str(row[12]) if row[12] is not None else None,
            "created_at": float(row[13]),
            "expires_at": exp,
            "updated_at": float(row[15]),
            "state_reason": str(row[16]) if row[16] is not None else None,
        }

    def transition_confirmation(
        self,
        confirmation_id: str,
        *,
        expected_states: tuple[str, ...],
        new_state: str,
        token_id: str | None = None,
        reason: str | None = None,
    ) -> tuple[bool, str]:
        now = time.time()
        with self._lock, self._conn() as con:
            try:
                con.execute("BEGIN TRANSACTION")
                row = con.execute(
                    "SELECT state, expires_at FROM step_up_confirmations WHERE confirmation_id = ?",
                    [confirmation_id],
                ).fetchone()
                if row is None:
                    con.execute("ROLLBACK")
                    return False, "CONFIRMATION_NOT_FOUND"
                cur_state, exp = str(row[0]), float(row[1])
                if cur_state == "PENDING" and now > exp and new_state != "EXPIRED":
                    con.execute(
                        "UPDATE step_up_confirmations SET state = 'EXPIRED', updated_at = ?, state_reason = 'ttl_elapsed' WHERE confirmation_id = ?",
                        [now, confirmation_id],
                    )
                    con.execute("COMMIT")
                    return False, "CONFIRMATION_EXPIRED"
                if cur_state not in expected_states:
                    con.execute("ROLLBACK")
                    return False, f"INVALID_STATE:{cur_state}"
                con.execute(
                    """
                    UPDATE step_up_confirmations
                    SET state = ?,
                        issued_token_id = COALESCE(?, issued_token_id),
                        updated_at = ?,
                        state_reason = ?
                    WHERE confirmation_id = ?
                    """,
                    [new_state, token_id, now, reason or new_state.lower(), confirmation_id],
                )
                con.execute("COMMIT")
                return True, new_state
            except duckdb.Error as db_exc:
                logger.warning("Confirmation transition error (fail-closed): %s", db_exc)
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logger.debug("Confirmation rollback skipped: %s", rb_exc)
                return False, "CONFIRMATION_STORE_ERROR"

    def revoke_session_confirmations(self, session_id: str, reason: str = "session_trust_degraded") -> int:
        now = time.time()
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT COUNT(*) FROM step_up_confirmations WHERE session_id = ? AND state = 'PENDING'",
                [session_id],
            ).fetchone()
            cnt = int(row[0]) if row else 0
            if cnt > 0:
                con.execute(
                    """
                    UPDATE step_up_confirmations
                    SET state = 'REVOKED', updated_at = ?, state_reason = ?
                    WHERE session_id = ? AND state = 'PENDING'
                    """,
                    [now, reason, session_id],
                )
            return cnt

    def begin_execution(
        self,
        *,
        envelope_id: str,
        idempotency_key: str,
        token_id: str,
        confirmation_id: str | None,
        canonical_action: str,
        arguments_hash: str,
    ) -> tuple[bool, str]:
        """Record EXECUTION_STARTED BEFORE external side effect; block blind retries on unknown/started/done (VS-47)."""
        now = time.time()

        def _begin() -> tuple[bool, str]:
            with self._lock, self._conn() as con:
                con.execute("BEGIN TRANSACTION")
                try:
                    existing = con.execute(
                        "SELECT status FROM execution_outcomes WHERE envelope_id = ? OR idempotency_key = ?",
                        [envelope_id, idempotency_key],
                    ).fetchone()
                    if existing is not None:
                        st = str(existing[0])
                        con.execute("ROLLBACK")
                        return False, f"IDEMPOTENCY_BLOCKED:{st}"
                    con.execute(
                        """
                        INSERT INTO execution_outcomes
                        (envelope_id, idempotency_key, token_id, confirmation_id, canonical_action, arguments_hash, status, output_sha256, external_ref, error_detail, started_at, updated_at)
                        VALUES (?, ?, ?, ?, ?, ?, 'EXECUTION_STARTED', NULL, NULL, NULL, ?, ?)
                        """,
                        [envelope_id, idempotency_key, token_id, confirmation_id, canonical_action, arguments_hash, now, now],
                    )
                    con.execute("COMMIT")
                    return True, "EXECUTION_STARTED"
                except duckdb.Error:
                    try:
                        con.execute("ROLLBACK")
                    except duckdb.Error as rb_exc:
                        logger.debug("begin_execution rollback skipped: %s", rb_exc)
                    raise

        return tuple(self._run_with_retry(_begin))  # type: ignore[return-value]

    def complete_execution(
        self,
        *,
        envelope_id: str,
        status: str,
        output_sha256: str | None = None,
        external_ref: str | None = None,
        error_detail: str | None = None,
    ) -> None:
        """Transition EXECUTION_STARTED -> EXECUTED | FAILED | OUTCOME_UNKNOWN (VS-47)."""
        now = time.time()

        def _update() -> None:
            with self._lock, self._conn() as con:
                con.execute(
                    """
                    UPDATE execution_outcomes
                    SET status = ?,
                        output_sha256 = COALESCE(?, output_sha256),
                        external_ref = COALESCE(?, external_ref),
                        error_detail = COALESCE(?, error_detail),
                        updated_at = ?
                    WHERE envelope_id = ?
                    """,
                    [status, output_sha256, external_ref, error_detail, now, envelope_id],
                )

        self._run_with_retry(_update)

    def reconcile_execution_outcome(
        self,
        envelope_id: str,
        *,
        resolved_status: str,
        external_ref: str | None = None,
        notes: str | None = None,
    ) -> dict[str, Any]:
        """Reconcile an OUTCOME_UNKNOWN / EXECUTION_STARTED record against an external system (VS-47)."""
        if resolved_status not in {"EXECUTED", "FAILED"}:
            raise ValueError("resolved_status must be 'EXECUTED' or 'FAILED'.")
        now = time.time()

        def _rec() -> None:
            with self._lock, self._conn() as con:
                row = con.execute(
                    "SELECT status FROM execution_outcomes WHERE envelope_id = ?",
                    [envelope_id],
                ).fetchone()
                if row is None:
                    raise KeyError(f"Unknown execution outcome for envelope_id '{envelope_id}'.")
                if str(row[0]) not in {"OUTCOME_UNKNOWN", "EXECUTION_STARTED"}:
                    raise ValueError(f"RECONCILIATION_NOT_ALLOWED_FROM_STATE:{row[0]}")
                con.execute(
                    """
                    UPDATE execution_outcomes
                    SET status = ?, external_ref = COALESCE(?, external_ref),
                        error_detail = COALESCE(?, error_detail), updated_at = ?
                    WHERE envelope_id = ?
                    """,
                    [resolved_status, external_ref, notes, now, envelope_id],
                )

        self._run_with_retry(_rec)
        out = self.get_execution_outcome(envelope_id)
        assert out is not None
        return out

    def record_execution_outcome(
        self,
        *,
        envelope_id: str,
        token_id: str,
        confirmation_id: str | None,
        canonical_action: str,
        arguments_hash: str,
        status: str,
        output_sha256: str | None = None,
    ) -> None:
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT OR REPLACE INTO execution_outcomes
                (envelope_id, idempotency_key, token_id, confirmation_id, canonical_action, arguments_hash, status, output_sha256, external_ref, error_detail, started_at, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, NULL, NULL, ?, ?)
                """,
                [envelope_id, envelope_id, token_id, confirmation_id, canonical_action, arguments_hash, status, output_sha256, now, now],
            )

    def get_execution_outcome(self, envelope_id: str) -> dict[str, Any] | None:
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT envelope_id, idempotency_key, token_id, confirmation_id, canonical_action,
                       arguments_hash, status, output_sha256, external_ref, error_detail, started_at, updated_at
                FROM execution_outcomes WHERE envelope_id = ?
                """,
                [envelope_id],
            ).fetchone()
        if row is None:
            return None
        return {
            "envelope_id": str(row[0]),
            "idempotency_key": str(row[1]),
            "token_id": str(row[2]),
            "confirmation_id": str(row[3]) if row[3] is not None else None,
            "canonical_action": str(row[4]),
            "arguments_hash": str(row[5]),
            "status": str(row[6]),
            "output_sha256": str(row[7]) if row[7] is not None else None,
            "external_ref": str(row[8]) if row[8] is not None else None,
            "error_detail": str(row[9]) if row[9] is not None else None,
            "started_at": float(row[10]),
            "executed_at": float(row[11]),
            "updated_at": float(row[11]),
        }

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
