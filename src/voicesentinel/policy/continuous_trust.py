"""Continuous Speaker Trust Decay & Automatic Step-Up Revocation Enforcer (v5.6).

Upgrades v5.5 with:
- Persistent DuckDB storage (`continuous_trust_sessions`) & multi-worker retry/optimistic locking (`VS-49`)
- Configurable session TTL expiry (`session_ttl_s`) & policy version tracking
- Verified cryptographic proof requirement (`AuthorizedExecutionEnvelope`) for `reauthenticate_owner` (`VS-50`)
"""

from __future__ import annotations

import logging
import math
import random
import threading
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
from pydantic import BaseModel, Field

from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.acoustic.speaker import cosine_similarity, extract_speaker_embedding
from voicesentinel.models import (
    AuthorizedExecutionEnvelope,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
)
from voicesentinel.policy.engine import VoiceActionGuard
from voicesentinel.policy.token_store import TokenLifecycleStore

logger = logging.getLogger(__name__)


class TrustTier(str, Enum):
    TRUSTED_OWNER = "trusted_owner"
    STEP_UP_REQUIRED = "step_up_required"
    TRUST_REVOKED = "trust_revoked"


class TurnTrustAssessment(BaseModel):
    """Per-turn continuous biometric, liveness & idle-decay trust score."""

    session_id: str
    turn_index: int
    trust_score: float = Field(ge=0.0, le=1.0)
    tier: TrustTier
    idle_decay_factor: float = Field(ge=0.0, le=1.0)
    embedding_similarity: float = Field(ge=-1.0, le=1.0)
    penalties: list[str] = Field(default_factory=list)
    revoked_confirmations: int = 0
    durable: bool = False
    policy_version: str = "v5.6"
    session_version: int = 1


class ContinuousTrustEnforcer:
    """Persistent, multi-worker-safe continuous speaker trust & automatic revocation enforcer."""

    def __init__(
        self,
        token_store: TokenLifecycleStore | None = None,
        *,
        db_path: str | Path | None = None,
        half_life_s: float = 180.0,
        drift_threshold: float = 0.85,
        step_up_floor: float = 0.72,
        revoke_floor: float = 0.45,
        session_ttl_s: float = 900.0,
        policy_version: str = "v5.6",
    ) -> None:
        self.token_store = token_store
        if db_path is not None:
            resolved_path = str(db_path)
        elif token_store is not None and not token_store._is_memory:
            resolved_path = str(Path(token_store.db_path).with_name("continuous_trust.duckdb"))
        else:
            resolved_path = ":memory:"

        self.db_path = resolved_path
        self._is_memory = self.db_path == ":memory:"
        self.half_life_s = max(float(half_life_s), 1.0)
        self.drift_threshold = float(drift_threshold)
        self.step_up_floor = float(step_up_floor)
        self.revoke_floor = float(revoke_floor)
        self.session_ttl_s = max(float(session_ttl_s), 1.0)
        self.policy_version = policy_version
        self._lock = threading.Lock()

        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @property
    def is_durable(self) -> bool:
        return not self._is_memory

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
                transient = any(
                    tok in msg for tok in ("lock", "conflict", "busy", "cannot open file", "io error")
                )
                if not transient or attempt + 1 >= max_retries:
                    raise
                time.sleep(base_delay_s * (2 ** min(attempt, 4)) + random.uniform(0.0, 0.015))
        return op()

    def _init_schema(self) -> None:
        def _create() -> None:
            with self._lock, self._conn() as con:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS continuous_trust_sessions (
                        session_id VARCHAR PRIMARY KEY,
                        baseline_speaker_id VARCHAR NOT NULL,
                        baseline_embedding_blob BLOB NOT NULL,
                        channel VARCHAR NOT NULL,
                        last_ts DOUBLE NOT NULL,
                        expires_at DOUBLE NOT NULL,
                        trust_score DOUBLE NOT NULL,
                        tier VARCHAR NOT NULL,
                        turn_index INTEGER NOT NULL,
                        policy_version VARCHAR NOT NULL,
                        session_version INTEGER NOT NULL
                    )
                    """
                )

        self._run_with_retry(_create)

    def get_session_state(self, session_id: str) -> dict[str, Any] | None:
        """Inspect persisted continuous trust state for a session."""

        def _get() -> dict[str, Any] | None:
            with self._lock, self._conn() as con:
                row = con.execute(
                    """
                    SELECT session_id, baseline_speaker_id, baseline_embedding_blob, channel,
                           last_ts, expires_at, trust_score, tier, turn_index, policy_version, session_version
                    FROM continuous_trust_sessions
                    WHERE session_id = ?
                    """,
                    [session_id],
                ).fetchone()
                if row is None:
                    return None
                return {
                    "session_id": str(row[0]),
                    "baseline_speaker_id": str(row[1]),
                    "baseline_emb": np.frombuffer(bytes(row[2]), dtype=np.float32).copy(),
                    "channel": SourceChannel(str(row[3])),
                    "last_ts": float(row[4]),
                    "expires_at": float(row[5]),
                    "trust_score": float(row[6]),
                    "tier": TrustTier(str(row[7])),
                    "turn_index": int(row[8]),
                    "policy_version": str(row[9]),
                    "session_version": int(row[10]),
                }

        return self._run_with_retry(_get)

    def evaluate_turn(
        self,
        session_id: str,
        *,
        audio: np.ndarray,
        sr: int = 16000,
        speaker_id: str,
        role: SpeakerRole,
        channel: SourceChannel,
        is_live: bool,
        now: float | None = None,
    ) -> TurnTrustAssessment:
        ts = float(now if now is not None else time.time())
        emb = np.asarray(extract_speaker_embedding(audio, sr), dtype=np.float32)

        def _tx() -> TurnTrustAssessment:
            penalties: list[str] = []
            with self._lock, self._conn() as con:
                con.execute("BEGIN TRANSACTION")
                try:
                    row = con.execute(
                        """
                        SELECT baseline_speaker_id, baseline_embedding_blob, channel, last_ts,
                               expires_at, trust_score, tier, turn_index, policy_version, session_version
                        FROM continuous_trust_sessions
                        WHERE session_id = ?
                        """,
                        [session_id],
                    ).fetchone()

                    if row is None:
                        if role != SpeakerRole.OWNER or not is_live:
                            score = 0.25 if role != SpeakerRole.OWNER else 0.40
                            if role != SpeakerRole.OWNER:
                                penalties.append("NON_OWNER_INITIAL_TURN")
                            if not is_live:
                                penalties.append("INITIAL_LIVENESS_FAILED")
                            tier = TrustTier.TRUST_REVOKED
                        else:
                            score = 1.0
                            tier = TrustTier.TRUSTED_OWNER

                        con.execute(
                            """
                            INSERT INTO continuous_trust_sessions
                            (session_id, baseline_speaker_id, baseline_embedding_blob, channel,
                             last_ts, expires_at, trust_score, tier, turn_index, policy_version, session_version)
                            VALUES (?, ?, ?, ?, ?, ?, ?, ?, 1, ?, 1)
                            """,
                            [
                                session_id,
                                speaker_id,
                                emb.tobytes(),
                                channel.value,
                                ts,
                                ts + self.session_ttl_s,
                                score,
                                tier.value,
                                self.policy_version,
                            ],
                        )
                        con.execute("COMMIT")
                        revoked = (
                            self.token_store.revoke_session_confirmations(
                                session_id, reason="continuous_trust_revoked"
                            )
                            if tier == TrustTier.TRUST_REVOKED and self.token_store is not None
                            else 0
                        )
                        return TurnTrustAssessment(
                            session_id=session_id,
                            turn_index=1,
                            trust_score=round(score, 4),
                            tier=tier,
                            idle_decay_factor=1.0,
                            embedding_similarity=1.0,
                            penalties=penalties,
                            revoked_confirmations=revoked,
                            durable=self.is_durable,
                            policy_version=self.policy_version,
                            session_version=1,
                        )

                    base_spk = str(row[0])
                    base_emb = np.frombuffer(bytes(row[1]), dtype=np.float32).copy()
                    base_chan = SourceChannel(str(row[2]))
                    last_ts = float(row[3])
                    expires_at = float(row[4])
                    prev_score = float(row[5])
                    turn_idx = int(row[7]) + 1
                    sess_ver = int(row[9])

                    if ts > expires_at:
                        penalties.append("SESSION_TRUST_TTL_EXPIRED")
                        score = 0.0
                        decay = 0.0
                        sim = cosine_similarity(emb, base_emb)
                        tier = TrustTier.TRUST_REVOKED
                        new_base_emb = base_emb
                    else:
                        dt = max(0.0, ts - last_ts)
                        decay = math.exp(-math.log(2.0) * dt / self.half_life_s)
                        score = prev_score * decay
                        sim = cosine_similarity(emb, base_emb)

                        if role != SpeakerRole.OWNER:
                            score = min(score, 0.25)
                            penalties.append(f"NON_OWNER_ROLE:{role.value}")
                        if speaker_id != base_spk:
                            score -= 0.55
                            penalties.append(f"SPEAKER_SWITCH:{base_spk}->{speaker_id}")
                        if sim < self.drift_threshold:
                            score -= 0.30
                            penalties.append(f"ACOUSTIC_DRIFT:{sim:.3f}<{self.drift_threshold:.2f}")
                        if channel != base_chan:
                            score -= 0.35
                            penalties.append(f"CHANNEL_SWITCH:{base_chan.value}->{channel.value}")
                        if not is_live:
                            score -= 0.50
                            penalties.append("LIVENESS_FAILED")

                        score = max(0.0, min(1.0, score))
                        if score < self.revoke_floor or role != SpeakerRole.OWNER:
                            tier = TrustTier.TRUST_REVOKED
                            new_base_emb = base_emb
                        elif score < self.step_up_floor:
                            tier = TrustTier.STEP_UP_REQUIRED
                            new_base_emb = base_emb
                        else:
                            tier = TrustTier.TRUSTED_OWNER
                            if not penalties:
                                blended = (0.85 * base_emb + 0.15 * emb).astype(np.float32)
                                norm = float(np.linalg.norm(blended))
                                new_base_emb = (blended / norm).astype(np.float32) if norm > 1e-8 else base_emb
                            else:
                                new_base_emb = base_emb

                    new_ver = sess_ver + 1
                    res_cur = con.execute(
                        """
                        UPDATE continuous_trust_sessions
                        SET baseline_embedding_blob = ?,
                            last_ts = ?,
                            expires_at = ?,
                            trust_score = ?,
                            tier = ?,
                            turn_index = ?,
                            policy_version = ?,
                            session_version = ?
                        WHERE session_id = ? AND session_version = ?
                        RETURNING session_version
                        """,
                        [
                            new_base_emb.tobytes(),
                            ts,
                            ts + self.session_ttl_s if tier == TrustTier.TRUSTED_OWNER else expires_at,
                            score,
                            tier.value,
                            turn_idx,
                            self.policy_version,
                            new_ver,
                            session_id,
                            sess_ver,
                        ],
                    )
                    if res_cur.fetchone() is None:
                        raise duckdb.TransactionException("CONTINUOUS_TRUST_CONCURRENT_VERSION_CONFLICT")
                    con.execute("COMMIT")
                except duckdb.Error:
                    try:
                        con.execute("ROLLBACK")
                    except duckdb.Error as rb_exc:
                        logger.debug("continuous_trust rollback skipped: %s", rb_exc)
                    raise

            revoked = 0
            if tier == TrustTier.TRUST_REVOKED and self.token_store is not None:
                revoked = self.token_store.revoke_session_confirmations(
                    session_id, reason="continuous_trust_revoked"
                )

            return TurnTrustAssessment(
                session_id=session_id,
                turn_index=turn_idx,
                trust_score=round(score, 4),
                tier=tier,
                idle_decay_factor=round(decay, 4),
                embedding_similarity=round(sim, 4),
                penalties=penalties,
                revoked_confirmations=revoked,
                durable=self.is_durable,
                policy_version=self.policy_version,
                session_version=new_ver,
            )

        return self._run_with_retry(_tx)

    def _reset_session_trust_internal(
        self,
        *,
        session_id: str,
        speaker_id: str,
        emb: np.ndarray,
        channel: SourceChannel,
        ts: float,
    ) -> float:
        """Private state-reset helper invoked only after cryptographic proof verification."""

        def _up() -> None:
            with self._lock, self._conn() as con:
                row = con.execute(
                    "SELECT turn_index, session_version FROM continuous_trust_sessions WHERE session_id = ?",
                    [session_id],
                ).fetchone()
                if row is None:
                    con.execute(
                        """
                        INSERT INTO continuous_trust_sessions
                        (session_id, baseline_speaker_id, baseline_embedding_blob, channel,
                         last_ts, expires_at, trust_score, tier, turn_index, policy_version, session_version)
                        VALUES (?, ?, ?, ?, ?, ?, 1.0, ?, 1, ?, 1)
                        """,
                        [
                            session_id,
                            speaker_id,
                            emb.astype(np.float32).tobytes(),
                            channel.value,
                            ts,
                            ts + self.session_ttl_s,
                            TrustTier.TRUSTED_OWNER.value,
                            self.policy_version,
                        ],
                    )
                else:
                    con.execute(
                        """
                        UPDATE continuous_trust_sessions
                        SET baseline_speaker_id = ?,
                            baseline_embedding_blob = ?,
                            channel = ?,
                            last_ts = ?,
                            expires_at = ?,
                            trust_score = 1.0,
                            tier = ?,
                            policy_version = ?,
                            session_version = ?
                        WHERE session_id = ?
                        """,
                        [
                            speaker_id,
                            emb.astype(np.float32).tobytes(),
                            channel.value,
                            ts,
                            ts + self.session_ttl_s,
                            TrustTier.TRUSTED_OWNER.value,
                            self.policy_version,
                            int(row[1]) + 1,
                            session_id,
                        ],
                    )

        self._run_with_retry(_up)
        return 1.0

    def reauthenticate_owner(
        self,
        session_id: str,
        audio: np.ndarray,
        sr: int = 16000,
        *,
        envelope: AuthorizedExecutionEnvelope,
        action_guard: VoiceActionGuard,
        speaker_id: str | None = None,
        channel: SourceChannel = SourceChannel.DIRECT_MIC,
        now: float | None = None,
    ) -> float:
        """Restore session trust ONLY after verifying a signed, unexpired owner step-up envelope (VS-50)."""
        if not isinstance(envelope, AuthorizedExecutionEnvelope):
            raise PermissionError("REAUTH_REQUIRES_AUTHORIZED_ENVELOPE")
        if not action_guard.verify_envelope(envelope):
            raise PermissionError("REAUTH_ENVELOPE_SIGNATURE_INVALID")
        if envelope.session_id != session_id:
            raise PermissionError("REAUTH_ENVELOPE_SESSION_MISMATCH")
        if not envelope.confirmation_id:
            raise PermissionError("REAUTH_ENVELOPE_MISSING_CONFIRMATION_PROOF")

        real_now = time.time()
        ts = float(now if now is not None else real_now)
        if real_now > envelope.expires_at or ts > envelope.expires_at:
            raise PermissionError("REAUTH_ENVELOPE_EXPIRED")
        if speaker_id is not None and envelope.speaker_id != speaker_id:
            raise PermissionError("REAUTH_SPEAKER_MISMATCH")

        if self.token_store is not None:
            conf_row = self.token_store.get_confirmation(envelope.confirmation_id)
            if conf_row is None or conf_row.get("session_id") != session_id:
                raise PermissionError("REAUTH_CONFIRMATION_NOT_FOUND_FOR_SESSION")
            if conf_row.get("state") in {"REVOKED", "EXPIRED", "PENDING"}:
                raise PermissionError(f"REAUTH_CONFIRMATION_INVALID_STATE:{conf_row.get('state')}")

        tok_res = action_guard.verify_token_detailed(
            envelope.token,
            ToolCallRequest(tool_name=envelope.canonical_action, arguments=dict(envelope.arguments)),
            expected_session_id=session_id,
            expected_speaker_id=envelope.speaker_id,
            consume_once=False,
        )
        if not tok_res.valid and tok_res.reason != "TOKEN_ALREADY_CONSUMED":
            raise PermissionError(f"REAUTH_TOKEN_PROOF_INVALID:{tok_res.reason}")

        liveness = assess_liveness(audio, sr)
        if not liveness.is_live:
            raise PermissionError(f"REAUTH_AUDIO_NOT_LIVE:{liveness.status}")

        emb = np.asarray(extract_speaker_embedding(audio, sr), dtype=np.float32)
        return self._reset_session_trust_internal(
            session_id=session_id,
            speaker_id=speaker_id or envelope.speaker_id,
            emb=emb,
            channel=channel,
            ts=ts,
        )
