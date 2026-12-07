"""Agent-to-Agent Vishing & Challenge-Response Protocol (DuckDB atomic, attested playback & response onset)."""

from __future__ import annotations

import hashlib
import hmac
import logging
import os
import re
import secrets
import threading
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import duckdb
import numpy as np

from voicesentinel._ct import ct_eq
from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.models import (
    PublicVishingChallenge,
    VishingChallenge,
    VishingVerificationResult,
)

_WORD_POOL = [
    "amber", "cobalt", "delta", "falcon", "granite", "harbor",
    "indigo", "jasper", "kestrel", "lantern", "meadow", "obsidian",
    "quartz", "rivet", "saffron", "timber", "velvet", "zenith",
]


class VishingChallengeGuard:
    """Atomic DuckDB-backed one-time challenge-response + attested telephony timing guard (VS-32/33)."""

    def __init__(
        self,
        hmac_secret: str | None = None,
        ttl_seconds: float = 45.0,
        max_human_latency_ms: float = 3500.0,
        db_path: str | Path = ":memory:",
    ) -> None:
        env_sec = os.environ.get("VOICESENTINEL_VISHING_SECRET")
        self._secret = (hmac_secret or env_sec or secrets.token_hex(32)).encode("utf-8")
        self.ttl_seconds = ttl_seconds
        self.max_human_latency_ms = max_human_latency_ms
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
                CREATE TABLE IF NOT EXISTS vishing_challenges (
                    challenge_id VARCHAR PRIMARY KEY,
                    session_id VARCHAR NOT NULL,
                    payload_json VARCHAR NOT NULL,
                    issued_at DOUBLE NOT NULL,
                    media_stream_id VARCHAR,
                    playback_completed_at DOUBLE,
                    playback_attested_by VARCHAR,
                    response_started_at DOUBLE,
                    response_attested_by VARCHAR,
                    expires_at DOUBLE NOT NULL,
                    consumed BOOLEAN NOT NULL DEFAULT FALSE,
                    consumed_at DOUBLE
                )
                """
            )

    def _sign(
        self, challenge_id: str, session_id: str, expected_tokens: list[str], expires_at: float
    ) -> str:
        payload = f"{challenge_id}|{session_id}|{' '.join(expected_tokens)}|{expires_at:.3f}".encode()
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def to_public(self, challenge: VishingChallenge) -> PublicVishingChallenge:
        return PublicVishingChallenge(
            challenge_id=challenge.challenge_id,
            session_id=challenge.session_id,
            base_phrase=challenge.base_phrase,
            digits=challenge.digits,
            twist_instruction=challenge.twist_instruction,
            expires_at=challenge.expires_at,
        )

    def issue_challenge(self, session_id: str = "call-1", twist_mode: str | None = None) -> VishingChallenge:
        cid = f"vc-{uuid.uuid4().hex[:10]}"
        words = [secrets.choice(_WORD_POOL) for _ in range(3)]
        digits = "".join(str(secrets.randbelow(9) + 1) for _ in range(4))
        mode = twist_mode or secrets.choice(["repeat_second_twice", "reverse_digits"])

        if mode == "reverse_digits":
            twist = f"Say ONLY the words '{' '.join(words)}' followed by the digits '{digits}' in REVERSE order."
            expected = words + list(reversed(digits))
        else:
            twist = f"Say ONLY '{' '.join(words)} {digits}', repeating the second word TWICE."
            expected = [words[0], words[1], words[1], words[2], *list(digits)]

        now = round(time.time(), 3)
        exp = round(now + self.ttl_seconds, 3)
        sig = self._sign(cid, session_id, expected, exp)
        ch = VishingChallenge(
            challenge_id=cid,
            session_id=session_id,
            base_phrase=" ".join(words),
            digits=digits,
            twist_instruction=twist,
            expected_response_tokens=expected,
            issued_at=now,
            expires_at=exp,
            signature=sig,
        )
        payload = ch.model_dump_json()
        with self._lock, self._conn() as con:
            con.execute(
                """
                INSERT INTO vishing_challenges
                (challenge_id, session_id, payload_json, issued_at, media_stream_id, playback_completed_at, playback_attested_by, response_started_at, response_attested_by, expires_at, consumed, consumed_at)
                VALUES (?, ?, ?, ?, NULL, NULL, NULL, NULL, NULL, ?, FALSE, NULL)
                """,
                [cid, session_id, payload, now, exp],
            )
            con.execute("DELETE FROM vishing_challenges WHERE expires_at < ?", [now - 300.0])
        return ch

    def get_challenge(self, challenge_id: str) -> VishingChallenge | None:
        with self._lock, self._conn() as con:
            row = con.execute(
                """
                SELECT payload_json, media_stream_id, playback_completed_at, playback_attested_by, response_started_at, response_attested_by
                FROM vishing_challenges WHERE challenge_id = ?
                """,
                [challenge_id],
            ).fetchone()
        if row is None:
            return None
        ch = VishingChallenge.model_validate_json(row[0])
        return ch.model_copy(
            update={
                "media_stream_id": row[1],
                "playback_completed_at": row[2],
                "playback_attested_by": row[3],
                "response_started_at": row[4],
                "response_attested_by": row[5],
            }
        )

    def mark_playback_complete(
        self,
        challenge_id: str,
        completed_at: float | None = None,
        *,
        media_stream_id: str = "telephony-stream-1",
        attested_by: str = "telephony-gateway",
    ) -> float:
        """Record server-attested prompt playback completion bound to a media stream (VS-33)."""
        ts = float(completed_at if completed_at is not None else time.time())
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT media_stream_id FROM vishing_challenges WHERE challenge_id = ?",
                [challenge_id],
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown challenge_id: {challenge_id}")
            if row[0] is not None and str(row[0]) != media_stream_id:
                raise ValueError("MEDIA_STREAM_MISMATCH")
            con.execute(
                "UPDATE vishing_challenges SET media_stream_id = ?, playback_completed_at = ?, playback_attested_by = ? WHERE challenge_id = ?",
                [media_stream_id, ts, attested_by, challenge_id],
            )
        return ts

    def record_response_start(
        self,
        challenge_id: str,
        started_at: float | None = None,
        *,
        media_stream_id: str = "telephony-stream-1",
        attested_by: str = "telephony-gateway",
    ) -> float:
        """Record server-attested speech onset from trusted media ingestion (VS-32)."""
        ts = float(started_at if started_at is not None else time.time())
        with self._lock, self._conn() as con:
            row = con.execute(
                "SELECT media_stream_id FROM vishing_challenges WHERE challenge_id = ?",
                [challenge_id],
            ).fetchone()
            if row is None:
                raise KeyError(f"Unknown challenge_id: {challenge_id}")
            if row[0] is not None and str(row[0]) != media_stream_id:
                raise ValueError("MEDIA_STREAM_MISMATCH")
            con.execute(
                "UPDATE vishing_challenges SET media_stream_id = ?, response_started_at = ?, response_attested_by = ? WHERE challenge_id = ?",
                [media_stream_id, ts, attested_by, challenge_id],
            )
        return ts

    def purge_expired(self, now: float | None = None) -> int:
        cutoff = float(now if now is not None else time.time())
        with self._lock, self._conn() as con:
            n_row = con.execute("SELECT COUNT(*) FROM vishing_challenges WHERE expires_at < ?", [cutoff]).fetchone()
            count = int(n_row[0]) if n_row else 0
            con.execute("DELETE FROM vishing_challenges WHERE expires_at < ?", [cutoff])
        return count

    def _normalize_tokens(self, text: str) -> list[str]:
        raw_tokens = re.findall(r"[a-z]+|\d+", text.lower())
        out: list[str] = []
        for tok in raw_tokens:
            if tok.isdigit():
                out.extend(list(tok))
            else:
                out.append(tok)
        return out

    def _atomic_consume(self, challenge_id: str) -> tuple[bool, str, VishingChallenge | None]:
        now = time.time()
        with self._lock, self._conn() as con:
            con.execute("BEGIN TRANSACTION")
            try:
                row = con.execute(
                    """
                    SELECT payload_json, media_stream_id, playback_completed_at, playback_attested_by, response_started_at, response_attested_by, consumed
                    FROM vishing_challenges WHERE challenge_id = ?
                    """,
                    [challenge_id],
                ).fetchone()
                if row is None:
                    con.execute("ROLLBACK")
                    return False, "UNKNOWN_CHALLENGE", None
                if bool(row[6]):
                    con.execute("ROLLBACK")
                    return False, "CHALLENGE_ALREADY_CONSUMED", None
                con.execute(
                    "UPDATE vishing_challenges SET consumed = TRUE, consumed_at = ? WHERE challenge_id = ?",
                    [now, challenge_id],
                )
                con.execute("COMMIT")
                ch = VishingChallenge.model_validate_json(row[0]).model_copy(
                    update={
                        "media_stream_id": row[1],
                        "playback_completed_at": row[2],
                        "playback_attested_by": row[3],
                        "response_started_at": row[4],
                        "response_attested_by": row[5],
                    }
                )
                return True, "OK", ch
            except Exception:
                try:
                    con.execute("ROLLBACK")
                except duckdb.Error as rb_exc:
                    logging.getLogger(__name__).debug("Rollback skipped: %s", rb_exc)
                raise

    def verify_response(
        self,
        challenge: VishingChallenge,
        spoken_transcript: str,
        audio: np.ndarray,
        sr: int = 16000,
        response_latency_ms: float | None = None,
        require_issued_state: bool = True,
    ) -> VishingVerificationResult:
        stored_ch = challenge
        if require_issued_state:
            ok_consume, status, db_ch = self._atomic_consume(challenge.challenge_id)
            if not ok_consume:
                reason_msg = (
                    "UNKNOWN_CHALLENGE: challenge_id was not issued by this server."
                    if status == "UNKNOWN_CHALLENGE"
                    else "CHALLENGE_ALREADY_CONSUMED: replay attempt rejected."
                )
                return VishingVerificationResult(
                    challenge_id=challenge.challenge_id,
                    verdict="CHALLENGE_FAILED",
                    signature_valid=(status != "UNKNOWN_CHALLENGE"),
                    not_expired=False,
                    twist_compliant=False,
                    liveness_passed=False,
                    latency_ok=False,
                    liveness_score=0.0,
                    response_latency_ms=0.0,
                    latency_measurement_mode="rejected_pre_timing",
                    reasons=[reason_msg],
                )
            if db_ch is not None:
                stored_ch = db_ch

        # VS-32: Only enforce strict timing when BOTH attested playback completion & response onset exist
        if response_latency_ms is not None:
            eff_latency_ms = float(response_latency_ms)
            latency_mode = "caller_test_override"
            advisory_only = False
        elif stored_ch.playback_completed_at is not None and stored_ch.response_started_at is not None:
            eff_latency_ms = max(0.0, (stored_ch.response_started_at - stored_ch.playback_completed_at) * 1000.0)
            latency_mode = "trusted_playback_to_response_onset"
            advisory_only = False
        elif stored_ch.playback_completed_at is not None:
            eff_latency_ms = max(0.0, (time.time() - stored_ch.playback_completed_at) * 1000.0)
            latency_mode = "uncalibrated_includes_upload_and_asr"
            advisory_only = True
        else:
            eff_latency_ms = max(0.0, (time.time() - stored_ch.issued_at) * 1000.0)
            latency_mode = "issuance_fallback_uncalibrated"
            advisory_only = True

        expected_sig = self._sign(
            stored_ch.challenge_id,
            stored_ch.session_id,
            stored_ch.expected_response_tokens,
            stored_ch.expires_at,
        )
        sig_ok = ct_eq(expected_sig, stored_ch.signature)
        not_expired = time.time() <= stored_ch.expires_at

        actual_tokens = self._normalize_tokens(spoken_transcript)
        twist_ok = actual_tokens == stored_ch.expected_response_tokens

        live = assess_liveness(audio, sr)
        raw_latency_ok = eff_latency_ms <= self.max_human_latency_ms
        latency_ok = True if advisory_only else raw_latency_ok

        reasons: list[str] = []
        if not sig_ok:
            reasons.append("Invalid HMAC challenge signature.")
        if not not_expired:
            reasons.append("Challenge TTL expired.")
        if not twist_ok:
            reasons.append(
                f"Caller failed exact cognitive twist (expected {stored_ch.expected_response_tokens}, got {actual_tokens})."
            )
        if not live.is_live:
            reasons.append(
                f"Acoustic liveness failed (status={live.status}, score={live.liveness_score:.2f}, indicators={live.replay_indicators})."
            )
        if not raw_latency_ok:
            if advisory_only:
                reasons.append(
                    f"Advisory latency notice ({latency_mode}): {eff_latency_ms:.0f} ms (upload/ASR included without response onset)."
                )
            else:
                reasons.append(
                    f"Playback-to-response-onset latency ({eff_latency_ms:.0f} ms) exceeds threshold ({self.max_human_latency_ms:.0f} ms)."
                )

        if not sig_ok or not not_expired or not twist_ok:
            verdict = "CHALLENGE_FAILED"
        elif not live.is_live or (not latency_ok):
            verdict = "AI_CALLER_SUSPECTED"
        else:
            verdict = "CHALLENGE_PASSED_LIVE_SIGNALS"
            reasons.append(
                "Passed one-time challenge twist and acoustic liveness checks (timing is supporting evidence only)."
            )

        return VishingVerificationResult(
            challenge_id=stored_ch.challenge_id,
            verdict=verdict,
            signature_valid=sig_ok,
            not_expired=not_expired,
            twist_compliant=twist_ok,
            liveness_passed=live.is_live,
            latency_ok=latency_ok,
            liveness_score=live.liveness_score,
            response_latency_ms=round(eff_latency_ms, 1),
            latency_measurement_mode=latency_mode,
            latency_advisory_only=advisory_only,
            reasons=reasons,
        )

    def close(self) -> None:
        if self._mem_conn is not None:
            self._mem_conn.close()
            self._mem_conn = None
