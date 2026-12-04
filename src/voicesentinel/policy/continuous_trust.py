"""Continuous Speaker Trust Decay & Automatic Step-Up Revocation Enforcer (v5.5)."""

from __future__ import annotations

import math
import threading
import time
from enum import Enum

import numpy as np
from pydantic import BaseModel, Field

from voicesentinel.acoustic.speaker import cosine_similarity, extract_speaker_embedding
from voicesentinel.models import SourceChannel, SpeakerRole
from voicesentinel.policy.token_store import TokenLifecycleStore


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


class _SessionTrustState:
    def __init__(
        self,
        *,
        baseline_speaker_id: str,
        baseline_emb: np.ndarray,
        channel: SourceChannel,
        last_ts: float,
    ) -> None:
        self.baseline_speaker_id = baseline_speaker_id
        self.baseline_emb = baseline_emb
        self.channel = channel
        self.last_ts = last_ts
        self.trust_score = 1.0
        self.turn_index = 0


class ContinuousTrustEnforcer:
    """Continuously decays and re-scores speaker trust every turn, revoking stale confirmations on drift."""

    def __init__(
        self,
        token_store: TokenLifecycleStore | None = None,
        *,
        half_life_s: float = 180.0,
        drift_threshold: float = 0.85,
        step_up_floor: float = 0.72,
        revoke_floor: float = 0.45,
    ) -> None:
        self.token_store = token_store
        self.half_life_s = max(float(half_life_s), 1.0)
        self.drift_threshold = float(drift_threshold)
        self.step_up_floor = float(step_up_floor)
        self.revoke_floor = float(revoke_floor)
        self._lock = threading.Lock()
        self._sessions: dict[str, _SessionTrustState] = {}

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
        emb = extract_speaker_embedding(audio, sr)
        penalties: list[str] = []

        with self._lock:
            st = self._sessions.get(session_id)
            if st is None:
                if role != SpeakerRole.OWNER or not is_live:
                    score = 0.25 if role != SpeakerRole.OWNER else 0.40
                    if role != SpeakerRole.OWNER:
                        penalties.append("NON_OWNER_INITIAL_TURN")
                    if not is_live:
                        penalties.append("INITIAL_LIVENESS_FAILED")
                    tier = TrustTier.TRUST_REVOKED
                    st = _SessionTrustState(
                        baseline_speaker_id=speaker_id,
                        baseline_emb=emb,
                        channel=channel,
                        last_ts=ts,
                    )
                    st.trust_score = score
                    st.turn_index = 1
                    self._sessions[session_id] = st
                    revoked = (
                        self.token_store.revoke_session_confirmations(
                            session_id, reason="continuous_trust_revoked"
                        )
                        if self.token_store is not None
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
                    )

                st = _SessionTrustState(
                    baseline_speaker_id=speaker_id,
                    baseline_emb=emb,
                    channel=channel,
                    last_ts=ts,
                )
                st.turn_index = 1
                self._sessions[session_id] = st
                return TurnTrustAssessment(
                    session_id=session_id,
                    turn_index=1,
                    trust_score=1.0,
                    tier=TrustTier.TRUSTED_OWNER,
                    idle_decay_factor=1.0,
                    embedding_similarity=1.0,
                    penalties=[],
                    revoked_confirmations=0,
                )

            dt = max(0.0, ts - st.last_ts)
            decay = math.exp(-math.log(2.0) * dt / self.half_life_s)
            score = st.trust_score * decay
            sim = cosine_similarity(emb, st.baseline_emb)

            if role != SpeakerRole.OWNER:
                score = min(score, 0.25)
                penalties.append(f"NON_OWNER_ROLE:{role.value}")
            if speaker_id != st.baseline_speaker_id:
                score -= 0.55
                penalties.append(f"SPEAKER_SWITCH:{st.baseline_speaker_id}->{speaker_id}")
            if sim < self.drift_threshold:
                score -= 0.30
                penalties.append(f"ACOUSTIC_DRIFT:{sim:.3f}<{self.drift_threshold:.2f}")
            if channel != st.channel:
                score -= 0.35
                penalties.append(f"CHANNEL_SWITCH:{st.channel.value}->{channel.value}")
            if not is_live:
                score -= 0.50
                penalties.append("LIVENESS_FAILED")

            score = max(0.0, min(1.0, score))
            if score < self.revoke_floor or role != SpeakerRole.OWNER:
                tier = TrustTier.TRUST_REVOKED
            elif score < self.step_up_floor:
                tier = TrustTier.STEP_UP_REQUIRED
            else:
                tier = TrustTier.TRUSTED_OWNER
                # Gentle smooth EMA centroid update only on clean trusted owner turns
                if not penalties:
                    blended = 0.85 * st.baseline_emb + 0.15 * emb
                    n = float(np.linalg.norm(blended))
                    st.baseline_emb = blended / n if n > 1e-8 else st.baseline_emb

            st.last_ts = ts
            st.trust_score = score
            st.turn_index += 1
            turn_idx = st.turn_index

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
        )

    def reauthenticate_owner(
        self,
        session_id: str,
        audio: np.ndarray,
        sr: int = 16000,
        *,
        speaker_id: str | None = None,
        now: float | None = None,
    ) -> float:
        """Restore session trust score to 1.0 after verified step-up owner approval."""
        ts = float(now if now is not None else time.time())
        emb = extract_speaker_embedding(audio, sr)
        with self._lock:
            st = self._sessions.get(session_id)
            if st is None:
                st = _SessionTrustState(
                    baseline_speaker_id=speaker_id or "owner",
                    baseline_emb=emb,
                    channel=SourceChannel.DIRECT_MIC,
                    last_ts=ts,
                )
                self._sessions[session_id] = st
            else:
                if speaker_id:
                    st.baseline_speaker_id = speaker_id
                st.baseline_emb = emb
                st.last_ts = ts
                st.trust_score = 1.0
        return 1.0
