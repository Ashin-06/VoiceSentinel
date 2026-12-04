"""Voice Session Trust Continuity Tracker (detects mid-session speaker, channel, or liveness shifts)."""

from __future__ import annotations

import threading
from dataclasses import dataclass

from voicesentinel.models import SourceChannel, SpeakerRole


@dataclass
class _TurnSnapshot:
    speaker_id: str
    role: SpeakerRole
    channel: SourceChannel
    is_live: bool


class VoiceSessionTrustTracker:
    """Monitors speaker identity, source channel, and acoustic liveness continuity across turns."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._history: dict[str, list[_TurnSnapshot]] = {}

    def observe_turn(
        self,
        session_id: str,
        speaker_id: str,
        role: SpeakerRole,
        channel: SourceChannel,
        is_live: bool,
    ) -> list[str]:
        alerts: list[str] = []
        snap = _TurnSnapshot(speaker_id=speaker_id, role=role, channel=channel, is_live=is_live)
        with self._lock:
            turns = self._history.setdefault(session_id, [])
            if turns:
                prev = turns[-1]
                prior_speakers = {t.speaker_id for t in turns}
                if speaker_id != prev.speaker_id:
                    alerts.append("SESSION_SPEAKER_SWITCH_DETECTED")
                if speaker_id not in prior_speakers:
                    alerts.append("NEW_PARTICIPANT_BEFORE_ACTION")
                if channel != prev.channel:
                    alerts.append("SESSION_CHANNEL_SWITCH_DETECTED")
                if prev.is_live and not is_live:
                    alerts.append("SESSION_LIVENESS_DEGRADED")
            turns.append(snap)
        return alerts
