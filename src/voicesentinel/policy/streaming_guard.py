"""Streaming Partial-Transcript Authorization State Machine.

Prevents interrupted or partial utterances from prematurely authorizing tool execution
before negation or mid-utterance self-corrections finish arriving.
"""

from __future__ import annotations

from typing import Any

from voicesentinel.semantic.intent import analyze_intent


class StreamingAuthorizationStateMachine:
    """Stateful turn finalizer ensuring partial transcripts never prematurely trigger execution."""

    def __init__(self, target_action: str | None = None) -> None:
        self.target_action = target_action.lower() if target_action else None
        self.state: str = "idle"
        self.last_seq: int = -1
        self.history: list[dict[str, Any]] = []

    def ingest_partial(self, seq: int, text: str, is_final: bool = False) -> dict[str, Any]:
        """Process a partial or final ASR hypothesis and return updated authorization state."""
        if seq <= self.last_seq:
            return {
                "seq": seq,
                "state": self.state,
                "can_execute": self.state == "authorized",
                "reason": "STALE_SEQUENCE_IGNORED",
            }
        self.last_seq = seq
        intent = analyze_intent([text])

        if not is_final:
            # Never allow execution on non-final partial transcripts
            if self.target_action and self.target_action in intent.prohibited_actions:
                self.state = "prohibited"
            elif intent.self_correction_applied:
                self.state = "revoked_by_correction"
            else:
                self.state = "pending_finalization"
            rec = {
                "seq": seq,
                "is_final": False,
                "state": self.state,
                "can_execute": False,
                "allowed_actions": intent.allowed_actions,
                "prohibited_actions": intent.prohibited_actions,
            }
            self.history.append(rec)
            return rec

        # Finalized utterance check
        if intent.self_correction_applied and (
            not self.target_action or self.target_action in intent.prohibited_actions or self.target_action not in intent.allowed_actions
        ):
            self.state = "revoked_by_correction"
            can_exec = False
            reason = "ACTION_CANCELLED_OR_SUPERSEDED_BY_CORRECTION"
        elif self.target_action and self.target_action in intent.prohibited_actions:
            self.state = "prohibited"
            can_exec = False
            reason = f"TARGET_ACTION_PROHIBITED:{self.target_action}"
        elif self.target_action and self.target_action not in intent.allowed_actions:
            self.state = "pending_finalization"
            can_exec = False
            reason = f"TARGET_ACTION_NOT_AUTHORIZED:{self.target_action}"
        elif not intent.allowed_actions:
            self.state = "pending_finalization"
            can_exec = False
            reason = "NO_POSITIVE_ACTION_IN_FINAL_TURN"
        else:
            self.state = "authorized"
            can_exec = True
            reason = "FINALIZED_POSITIVE_AUTHORIZATION"

        rec = {
            "seq": seq,
            "is_final": True,
            "state": self.state,
            "can_execute": can_exec,
            "reason": reason,
            "allowed_actions": intent.allowed_actions,
            "prohibited_actions": intent.prohibited_actions,
        }
        self.history.append(rec)
        return rec
