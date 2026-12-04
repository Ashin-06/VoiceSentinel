"""Drop-In Framework Adapters: OpenAI Realtime, Pipecat Frames & LiveKit Tool Hooks (v5.5)."""

from __future__ import annotations

import inspect
import json
from collections.abc import Callable
from typing import Any

import numpy as np

from voicesentinel.integrations import VoiceSentinelMiddleware
from voicesentinel.models import (
    AuthorizedExecutionEnvelope,
    DecisionVerdict,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
)
from voicesentinel.policy.continuous_trust import ContinuousTrustEnforcer, TrustTier
from voicesentinel.policy.plan_firewall import MultiStepPlanFirewall


class OpenAIRealtimeSecurityAdapter:
    """Guards OpenAI Realtime `response.function_call_arguments.done` events via VoiceSentinelMiddleware."""

    def __init__(
        self,
        middleware: VoiceSentinelMiddleware,
        plan_firewall: MultiStepPlanFirewall | None = None,
    ) -> None:
        self.middleware = middleware
        self.plan_firewall = plan_firewall or MultiStepPlanFirewall(middleware.pipeline.guard)

    def handle_realtime_event(
        self,
        event: dict[str, Any],
        *,
        audio: np.ndarray,
        sr: int = 16000,
        session_id: str,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        override_turns: list[tuple[float, float, str]] | None = None,
    ) -> dict[str, Any]:
        """Inspect a Realtime tool-call event, gate execution fail-closed, or return step-up prompt."""
        ev_type = str(event.get("type", ""))
        if ev_type != "response.function_call_arguments.done":
            return {"type": "voicesentinel.ignored", "original_type": ev_type}

        call_id = str(event.get("call_id", ""))
        tool_name = str(event.get("name", ""))
        raw_args = event.get("arguments", "{}")
        args = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else dict(raw_args or {})
        req = ToolCallRequest(tool_name=tool_name, arguments=args)

        rep = self.middleware.evaluate_and_register(
            audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=[req],
            session_id=session_id,
            override_turns=override_turns,
        )
        dec = rep.tool_decisions[0]
        if dec.verdict == DecisionVerdict.ALLOW and dec.authorization_token is not None:
            spk_id = dec.authorization_token.speaker_id
            result = self.middleware.executor.execute(
                req,
                dec.authorization_token,
                session_id=session_id,
                speaker_id=spk_id,
            )
            return {
                "type": "conversation.item.create",
                "item": {
                    "type": "function_call_output",
                    "call_id": call_id,
                    "output": json.dumps({"status": "executed", "result": result}, default=str),
                },
            }

        if dec.verdict == DecisionVerdict.REQUIRE_CONFIRMATION and dec.confirmation_summary is not None:
            conf = dec.confirmation_summary
            return {
                "type": "voicesentinel.step_up_required",
                "call_id": call_id,
                "confirmation_id": conf.confirmation_id,
                "canonical_action": conf.canonical_action,
                "challenge_nonce": conf.challenge_nonce,
                "approval_phrase": conf.approval_phrase,
                "reasons": dec.reasons,
            }

        return {
            "type": "conversation.item.create",
            "item": {
                "type": "function_call_output",
                "call_id": call_id,
                "output": json.dumps({"status": "blocked", "reasons": dec.reasons}, default=str),
            },
        }


class PipecatFrameSecurityProcessor:
    """Inspects Pipecat-style transcription/tool frames with optional ContinuousTrustEnforcer."""

    def __init__(
        self,
        middleware: VoiceSentinelMiddleware,
        trust_enforcer: ContinuousTrustEnforcer | None = None,
    ) -> None:
        self.middleware = middleware
        self.trust_enforcer = trust_enforcer

    def process_frame(self, frame: dict[str, Any], *, session_id: str) -> dict[str, Any]:
        """Return {'action': 'forward' | 'drop' | 'require_step_up', ...} for an incoming frame."""
        ftype = str(frame.get("type", ""))
        audio = frame.get("audio")
        sr = int(frame.get("sr", 16000))
        channel = SourceChannel(str(frame.get("source_channel", "direct_mic")))
        now = frame.get("now")

        if audio is None:
            return {"action": "drop", "reason": "MISSING_AUDIO_FRAME_FOR_VERIFICATION"}

        if self.trust_enforcer is not None:
            attr = self.middleware.pipeline.registry.identify(audio, sr)
            trust = self.trust_enforcer.evaluate_turn(
                session_id,
                audio=audio,
                sr=sr,
                speaker_id=attr.speaker_id,
                role=attr.role,
                channel=channel,
                is_live=bool(frame.get("is_live", True)),
                now=float(now) if now is not None else None,
            )
            if trust.tier == TrustTier.TRUST_REVOKED:
                return {
                    "action": "drop",
                    "reason": "CONTINUOUS_TRUST_REVOKED",
                    "trust": trust.model_dump(mode="json"),
                }
            if trust.tier == TrustTier.STEP_UP_REQUIRED and ftype == "tool_call":
                return {
                    "action": "require_step_up",
                    "reason": "CONTINUOUS_TRUST_DECAYED_BELOW_FLOOR",
                    "trust": trust.model_dump(mode="json"),
                }

        if ftype != "tool_call":
            return {"action": "forward", "frame": frame}

        req = ToolCallRequest(
            tool_name=str(frame.get("tool_name", "")),
            arguments=dict(frame.get("arguments", {})),
        )
        txt = frame.get("text")
        turns = [(0.0, max(len(audio) / sr, 0.5), str(txt))] if txt else None
        rep = self.middleware.evaluate_and_register(
            audio, sr=sr, source_channel=channel, proposed_tools=[req], session_id=session_id, override_turns=turns
        )
        dec = rep.tool_decisions[0]
        if dec.verdict == DecisionVerdict.ALLOW and dec.authorization_token is not None:
            return {"action": "forward", "token": dec.authorization_token, "decision": dec}
        if dec.verdict == DecisionVerdict.REQUIRE_CONFIRMATION:
            return {"action": "require_step_up", "decision": dec}
        return {"action": "drop", "reason": "; ".join(dec.reasons), "decision": dec}


class LiveKitAgentSecurityHook:
    """Wraps LiveKit-style Python `@function_tool` handlers behind AuthorizedExecutionEnvelope checks."""

    def __init__(self, middleware: VoiceSentinelMiddleware) -> None:
        self.middleware = middleware

    def wrap_tool(self, tool_name: str, handler: Callable[..., Any]) -> Callable[..., Any]:
        """Register handler and return a strict wrapper expecting an AuthorizedExecutionEnvelope."""
        self.middleware.executor.register_handler(tool_name, handler)

        def _guarded(*, envelope: AuthorizedExecutionEnvelope, idempotency_key: str | None = None) -> Any:
            if not isinstance(envelope, AuthorizedExecutionEnvelope):
                raise PermissionError("LIVEKIT_HOOK_REQUIRES_AUTHORIZED_ENVELOPE")
            canon, _, _ = self.middleware.pipeline.guard.tool_registry.resolve(tool_name)
            if envelope.canonical_action != canon:
                raise PermissionError(
                    f"LIVEKIT_TOOL_ACTION_MISMATCH: expected '{canon}', got '{envelope.canonical_action}'."
                )
            return self.middleware.executor.execute_envelope(envelope, idempotency_key=idempotency_key)

        _guarded.__name__ = getattr(handler, "__name__", tool_name)
        _guarded.__signature__ = inspect.signature(_guarded)  # type: ignore[attr-defined]
        return _guarded


_ = SpeakerRole
