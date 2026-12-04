"""Drop-in developer middleware, OpenAI/LangGraph adapters & Step-Up Confirmation Flow."""

from __future__ import annotations

import hashlib
import hmac
import json
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

import numpy as np

from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.acoustic.speaker import SpeakerRegistry
from voicesentinel.models import (
    AnalysisReport,
    AuthorizationToken,
    DecisionVerdict,
    PolicyDecision,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
    TransactionConfirmation,
)
from voicesentinel.pipeline import VoiceSentinelPipeline
from voicesentinel.policy.engine import SecureToolExecutor, VoiceActionGuard


def _compute_args_hash(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode("utf-8")).hexdigest()


@dataclass
class PendingConfirmation:
    """Server-side pending transaction confirmation bound to session & arguments_hash."""

    confirmation: TransactionConfirmation
    session_id: str
    tool_name: str
    arguments: dict[str, Any]
    consumed: bool = False


class StepUpConfirmationFlow:
    """Closes the REQUIRE_CONFIRMATION -> live owner approval -> single-use token execution loop."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: dict[str, PendingConfirmation] = {}

    def register(
        self, decision: PolicyDecision, tool_call: ToolCallRequest, session_id: str
    ) -> TransactionConfirmation | None:
        """Store a pending confirmation when a policy decision returns REQUIRE_CONFIRMATION."""
        if decision.verdict != DecisionVerdict.REQUIRE_CONFIRMATION or decision.confirmation_summary is None:
            return None
        conf = decision.confirmation_summary
        with self._lock:
            self._pending[conf.confirmation_id] = PendingConfirmation(
                confirmation=conf,
                session_id=session_id,
                tool_name=tool_call.tool_name,
                arguments=dict(tool_call.arguments),
            )
        return conf

    def get_pending(self, confirmation_id: str) -> PendingConfirmation | None:
        """Inspect a pending confirmation without consuming it."""
        with self._lock:
            return self._pending.get(confirmation_id)

    def approve_confirmation(
        self,
        *,
        confirmation_id: str,
        approver_speaker_id: str,
        approver_audio: np.ndarray,
        sr: int,
        tool_call: ToolCallRequest,
        session_id: str,
        speaker_registry: SpeakerRegistry,
        action_guard: VoiceActionGuard,
        min_confidence: float = 0.55,
        require_live: bool = True,
        required_role: SpeakerRole = SpeakerRole.OWNER,
    ) -> AuthorizationToken:
        """Verify live owner audio + arguments_hash and mint a single-use AuthorizationToken."""
        with self._lock:
            pending = self._pending.get(confirmation_id)
            if pending is None:
                raise PermissionError(f"Unknown confirmation_id '{confirmation_id}'.")
            if pending.consumed:
                raise PermissionError(f"Confirmation '{confirmation_id}' has already been used.")
            if time.time() > pending.confirmation.expires_at:
                raise PermissionError(f"Confirmation '{confirmation_id}' has expired.")
            if pending.session_id != session_id:
                raise PermissionError("Confirmation session_id mismatch.")

            actual_hash = _compute_args_hash(tool_call.arguments)
            if not hmac.compare_digest(actual_hash, pending.confirmation.arguments_hash):
                raise PermissionError("Confirmation arguments_hash mismatch (TOCTOU modification rejected).")

            canon_action, _, _ = action_guard.tool_registry.resolve(tool_call.tool_name)
            if canon_action != pending.confirmation.canonical_action:
                raise PermissionError(
                    f"Confirmation canonical action mismatch ('{canon_action}' != '{pending.confirmation.canonical_action}')."
                )

            attr = speaker_registry.identify(approver_audio, sr)
            if attr.speaker_id != approver_speaker_id or attr.role != required_role:
                raise PermissionError(
                    f"Step-up approval rejected: expected {required_role.value} '{approver_speaker_id}', got {attr.role.value} '{attr.speaker_id}'."
                )
            if attr.confidence < min_confidence:
                raise PermissionError(
                    f"Step-up approval rejected: speaker confidence {attr.confidence:.2f} < {min_confidence:.2f}."
                )

            if require_live:
                liveness = assess_liveness(approver_audio, sr)
                if not liveness.is_live:
                    raise PermissionError(
                        f"Step-up approval rejected: non-live audio ({liveness.status}, score={liveness.liveness_score:.2f})."
                    )

            pending.consumed = True

        return action_guard.issue_confirmed_token(
            session_id=session_id,
            speaker_id=approver_speaker_id,
            tool_call=tool_call,
            confirmation=pending.confirmation,
        )


class VoiceSentinelMiddleware:
    """Drop-in middleware protecting Python callables & OpenAI/LangGraph tool calls."""

    def __init__(
        self,
        pipeline: VoiceSentinelPipeline | None = None,
        handlers: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.pipeline = pipeline or VoiceSentinelPipeline()
        self.executor = SecureToolExecutor(self.pipeline.guard, handlers=handlers)
        self.step_up = StepUpConfirmationFlow()

    def protect_tool(self, tool_name: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator registering a handler and enforcing single-use AuthorizationToken verification on every call."""

        def _decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            self.executor.register_handler(tool_name, fn)

            def _wrapped(
                arguments: dict[str, Any],
                *,
                token: AuthorizationToken,
                session_id: str,
                speaker_id: str,
            ) -> Any:
                req = ToolCallRequest(tool_name=tool_name, arguments=arguments)
                return self.executor.execute(req, token, session_id=session_id, speaker_id=speaker_id)

            _wrapped.__name__ = getattr(fn, "__name__", tool_name)
            _wrapped.__doc__ = getattr(fn, "__doc__", None)
            return _wrapped

        return _decorator

    def execute_openai_tool_call(
        self,
        tool_call_payload: dict[str, Any],
        *,
        token: AuthorizationToken,
        session_id: str,
        speaker_id: str,
    ) -> Any:
        """Execute an OpenAI / Anthropic / LangGraph tool-call dict under single-use token enforcement."""
        fn_block = tool_call_payload.get("function")
        if isinstance(fn_block, dict):
            name = fn_block.get("name")
            raw_args = fn_block.get("arguments", {})
        else:
            name = tool_call_payload.get("name") or tool_call_payload.get("tool_name")
            raw_args = tool_call_payload.get("arguments", tool_call_payload.get("input", {}))

        if not isinstance(name, str) or not name.strip():
            raise ValueError("Tool call payload missing tool/function name.")

        if isinstance(raw_args, str):
            parsed = json.loads(raw_args) if raw_args.strip() else {}
        else:
            parsed = raw_args
        if not isinstance(parsed, dict):
            raise TypeError("Tool call arguments must decode to a JSON object.")

        req = ToolCallRequest(tool_name=name, arguments=parsed)
        return self.executor.execute(req, token, session_id=session_id, speaker_id=speaker_id)

    def evaluate_and_register(
        self,
        audio: np.ndarray,
        *,
        sr: int = 16000,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        proposed_tools: list[ToolCallRequest] | None = None,
        session_id: str | None = None,
        language: str | None = None,
        override_turns: list[tuple[float, float, str]] | None = None,
    ) -> AnalysisReport:
        """Run session analysis and register any REQUIRE_CONFIRMATION decisions into StepUpConfirmationFlow."""
        report = self.pipeline.analyze_session(
            audio=audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=proposed_tools,
            session_id=session_id,
            language=language,
            override_turns=override_turns,
        )
        tools = proposed_tools or []
        for idx, decision in enumerate(report.tool_decisions):
            if decision.verdict == DecisionVerdict.REQUIRE_CONFIRMATION and idx < len(tools):
                self.step_up.register(decision, tools[idx], report.session_id)
        return report

    def approve_step_up(
        self,
        *,
        confirmation_id: str,
        approver_speaker_id: str,
        approver_audio: np.ndarray,
        sr: int,
        tool_call: ToolCallRequest,
        session_id: str,
        min_confidence: float = 0.55,
        require_live: bool = True,
        required_role: SpeakerRole = SpeakerRole.OWNER,
    ) -> AuthorizationToken:
        """Convenience wrapper approving a pending confirmation using pipeline's registry and guard."""
        return self.step_up.approve_confirmation(
            confirmation_id=confirmation_id,
            approver_speaker_id=approver_speaker_id,
            approver_audio=approver_audio,
            sr=sr,
            tool_call=tool_call,
            session_id=session_id,
            speaker_registry=self.pipeline.registry,
            action_guard=self.pipeline.guard,
            min_confidence=min_confidence,
            require_live=require_live,
            required_role=required_role,
        )
