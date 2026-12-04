"""Drop-in developer middleware, OpenAI/LangGraph adapters & durable Step-Up Confirmation Flow."""

from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections.abc import Callable
from pathlib import Path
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
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.engine import SecureToolExecutor, VoiceActionGuard
from voicesentinel.policy.memory_guard import ProvenanceMemoryGuard
from voicesentinel.policy.token_store import TokenLifecycleStore

_AFFIRMATIVE_VERBS = frozenset({"confirm", "confirmed", "approve", "approved", "authorize", "authorized"})
_NEGATION_RE = re.compile(
    r"\b(?:do\s+not|don't|dont|cancel|abort|reject|deny|stop|never|no|not)\b",
    re.IGNORECASE,
)


def _compute_args_hash(arguments: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(arguments, sort_keys=True, default=str).encode("utf-8")).hexdigest()


def _normalize_spoken_tokens(transcript: str) -> set[str]:
    collapsed = transcript.lower().replace(",", "")
    raw_words = re.findall(r"[a-z0-9@._\-]+", collapsed)
    tokens: set[str] = set()
    for w in raw_words:
        tokens.add(w)
        stripped = re.sub(r"[^a-z0-9]+", "", w)
        if stripped:
            tokens.add(stripped)
    return tokens


def verify_spoken_transaction_approval(
    transcript: str,
    *,
    required_terms: list[str],
    challenge_nonce: str,
) -> tuple[bool, list[str]]:
    """Verify explicit transaction-specific spoken confirmation & nonce (VS-35 / VS-39)."""
    reasons: list[str] = []
    if not transcript or not transcript.strip():
        return False, ["EMPTY_APPROVAL_TRANSCRIPT"]
    if _NEGATION_RE.search(transcript):
        reasons.append("NEGATION_OR_CANCELLATION_DETECTED")
    tokens = _normalize_spoken_tokens(transcript)
    if not (tokens & _AFFIRMATIVE_VERBS):
        reasons.append("MISSING_EXPLICIT_AFFIRMATIVE_VERB")

    nonce_norm = re.sub(r"[^a-z0-9]+", "", challenge_nonce.lower())
    nonce_parts = [p for p in re.findall(r"[a-z0-9]+", challenge_nonce.lower()) if p]
    if nonce_norm and nonce_norm not in tokens and not all(p in tokens for p in nonce_parts):
        reasons.append("MISSING_CHALLENGE_NONCE")

    missing_terms = [t for t in required_terms if t not in tokens]
    if missing_terms:
        reasons.append(f"MISSING_TRANSACTION_TERMS:{','.join(missing_terms)}")
    return (len(reasons) == 0), reasons


def issue_oob_receipt(
    confirmation: TransactionConfirmation,
    *,
    session_id: str,
    speaker_id: str,
    oob_secret: str,
) -> str:
    """Mint an HMAC-SHA256 second-channel receipt binding confirmation_id, args, nonce, session & speaker."""
    msg = (
        f"oob-approve|{confirmation.confirmation_id}|{session_id}|{speaker_id}|"
        f"{confirmation.arguments_hash}|{confirmation.challenge_nonce}"
    ).encode()
    return hmac.new(oob_secret.encode("utf-8"), msg, hashlib.sha256).hexdigest()


class StepUpConfirmationFlow:
    """Durable DuckDB state machine: PENDING -> APPROVED -> TOKEN_ISSUED -> EXECUTED (VS-35/36/39)."""

    def __init__(self, store: TokenLifecycleStore | None = None, db_path: str | Path = ":memory:") -> None:
        self.store = store or TokenLifecycleStore(db_path)

    def register(
        self, decision: PolicyDecision, tool_call: ToolCallRequest, session_id: str
    ) -> TransactionConfirmation | None:
        """Persist a pending confirmation when a policy decision returns REQUIRE_CONFIRMATION."""
        if decision.verdict != DecisionVerdict.REQUIRE_CONFIRMATION or decision.confirmation_summary is None:
            return None
        conf = decision.confirmation_summary
        self.store.save_confirmation(conf, session_id=session_id, tool_name=tool_call.tool_name)
        return conf

    def get_pending(self, confirmation_id: str) -> dict[str, Any] | None:
        """Inspect persisted confirmation state without modifying it."""
        return self.store.get_confirmation(confirmation_id)

    def cancel_confirmation(self, confirmation_id: str, reason: str = "owner_cancelled") -> bool:
        """Explicitly transition PENDING -> REVOKED."""
        ok, _ = self.store.transition_confirmation(
            confirmation_id, expected_states=("PENDING",), new_state="REVOKED", reason=reason
        )
        return ok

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
        transcriber: Callable[[np.ndarray, int], str] | None = None,
        out_of_band_receipt: str | None = None,
        out_of_band_secret: str | None = None,
        min_confidence: float = 0.55,
        require_live: bool = True,
        required_role: SpeakerRole = SpeakerRole.OWNER,
    ) -> AuthorizationToken:
        """Verify live identity + transaction-specific approval + arguments_hash and mint single-use token."""
        row = self.store.get_confirmation(confirmation_id)
        if row is None:
            raise PermissionError(f"Unknown confirmation_id '{confirmation_id}'.")
        if row["state"] == "EXPIRED":
            raise PermissionError(f"Confirmation '{confirmation_id}' has expired.")
        if row["state"] != "PENDING":
            raise PermissionError(f"Confirmation '{confirmation_id}' is not pending (state={row['state']}).")
        if row["session_id"] != session_id:
            raise PermissionError("Confirmation session_id mismatch.")

        actual_hash = _compute_args_hash(tool_call.arguments)
        if not hmac.compare_digest(actual_hash, str(row["arguments_hash"])):
            raise PermissionError("Confirmation arguments_hash mismatch (TOCTOU modification rejected).")

        canon_action, _, _ = action_guard.tool_registry.resolve(tool_call.tool_name)
        if canon_action != row["canonical_action"]:
            raise PermissionError(
                f"Confirmation canonical action mismatch ('{canon_action}' != '{row['canonical_action']}')."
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

        # VS-35 / VS-39: Require explicit transaction-specific spoken confirmation OR verified OOB receipt
        conf_obj = TransactionConfirmation(
            confirmation_id=str(row["confirmation_id"]),
            canonical_action=str(row["canonical_action"]),
            sensitivity=tool_call.sensitivity,
            human_summary=str(row["human_summary"]),
            structured_fields=dict(row["structured_fields"]),
            arguments_hash=str(row["arguments_hash"]),
            challenge_nonce=str(row["challenge_nonce"]),
            approval_phrase=str(row["approval_phrase"]),
            required_terms=list(row["required_terms"]),
            state=str(row["state"]),
            expires_at=float(row["expires_at"]),
        )
        if out_of_band_receipt is not None:
            if not out_of_band_secret:
                raise PermissionError("APPROVAL_OOB_SECRET_REQUIRED: cannot verify out_of_band_receipt without secret.")
            expected_rcpt = issue_oob_receipt(
                conf_obj,
                session_id=session_id,
                speaker_id=approver_speaker_id,
                oob_secret=out_of_band_secret,
            )
            if not hmac.compare_digest(expected_rcpt, out_of_band_receipt):
                raise PermissionError("APPROVAL_OOB_RECEIPT_INVALID")
        elif transcriber is not None:
            spoken = transcriber(approver_audio, sr)
            ok_phrase, phrase_reasons = verify_spoken_transaction_approval(
                spoken,
                required_terms=conf_obj.required_terms,
                challenge_nonce=conf_obj.challenge_nonce,
            )
            if not ok_phrase:
                raise PermissionError(
                    f"Transaction-specific spoken approval rejected ({'; '.join(phrase_reasons)})."
                )
        else:
            raise PermissionError(
                "APPROVAL_VERIFICATION_MISSING: supply spoken confirmation transcriber/ASR or verified out_of_band_receipt."
            )

        ok_app, app_reason = self.store.transition_confirmation(
            confirmation_id, expected_states=("PENDING",), new_state="APPROVED", reason="owner_verified_approved"
        )
        if not ok_app:
            raise PermissionError(f"Confirmation transition failed ({app_reason}).")

        token = action_guard.issue_confirmed_token(
            session_id=session_id,
            speaker_id=approver_speaker_id,
            tool_call=tool_call,
            confirmation=conf_obj,
        )
        ok_iss, iss_reason = self.store.transition_confirmation(
            confirmation_id,
            expected_states=("APPROVED",),
            new_state="TOKEN_ISSUED",
            token_id=token.token_id,
            reason="single_use_token_issued",
        )
        if not ok_iss:
            action_guard.revoke_token(token.token_id, reason="confirmation_state_conflict")
            raise PermissionError(f"Confirmation token issuance conflict ({iss_reason}).")
        return token


class VoiceSentinelMiddleware:
    """Drop-in middleware protecting Python callables & OpenAI/LangGraph tool calls."""

    def __init__(
        self,
        pipeline: VoiceSentinelPipeline | None = None,
        handlers: dict[str, Callable[..., Any]] | None = None,
        *,
        production_mode: bool = False,
    ) -> None:
        self.pipeline = pipeline or VoiceSentinelPipeline()
        self.executor = SecureToolExecutor(self.pipeline.guard, handlers=handlers)
        self.step_up = StepUpConfirmationFlow(store=self.pipeline.guard.token_store)
        self.production_mode = production_mode

        if self.production_mode and not self.is_durable:
            raise RuntimeError(
                "VoiceSentinelMiddleware(production_mode=True) requires persistent DB paths (no :memory:) "
                "and explicit/env token and audit secrets — use VoiceSentinelMiddleware.for_production(...)."
            )

    @property
    def is_durable(self) -> bool:
        """True only when tokens, confirmations, audit logs, memory & signing secrets are persistent."""
        return (
            not self.pipeline.guard.token_store._is_memory
            and not self.pipeline.audit._is_memory
            and not self.pipeline.memory_guard._is_memory
            and self.pipeline.guard.secret_source != "ephemeral_random"
            and self.pipeline.audit.secret_source != "ephemeral_random"
        )

    @property
    def runtime_mode(self) -> str:
        return "durable_production" if self.is_durable else "ephemeral_dev"

    @classmethod
    def for_production(
        cls,
        db_dir: str | Path,
        *,
        token_secret: str,
        audit_secret: str,
        handlers: dict[str, Callable[..., Any]] | None = None,
    ) -> VoiceSentinelMiddleware:
        """Construct a durable, fail-closed production middleware storing all state in DuckDB."""
        root = Path(db_dir)
        root.mkdir(parents=True, exist_ok=True)
        store = TokenLifecycleStore(root / "tokens_confirmations.duckdb")
        guard = VoiceActionGuard(token_secret=token_secret, token_store=store)
        audit = AuditLedger(root / "audit.duckdb", hmac_secret=audit_secret)
        mem = ProvenanceMemoryGuard(root / "memory.duckdb")
        pipe = VoiceSentinelPipeline(guard=guard, audit_ledger=audit, memory_guard=mem)
        return cls(pipeline=pipe, handlers=handlers, production_mode=True)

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
        """Run session analysis, register REQUIRE_CONFIRMATION actions, and revoke on trust degradation."""
        report = self.pipeline.analyze_session(
            audio=audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=proposed_tools,
            session_id=session_id,
            language=language,
            override_turns=override_turns,
        )
        alerts = (
            report.security_evidence.security.get("continuity_alerts", [])
            if report.security_evidence is not None
            else []
        )
        if any(
            a in {"SESSION_SPEAKER_SWITCH_DETECTED", "SESSION_CHANNEL_SWITCH_DETECTED", "SESSION_LIVENESS_DEGRADED"}
            for a in alerts
        ):
            self.step_up.store.revoke_session_confirmations(
                report.session_id, reason="session_trust_degraded"
            )
            return report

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
        transcriber: Callable[[np.ndarray, int], str] | None = None,
        out_of_band_receipt: str | None = None,
        out_of_band_secret: str | None = None,
        min_confidence: float = 0.55,
        require_live: bool = True,
        required_role: SpeakerRole = SpeakerRole.OWNER,
    ) -> AuthorizationToken:
        """Verify live identity + transaction-specific approval and mint a single-use AuthorizationToken."""
        resolved_transcriber = transcriber
        if resolved_transcriber is None and out_of_band_receipt is None:
            resolved_transcriber = lambda a, rate: " ".join(
                seg.text for seg in self.pipeline.asr.transcribe(a, rate)
            )
        return self.step_up.approve_confirmation(
            confirmation_id=confirmation_id,
            approver_speaker_id=approver_speaker_id,
            approver_audio=approver_audio,
            sr=sr,
            tool_call=tool_call,
            session_id=session_id,
            speaker_registry=self.pipeline.registry,
            action_guard=self.pipeline.guard,
            transcriber=resolved_transcriber,
            out_of_band_receipt=out_of_band_receipt,
            out_of_band_secret=out_of_band_secret,
            min_confidence=min_confidence,
            require_live=require_live,
            required_role=required_role,
        )
