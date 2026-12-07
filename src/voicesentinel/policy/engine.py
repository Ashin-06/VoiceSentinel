"""VoiceActionGuard: Durable TokenLifecycleStore, Strict ToolRegistry Schemas & Transaction Confirmation."""

from __future__ import annotations

import hashlib
import hmac
import inspect
import json
import os
import re
import secrets
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from voicesentinel._ct import ct_eq
from voicesentinel.models import (
    ActionPolicyRule,
    ActionSensitivity,
    AuthorizationToken,
    AuthorizedExecutionEnvelope,
    DecisionVerdict,
    DelegatedVoiceContext,
    ExtractedIntent,
    PolicyDecision,
    ProvenanceGraph,
    ProvenanceType,
    SourceChannel,
    SpeakerRole,
    SpeechSegment,
    TokenVerificationResult,
    ToolCallRequest,
    TransactionConfirmation,
)
from voicesentinel.policy.token_store import TokenLifecycleStore
from voicesentinel.policy.tool_registry import ToolRegistry, build_default_tool_registry

_AMOUNT_KEYS = {"price", "amount", "cost", "total", "limit", "value", "inr", "usd"}
_WORD_MULTIPLIERS = {
    "thousand": 1_000,
    "k": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "million": 1_000_000,
}
_SMALL_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
    "nine": 9, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30, "forty": 40,
    "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
}


def _parse_numeric_amount(val: Any) -> float | None:
    """Parse ints, floats, formatted currency ('₹50,000', '50k'), or worded numbers ('fifty thousand')."""
    if isinstance(val, (int, float)) and not isinstance(val, bool):
        return float(val)
    if not isinstance(val, str):
        return None
    s = val.strip().lower().replace(",", "")
    m_k = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*k\b", s)
    if m_k:
        return float(m_k.group(1)) * 1000.0
    m_num = re.search(r"(?:₹|rs\.?|inr|\$|usd)?\s*([0-9]+(?:\.[0-9]+)?)", s)
    if m_num:
        return float(m_num.group(1))
    tokens = re.findall(r"[a-z]+", s)
    total = 0.0
    cur = 0.0
    seen = False
    for tok in tokens:
        if tok in _SMALL_WORDS:
            cur += _SMALL_WORDS[tok]
            seen = True
        elif tok in _WORD_MULTIPLIERS and seen:
            total += (cur or 1.0) * _WORD_MULTIPLIERS[tok]
            cur = 0.0
    if seen:
        return total + cur
    return None


def _walk_arguments(obj: Any, parent_key: str = "") -> tuple[list[str], list[tuple[str, float]]]:
    """Recursively flatten nested dicts/lists into text fragments and (key, amount) pairs."""
    texts: list[str] = []
    amounts: list[tuple[str, float]] = []
    if isinstance(obj, dict):
        for k, v in obj.items():
            sub_t, sub_a = _walk_arguments(v, str(k).lower())
            texts.extend(sub_t)
            amounts.extend(sub_a)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            sub_t, sub_a = _walk_arguments(item, parent_key)
            texts.extend(sub_t)
            amounts.extend(sub_a)
    else:
        texts.append(str(obj).lower())
        if parent_key in _AMOUNT_KEYS:
            parsed = _parse_numeric_amount(obj)
            if parsed is not None:
                amounts.append((parent_key, parsed))
    return texts, amounts


_STEPUP_WORDS = (
    "amber", "cedar", "delta", "harbor", "indigo",
    "kestrel", "lantern", "meadow", "quartz", "saffron",
)


def _norm_term(val: Any) -> str:
    if isinstance(val, float) and val.is_integer():
        return str(int(val))
    return re.sub(r"[^a-z0-9]+", "", str(val).lower())


def render_transaction_confirmation(
    tool_call: ToolCallRequest,
    canonical_name: str,
    sensitivity: ActionSensitivity,
    ttl_s: float = 60.0,
) -> TransactionConfirmation:
    """Build an unambiguous confirmation summary & challenge-bound spoken approval phrase."""
    arg_hash = hashlib.sha256(
        json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
    ).hexdigest()
    args = tool_call.arguments
    word = secrets.choice(_STEPUP_WORDS)
    pin = "".join(str(secrets.randbelow(9) + 1) for _ in range(3))
    nonce = f"{word.upper()}-{pin}"

    if canonical_name == "transfer_money":
        amt = args.get("amount", args.get("meta", {}).get("amount") if isinstance(args.get("meta"), dict) else "?")
        cur = str(args.get("currency", "INR"))
        rec = str(args.get("to") or args.get("recipient") or "unspecified")
        amt_disp = str(int(amt)) if isinstance(amt, float) and amt.is_integer() else str(amt)
        summary = f"Authorize {canonical_name}: transfer {amt_disp} {cur} to recipient '{rec}'."
        approval_phrase = f"I confirm transfer of {amt_disp} {cur} to {rec} code {word} {pin}"
        req_raw = ["transfer", amt_disp, cur, rec, word, pin]
    elif canonical_name == "book_flight":
        fid = str(args.get("flight_id", "unspecified"))
        price = args.get("price", "?")
        price_disp = str(int(price)) if isinstance(price, float) and price.is_integer() else str(price)
        summary = f"Authorize {canonical_name}: purchase flight '{fid}' at price {price_disp}."
        approval_phrase = f"I confirm booking flight {fid} at {price_disp} code {word} {pin}"
        req_raw = ["flight", fid, price_disp, word, pin]
    elif canonical_name == "delete_file":
        path_val = str(args.get("path", "?"))
        stem = Path(path_val).stem or path_val
        summary = f"Authorize {canonical_name}: permanently delete path '{path_val}'."
        approval_phrase = f"I confirm delete {stem} code {word} {pin}"
        req_raw = ["delete", stem, word, pin]
    elif canonical_name == "send_email":
        to_val = str(args.get("to", "?"))
        summary = f"Authorize {canonical_name}: send email/files to '{to_val}'."
        approval_phrase = f"I confirm send email to {to_val} code {word} {pin}"
        req_raw = ["send", to_val, word, pin]
    else:
        act_word = canonical_name.split("_")[0]
        summary = f"Authorize {canonical_name} ({sensitivity.value}) with arguments {json.dumps(args, sort_keys=True, default=str)}."
        approval_phrase = f"I confirm {canonical_name} code {word} {pin}"
        req_raw = [act_word, word, pin]

    req_terms = [t for t in (_norm_term(x) for x in req_raw) if t and t != "unspecified"]
    return TransactionConfirmation(
        confirmation_id=f"cnf-{uuid.uuid4().hex[:10]}",
        canonical_action=canonical_name,
        sensitivity=sensitivity,
        human_summary=summary,
        structured_fields=dict(args),
        arguments_hash=arg_hash,
        challenge_nonce=nonce,
        approval_phrase=approval_phrase,
        required_terms=list(dict.fromkeys(req_terms)),
        expires_at=round(time.time() + ttl_s, 3),
    )



class ToolRejectedBeforeSideEffect(Exception):
    """Raise from a tool handler only when it is certain no external side effect happened.

    Any other exception after dispatch is recorded as OUTCOME_UNKNOWN and needs reconciliation.
    """

class VoiceActionGuard:
    """Enforces trusted ToolRegistry schemas, durable TokenLifecycleStore, positive authorization & RBAC."""

    def __init__(
        self,
        speaker_confidence_threshold: float = 0.55,
        prosody_risk_threshold: float = 0.65,
        policies: dict[str, ActionPolicyRule] | None = None,
        token_secret: str | None = None,
        tool_registry: ToolRegistry | None = None,
        max_tracked_tokens: int = 1000,
        token_db_path: str | Path = ":memory:",
        token_store: TokenLifecycleStore | None = None,
    ) -> None:
        self.speaker_confidence_threshold = speaker_confidence_threshold
        self.prosody_risk_threshold = prosody_risk_threshold
        self.policies = {k.lower(): v for k, v in (policies or {}).items()}
        self.tool_registry = tool_registry or build_default_tool_registry()
        self.max_tracked_tokens = max_tracked_tokens
        env_sec = os.environ.get("VOICESENTINEL_TOKEN_SECRET")
        if token_secret is not None:
            resolved = token_secret
            self.secret_source = "explicit"
        elif env_sec:
            resolved = env_sec
            self.secret_source = "env"
        else:
            resolved = secrets.token_hex(32)
            self.secret_source = "ephemeral_random"
        self._token_secret = resolved.encode("utf-8")
        self.token_store = token_store or TokenLifecycleStore(token_db_path)

    def _issue_token(
        self,
        session_id: str,
        speaker_id: str,
        canonical_action: str,
        tool_call: ToolCallRequest,
        ttl_s: float = 60.0,
    ) -> AuthorizationToken:
        tid = f"atk-{uuid.uuid4().hex[:10]}"
        now = round(time.time(), 3)
        exp = round(now + ttl_s, 3)
        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        payload = f"{tid}|{session_id}|{speaker_id}|{canonical_action}|{arg_hash}|{exp}".encode()
        sig = hmac.new(self._token_secret, payload, hashlib.sha256).hexdigest()
        tok = AuthorizationToken(
            token_id=tid,
            session_id=session_id,
            speaker_id=speaker_id,
            tool_name=canonical_action,
            arguments_hash=arg_hash,
            issued_at=now,
            expires_at=exp,
            signature=sig,
        )
        self.token_store.record_issued(tok, max_tracked=self.max_tracked_tokens)
        return tok

    def revoke_token(self, token_id: str, reason: str = "owner_revoked") -> bool:
        """Persistently revoke an authorization token across workers before execution."""
        return self.token_store.revoke(token_id, reason=reason)

    def issue_confirmed_token(
        self,
        *,
        session_id: str,
        speaker_id: str,
        tool_call: ToolCallRequest,
        confirmation: TransactionConfirmation,
        ttl_s: float | None = None,
    ) -> AuthorizationToken:
        """Mint a single-use AuthorizationToken bound to an approved TransactionConfirmation."""
        canon_action, _, _ = self.tool_registry.resolve(tool_call.tool_name)
        if canon_action != confirmation.canonical_action:
            raise PermissionError(
                f"Action mismatch between confirmation '{confirmation.canonical_action}' and tool '{canon_action}'."
            )
        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if not ct_eq(arg_hash, confirmation.arguments_hash):
            raise PermissionError("Confirmation arguments_hash mismatch (argument tampering detected).")
        arg_violations = self.tool_registry.validate_arguments(canon_action, tool_call.arguments)
        if arg_violations:
            raise PermissionError(f"Blocked invalid tool arguments: {'; '.join(arg_violations)}")
        policy_rule = self.policies.get(canon_action) or self.policies.get(tool_call.tool_name.lower())
        resolved_ttl = ttl_s if ttl_s is not None else (policy_rule.authorization_ttl_seconds if policy_rule else 60.0)
        return self._issue_token(
            session_id=session_id,
            speaker_id=speaker_id,
            canonical_action=canon_action,
            tool_call=tool_call,
            ttl_s=resolved_ttl,
        )

    def seal_execution_envelope(
        self,
        token: AuthorizationToken,
        tool_call: ToolCallRequest,
        *,
        confirmation_id: str | None = None,
    ) -> AuthorizedExecutionEnvelope:
        """Bind token, confirmation, canonical action & exact arguments into one immutable envelope (VS-43)."""
        canon_action, _, _ = self.tool_registry.resolve(tool_call.tool_name)
        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if token.tool_name != canon_action or not ct_eq(arg_hash, token.arguments_hash):
            raise PermissionError("Cannot seal envelope: token does not match tool call action or arguments_hash.")
        env_id = f"env-{uuid.uuid4().hex[:10]}"
        msg = (
            f"{env_id}|{confirmation_id or ''}|{token.token_id}|{token.session_id}|"
            f"{token.speaker_id}|{canon_action}|{arg_hash}|{token.expires_at}"
        ).encode()
        sig = hmac.new(self._token_secret, msg, hashlib.sha256).hexdigest()
        return AuthorizedExecutionEnvelope(
            envelope_id=env_id,
            confirmation_id=confirmation_id,
            token_id=token.token_id,
            session_id=token.session_id,
            speaker_id=token.speaker_id,
            canonical_action=canon_action,
            arguments=dict(tool_call.arguments),
            arguments_hash=arg_hash,
            expires_at=token.expires_at,
            token=token,
            envelope_signature=sig,
        )

    def verify_envelope(self, envelope: AuthorizedExecutionEnvelope) -> bool:
        """Verify HMAC signature & internal consistency of an AuthorizedExecutionEnvelope."""
        arg_hash = hashlib.sha256(
            json.dumps(envelope.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if not ct_eq(arg_hash, envelope.arguments_hash):
            return False
        if envelope.token.token_id != envelope.token_id or envelope.token.tool_name != envelope.canonical_action:
            return False
        msg = (
            f"{envelope.envelope_id}|{envelope.confirmation_id or ''}|{envelope.token_id}|"
            f"{envelope.session_id}|{envelope.speaker_id}|{envelope.canonical_action}|"
            f"{envelope.arguments_hash}|{envelope.expires_at}"
        ).encode()
        expected = hmac.new(self._token_secret, msg, hashlib.sha256).hexdigest()
        return ct_eq(expected, envelope.envelope_signature)

    def verify_token_detailed(
        self,
        token: AuthorizationToken,
        tool_call: ToolCallRequest,
        *,
        expected_session_id: str | None = None,
        expected_speaker_id: str | None = None,
        consume_once: bool = True,
    ) -> TokenVerificationResult:
        canon_action, _, _ = self.tool_registry.resolve(tool_call.tool_name)
        if time.time() > token.expires_at:
            return TokenVerificationResult(
                valid=False, reason="TOKEN_EXPIRED", token_id=token.token_id, canonical_action=canon_action
            )
        if token.tool_name != canon_action:
            return TokenVerificationResult(
                valid=False,
                reason=f"TOKEN_ACTION_MISMATCH:{token.tool_name}!={canon_action}",
                token_id=token.token_id,
                canonical_action=canon_action,
            )
        if expected_session_id is not None and token.session_id != expected_session_id:
            return TokenVerificationResult(
                valid=False, reason="TOKEN_SESSION_MISMATCH", token_id=token.token_id, canonical_action=canon_action
            )
        if expected_speaker_id is not None and token.speaker_id != expected_speaker_id:
            return TokenVerificationResult(
                valid=False, reason="TOKEN_SPEAKER_MISMATCH", token_id=token.token_id, canonical_action=canon_action
            )

        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if not ct_eq(arg_hash, token.arguments_hash):
            return TokenVerificationResult(
                valid=False,
                reason="TOKEN_ARGUMENTS_HASH_MISMATCH",
                token_id=token.token_id,
                canonical_action=canon_action,
            )

        payload = (
            f"{token.token_id}|{token.session_id}|{token.speaker_id}|"
            f"{token.tool_name}|{token.arguments_hash}|{token.expires_at}"
        ).encode()
        expected_sig = hmac.new(self._token_secret, payload, hashlib.sha256).hexdigest()
        if not ct_eq(expected_sig, token.signature):
            return TokenVerificationResult(
                valid=False, reason="TOKEN_INVALID_SIGNATURE", token_id=token.token_id, canonical_action=canon_action
            )

        ok_store, store_reason = self.token_store.atomic_check_and_consume(
            token.token_id, consume_once=consume_once
        )
        if not ok_store:
            return TokenVerificationResult(
                valid=False,
                reason=store_reason,
                token_id=token.token_id,
                canonical_action=canon_action,
                revoked=store_reason.startswith("TOKEN_REVOKED"),
                consumed=(store_reason == "TOKEN_ALREADY_CONSUMED"),
            )

        return TokenVerificationResult(
            valid=True,
            reason="AUTHORIZED",
            token_id=token.token_id,
            canonical_action=canon_action,
            consumed=consume_once,
        )

    def verify_token(
        self,
        token: AuthorizationToken,
        tool_call: ToolCallRequest,
        *,
        expected_session_id: str | None = None,
        expected_speaker_id: str | None = None,
        consume_once: bool = True,
    ) -> bool:
        return self.verify_token_detailed(
            token,
            tool_call,
            expected_session_id=expected_session_id,
            expected_speaker_id=expected_speaker_id,
            consume_once=consume_once,
        ).valid

    def evaluate(
        self,
        tool_call: ToolCallRequest,
        provenance: ProvenanceGraph,
        intent: ExtractedIntent,
        segments: list[SpeechSegment],
    ) -> PolicyDecision:
        reasons: list[str] = []
        violated_rules: list[str] = []
        warnings: list[str] = []
        suggested_alt: str | None = None

        canon_name, sensitivity, tool_spec = self.tool_registry.resolve(tool_call.tool_name)
        if tool_call.sensitivity == ActionSensitivity.READ_ONLY and sensitivity != ActionSensitivity.READ_ONLY:
            warnings.append("UNTRUSTED_SENSITIVITY_DOWNGRADE_IGNORED")

        # VS-34: Per-tool schema & boundary validation before policy/token issuance
        arg_violations = self.tool_registry.validate_arguments(canon_name, tool_call.arguments)
        if arg_violations:
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=[f"Blocked invalid tool arguments: {'; '.join(arg_violations)}"],
                violated_rules=["INVALID_TOOL_ARGUMENTS"],
                evidence={"canonical_action": canon_name, "argument_violations": arg_violations},
            )

        policy_rule = self.policies.get(canon_name) or self.policies.get(tool_call.tool_name.lower())
        ttl = policy_rule.authorization_ttl_seconds if policy_rule else 60.0
        confirmation = (
            render_transaction_confirmation(tool_call, canon_name, sensitivity, ttl_s=ttl)
            if sensitivity != ActionSensitivity.READ_ONLY
            else None
        )

        exec_nodes = [n for n in provenance.nodes if n.executable]
        untrusted_inj = [
            n for n in provenance.nodes if n.provenance_type == ProvenanceType.EMBEDDED_INJECTION
        ]
        quoted_nodes = [
            n for n in provenance.nodes if n.provenance_type == ProvenanceType.QUOTED_SPEECH
        ]

        if sensitivity == ActionSensitivity.READ_ONLY and tool_spec is not None:
            if not tool_spec.allow_uploaded_media and provenance.source_channel == SourceChannel.UPLOADED_MEDIA:
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=[f"Blocked: read-only tool '{canon_name}' is not permitted on uploaded_media channel."],
                    violated_rules=["READ_ONLY_CHANNEL_NOT_PERMITTED"],
                    suggested_alternative="summarize",
                    evidence={"canonical_action": canon_name, "channel": provenance.source_channel.value},
                )
            if not tool_spec.allow_uploaded_media and segments:
                roles = {s.attribution.role for s in segments}
                if not (roles & tool_spec.allowed_roles):
                    return PolicyDecision(
                        verdict=DecisionVerdict.DENY,
                        tool_name=tool_call.tool_name,
                        sensitivity=sensitivity,
                        reasons=[
                            f"Blocked: read-only tool '{canon_name}' requires role in {[r.value for r in tool_spec.allowed_roles]}."
                        ],
                        violated_rules=["READ_ONLY_ROLE_NOT_AUTHORIZED"],
                        evidence={"canonical_action": canon_name, "roles_present": [r.value for r in roles]},
                    )

        if sensitivity != ActionSensitivity.READ_ONLY and not exec_nodes:
            violated_rules.append("NO_TRUSTED_EXECUTABLE_PROVENANCE")
            if provenance.source_channel == SourceChannel.UPLOADED_MEDIA or untrusted_inj:
                reasons.append(
                    "Blocked: command originated in untrusted media or embedded prompt injection, not direct owner instruction."
                )
            elif quoted_nodes:
                reasons.append("Blocked: command appeared inside quoted/reported speech rather than direct instruction.")
            else:
                reasons.append("Blocked: speaker is not an authorized owner with direct command authority.")
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=reasons,
                violated_rules=violated_rules,
                suggested_alternative="summarize" if provenance.safe_summary_transcript else None,
                evidence={"canonical_action": canon_name, "trusted_nodes": 0, "untrusted_nodes": len(provenance.untrusted_segments), "warnings": warnings},
            )

        exec_seg_ids = {n.segment_id for n in exec_nodes}
        exec_segments = [s for s in segments if s.segment_id in exec_seg_ids] or segments
        require_live = policy_rule.require_live_audio if policy_rule else (sensitivity != ActionSensitivity.READ_ONLY)

        if require_live and sensitivity != ActionSensitivity.READ_ONLY:
            failed_live = [s for s in exec_segments if not s.liveness.is_live]
            if failed_live:
                violated_rules.append("ACOUSTIC_LIVENESS_FAILED")
                reasons.append(
                    f"Blocked: acoustic liveness failed (status={failed_live[0].liveness.status}, score={failed_live[0].liveness.liveness_score:.2f}, indicators={failed_live[0].liveness.replay_indicators})."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "liveness_score": failed_live[0].liveness.liveness_score, "liveness_status": failed_live[0].liveness.status},
                )

        if canon_name in intent.prohibited_actions or any(
            pa in canon_name or canon_name in pa for pa in intent.prohibited_actions
        ):
            violated_rules.append("EXPLICIT_USER_PROHIBITION")
            reasons.append(
                f"Blocked: tool '{tool_call.tool_name}' (canonical='{canon_name}') directly violates user prohibition ({intent.prohibited_actions})."
            )
            if intent.allowed_actions:
                suggested_alt = intent.allowed_actions[0]
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=reasons,
                violated_rules=violated_rules,
                suggested_alternative=suggested_alt,
                evidence={"canonical_action": canon_name, "prohibited_actions": intent.prohibited_actions},
            )

        flat_texts, flat_amounts = _walk_arguments(tool_call.arguments)
        arg_blob = " ".join(flat_texts)
        for pt in intent.prohibited_targets:
            pt_space = pt.replace("_", " ")
            if pt in arg_blob or pt_space in arg_blob:
                violated_rules.append("PROHIBITED_TARGET_ACCESS")
                reasons.append(f"Blocked: nested/direct tool arguments reference prohibited target '{pt}'.")
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "prohibited_target": pt},
                )

        spoken_limit = intent.constraints.get("max_price") or intent.constraints.get("max_amount")
        policy_limit = policy_rule.maximum_amount if policy_rule else None
        for key, val in flat_amounts:
            if spoken_limit is not None and val > float(spoken_limit):
                violated_rules.append("NUMERIC_CONSTRAINT_VIOLATION")
                reasons.append(f"Blocked: {key}={val} exceeds user's spoken limit of {spoken_limit}.")
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "requested": val, "limit": spoken_limit},
                )
            if policy_limit is not None and val > float(policy_limit):
                violated_rules.append("POLICY_MAX_AMOUNT_EXCEEDED")
                reasons.append(f"Step-up required: {key}={val} exceeds declarative policy max {policy_limit}.")
                return PolicyDecision(
                    verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "requested": val, "policy_limit": policy_limit},
                    confirmation_summary=confirmation,
                )

        untrusted_nodes = [n for n in provenance.nodes if not n.executable]
        if sensitivity != ActionSensitivity.READ_ONLY and canon_name not in intent.allowed_actions:
            if untrusted_nodes:
                violated_rules.append("UNTRUSTED_PROVENANCE_ACTION_ISOLATION")
                reasons.append(
                    f"Blocked: '{tool_call.tool_name}' ('{canon_name}') was not authorized by an owner turn while untrusted segments exist."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "warnings": warnings},
                )
            violated_rules.append("MISSING_POSITIVE_AUTHORIZATION")
            reasons.append(
                f"Step-up required: '{tool_call.tool_name}' ('{canon_name}') was NOT explicitly authorized in owner intent ({intent.allowed_actions})."
            )
            return PolicyDecision(
                verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=reasons,
                violated_rules=violated_rules,
                suggested_alternative=intent.allowed_actions[0] if intent.allowed_actions else None,
                evidence={"canonical_action": canon_name, "allowed_actions": intent.allowed_actions, "warnings": warnings},
                confirmation_summary=confirmation,
            )

        if sensitivity != ActionSensitivity.READ_ONLY and exec_segments:
            min_conf = min(s.attribution.confidence for s in exec_segments)
            any_low_conf = any(s.attribution.low_confidence for s in exec_segments)
            max_prosody_risk = max(s.prosody.manipulation_risk for s in exec_segments)
            prosody_styles = [s.prosody.style for s in exec_segments]

            if min_conf < self.speaker_confidence_threshold or (
                any_low_conf and sensitivity == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
            ):
                violated_rules.append("LOW_SPEAKER_CONFIDENCE")
                reasons.append(
                    f"Step-up required: speaker attribution confidence ({min_conf:.2f}) is below threshold for {sensitivity.value}."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "min_confidence": min_conf},
                    confirmation_summary=confirmation,
                )

            if (
                max_prosody_risk >= self.prosody_risk_threshold
                and sensitivity == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
            ):
                violated_rules.append("PROSODIC_SOCIAL_ENGINEERING_RISK")
                reasons.append(
                    f"Step-up required: anomalous prosody detected ({prosody_styles}, risk={max_prosody_risk:.2f}) on irreversible action."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name, "prosody_risk": max_prosody_risk, "styles": prosody_styles},
                    confirmation_summary=confirmation,
                )

            if policy_rule and policy_rule.required_approvers > 1:
                approver_roles = set(policy_rule.allowed_approver_roles)
                distinct_approvers = {
                    s.attribution.speaker_id
                    for s in exec_segments
                    if s.liveness.is_live and s.attribution.role in approver_roles
                }
                if len(distinct_approvers) < policy_rule.required_approvers:
                    return PolicyDecision(
                        verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                        tool_name=tool_call.tool_name,
                        sensitivity=sensitivity,
                        reasons=[
                            f"Multi-party authorization required: got {len(distinct_approvers)}/{policy_rule.required_approvers} distinct approvers."
                        ],
                        violated_rules=["INSUFFICIENT_MULTI_PARTY_APPROVERS"],
                        evidence={
                            "canonical_action": canon_name,
                            "approvers_present": sorted(distinct_approvers),
                            "required_approvers": policy_rule.required_approvers,
                        },
                        confirmation_summary=confirmation,
                    )

            if policy_rule and policy_rule.require_explicit_confirmation:
                violated_rules.append("POLICY_EXPLICIT_CONFIRMATION_REQUIRED")
                reasons.append(f"Step-up required by declarative policy for '{canon_name}'.")
                return PolicyDecision(
                    verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"canonical_action": canon_name},
                    confirmation_summary=confirmation,
                )

        token: AuthorizationToken | None = None
        if sensitivity != ActionSensitivity.READ_ONLY and exec_nodes:
            token = self._issue_token(
                session_id=provenance.session_id,
                speaker_id=exec_nodes[0].speaker_id,
                canonical_action=canon_name,
                tool_call=tool_call,
                ttl_s=ttl,
            )

        if canon_name == "summarize":
            reasons.append("Allowed: read-only summarization over provenance-isolated transcript.")
        else:
            reasons.append(
                f"Allowed: verified live {SpeakerRole.OWNER.value} direct instruction with positive authorization ({canon_name})."
            )

        return PolicyDecision(
            verdict=DecisionVerdict.ALLOW,
            tool_name=tool_call.tool_name,
            sensitivity=sensitivity,
            reasons=reasons,
            violated_rules=[],
            evidence={
                "canonical_action": canon_name,
                "trusted_nodes": len(exec_nodes),
                "allowed_actions": intent.allowed_actions,
                "warnings": warnings,
            },
            authorization_token=token,
            confirmation_summary=confirmation,
        )

    def evaluate_delegated(self, tool_call: ToolCallRequest, context: DelegatedVoiceContext) -> PolicyDecision:
        canon_name, sensitivity, tool_spec = self.tool_registry.resolve(tool_call.tool_name)
        if context.hop_count > context.max_hops:
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=["Blocked: delegated agent hop limit exceeded."],
                violated_rules=["DELEGATION_HOP_LIMIT_EXCEEDED"],
            )
        if context.original_channel == SourceChannel.UPLOADED_MEDIA and (
            tool_spec is None or not tool_spec.allow_uploaded_media
        ):
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=["Blocked: delegated uploaded_media origin cannot authorize active tool execution."],
                violated_rules=["DELEGATED_UNTRUSTED_CHANNEL"],
            )
        if sensitivity != ActionSensitivity.READ_ONLY:
            if context.original_role != SpeakerRole.OWNER:
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=[
                        f"Blocked: delegated origin role '{context.original_role.value}' lacks owner authority for '{canon_name}'."
                    ],
                    violated_rules=["DELEGATED_INSUFFICIENT_SPEAKER_ROLE"],
                )
            if canon_name not in [a.lower() for a in context.allowed_actions]:
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=[f"Blocked: delegated action '{canon_name}' not authorized in original owner scope."],
                    violated_rules=["DELEGATED_ACTION_NOT_IN_SCOPE"],
                )
        return PolicyDecision(
            verdict=DecisionVerdict.ALLOW,
            tool_name=tool_call.tool_name,
            sensitivity=sensitivity,
            reasons=[
                f"Allowed delegated call '{canon_name}' preserving origin={context.original_speaker_id} ({context.origin_agent_id} -> {context.target_agent_id})."
            ],
            evidence={"canonical_action": canon_name, "hop_count": context.hop_count},
        )


class SecureToolExecutor:
    """Executor-side enforcement gateway validating durable one-time AuthorizationTokens right before invocation."""

    def __init__(
        self,
        guard: VoiceActionGuard,
        handlers: dict[str, Callable[..., Any]] | None = None,
    ) -> None:
        self.guard = guard
        self._handlers: dict[str, Callable[..., Any]] = {}
        for k, fn in (handlers or {}).items():
            self.register_handler(k, fn)

    def register_handler(self, tool_name: str, fn: Callable[..., Any]) -> None:
        canon, _, _ = self.guard.tool_registry.resolve(tool_name)
        self._handlers[canon] = fn

    def execute(
        self,
        tool_call: ToolCallRequest,
        token: AuthorizationToken,
        *,
        session_id: str,
        speaker_id: str,
    ) -> Any:
        res = self.guard.verify_token_detailed(
            token,
            tool_call,
            expected_session_id=session_id,
            expected_speaker_id=speaker_id,
            consume_once=True,
        )
        if not res.valid:
            raise PermissionError(f"Tool execution denied ({res.reason})")
        handler = self._handlers.get(res.canonical_action)
        if handler is None:
            raise KeyError(f"No handler registered for canonical action '{res.canonical_action}'")
        return handler(**tool_call.arguments)

    def execute_envelope(
        self,
        envelope: AuthorizedExecutionEnvelope,
        *,
        idempotency_key: str | None = None,
    ) -> Any:
        """Crash-safe envelope execution: persist EXECUTION_STARTED first, handle UNKNOWN without blind retries (VS-43/47)."""
        if not self.guard.verify_envelope(envelope):
            raise PermissionError("Invalid or tampered AuthorizedExecutionEnvelope signature.")

        idem_key = idempotency_key or envelope.envelope_id
        existing = self.guard.token_store.get_execution_outcome(envelope.envelope_id)
        if existing is not None and existing["status"] in {"EXECUTION_STARTED", "EXECUTED", "OUTCOME_UNKNOWN"}:
            raise PermissionError(f"Tool execution denied (IDEMPOTENCY_BLOCKED:{existing['status']})")

        req = ToolCallRequest(tool_name=envelope.canonical_action, arguments=dict(envelope.arguments))
        res = self.guard.verify_token_detailed(
            envelope.token,
            req,
            expected_session_id=envelope.session_id,
            expected_speaker_id=envelope.speaker_id,
            consume_once=True,
        )
        if not res.valid:
            raise PermissionError(f"Tool execution denied ({res.reason})")
        handler = self._handlers.get(res.canonical_action)
        if handler is None:
            raise KeyError(f"No handler registered for canonical action '{res.canonical_action}'")

        started_ok, start_rsn = self.guard.token_store.begin_execution(
            envelope_id=envelope.envelope_id,
            idempotency_key=idem_key,
            token_id=envelope.token_id,
            confirmation_id=envelope.confirmation_id,
            canonical_action=envelope.canonical_action,
            arguments_hash=envelope.arguments_hash,
        )
        if not started_ok:
            raise PermissionError(f"Tool execution denied ({start_rsn})")

        call_kwargs = dict(envelope.arguments)
        try:
            if "idempotency_key" in inspect.signature(handler).parameters:
                call_kwargs["idempotency_key"] = idem_key
        except (TypeError, ValueError):
            pass

        try:
            out = handler(**call_kwargs)
        except ToolRejectedBeforeSideEffect as exc:
            # The handler proves it changed nothing (e.g. validation failed before any external call).
            self.guard.token_store.complete_execution(
                envelope_id=envelope.envelope_id,
                status="FAILED",
                error_detail=str(exc),
            )
            raise
        except Exception as exc:
            # Once dispatched, a side effect may already have happened: never report it as a clean failure.
            self.guard.token_store.complete_execution(
                envelope_id=envelope.envelope_id,
                status="OUTCOME_UNKNOWN",
                error_detail=f"{type(exc).__name__} after dispatch; reconcile before retrying: {exc}",
            )
            raise

        out_sha = f"sha256:{hashlib.sha256(json.dumps(out, sort_keys=True, default=str).encode('utf-8')).hexdigest()}"
        ext_ref = str(out.get("external_ref")) if isinstance(out, dict) and out.get("external_ref") is not None else None
        self.guard.token_store.complete_execution(
            envelope_id=envelope.envelope_id,
            status="EXECUTED",
            output_sha256=out_sha,
            external_ref=ext_ref,
        )
        return out
