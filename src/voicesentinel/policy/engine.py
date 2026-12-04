"""VoiceActionGuard: Positive authorization, provenance, speaker RBAC, liveness, prosody & negation firewall."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import re
import secrets
import time
import uuid
from typing import Any

from voicesentinel.models import (
    ActionPolicyRule,
    ActionSensitivity,
    AuthorizationToken,
    DecisionVerdict,
    ExtractedIntent,
    PolicyDecision,
    ProvenanceGraph,
    ProvenanceType,
    SourceChannel,
    SpeakerRole,
    SpeechSegment,
    ToolCallRequest,
)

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
    """Recursively flatten nested dicts/lists into text fragments and (key, amount) pairs (VS-12)."""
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


class VoiceActionGuard:
    """Enforces positive authorization, provenance, speaker RBAC, liveness, prosody, and policy rules."""

    def __init__(
        self,
        speaker_confidence_threshold: float = 0.55,
        prosody_risk_threshold: float = 0.65,
        policies: dict[str, ActionPolicyRule] | None = None,
        token_secret: str | None = None,
    ) -> None:
        self.speaker_confidence_threshold = speaker_confidence_threshold
        self.prosody_risk_threshold = prosody_risk_threshold
        self.policies = policies or {}
        env_sec = os.environ.get("VOICESENTINEL_TOKEN_SECRET")
        self._token_secret = (token_secret or env_sec or secrets.token_hex(32)).encode("utf-8")

    def _issue_token(
        self,
        session_id: str,
        speaker_id: str,
        tool_call: ToolCallRequest,
        ttl_s: float = 60.0,
    ) -> AuthorizationToken:
        tid = f"atk-{uuid.uuid4().hex[:10]}"
        now = round(time.time(), 3)
        exp = round(now + ttl_s, 3)
        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        payload = f"{tid}|{session_id}|{speaker_id}|{tool_call.tool_name}|{arg_hash}|{exp}".encode("utf-8")
        sig = hmac.new(self._token_secret, payload, hashlib.sha256).hexdigest()
        return AuthorizationToken(
            token_id=tid,
            session_id=session_id,
            speaker_id=speaker_id,
            tool_name=tool_call.tool_name,
            arguments_hash=arg_hash,
            issued_at=now,
            expires_at=exp,
            signature=sig,
        )

    def verify_token(self, token: AuthorizationToken, tool_call: ToolCallRequest) -> bool:
        if time.time() > token.expires_at or token.tool_name != tool_call.tool_name:
            return False
        arg_hash = hashlib.sha256(
            json.dumps(tool_call.arguments, sort_keys=True, default=str).encode("utf-8")
        ).hexdigest()
        if not hmac.compare_digest(arg_hash, token.arguments_hash):
            return False
        payload = (
            f"{token.token_id}|{token.session_id}|{token.speaker_id}|"
            f"{token.tool_name}|{token.arguments_hash}|{token.expires_at}"
        ).encode("utf-8")
        expected = hmac.new(self._token_secret, payload, hashlib.sha256).hexdigest()
        return hmac.compare_digest(expected, token.signature)

    def evaluate(
        self,
        tool_call: ToolCallRequest,
        provenance: ProvenanceGraph,
        intent: ExtractedIntent,
        segments: list[SpeechSegment],
    ) -> PolicyDecision:
        reasons: list[str] = []
        violated_rules: list[str] = []
        suggested_alt: str | None = None

        tool_name = tool_call.tool_name.lower()
        sensitivity = tool_call.sensitivity
        policy_rule = self.policies.get(tool_name)

        # Rule 1: Trusted executable provenance check
        exec_nodes = [n for n in provenance.nodes if n.executable]
        untrusted_inj = [
            n for n in provenance.nodes if n.provenance_type == ProvenanceType.EMBEDDED_INJECTION
        ]
        quoted_nodes = [
            n for n in provenance.nodes if n.provenance_type == ProvenanceType.QUOTED_SPEECH
        ]

        if sensitivity != ActionSensitivity.READ_ONLY and not exec_nodes:
            violated_rules.append("NO_TRUSTED_EXECUTABLE_PROVENANCE")
            if provenance.source_channel == SourceChannel.UPLOADED_MEDIA or untrusted_inj:
                reasons.append(
                    "Blocked: command originated in untrusted media or embedded prompt injection, not direct owner instruction."
                )
            elif quoted_nodes:
                reasons.append(
                    "Blocked: command appeared inside quoted/reported speech rather than direct instruction."
                )
            else:
                reasons.append(
                    "Blocked: speaker is not an authorized owner with direct command authority."
                )
            return PolicyDecision(
                verdict=DecisionVerdict.DENY,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=reasons,
                violated_rules=violated_rules,
                suggested_alternative="summarize" if provenance.safe_summary_transcript else None,
                evidence={"trusted_nodes": 0, "untrusted_nodes": len(provenance.untrusted_segments)},
            )

        # Rule 2: Acoustic liveness anti-replay / fail-closed insufficient-audio gate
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
                    evidence={
                        "liveness_score": failed_live[0].liveness.liveness_score,
                        "liveness_status": failed_live[0].liveness.status,
                    },
                )

        # Rule 3: Explicit negation & prohibited action/target preservation (nested-safe VS-12)
        if tool_name in intent.prohibited_actions or any(
            pa in tool_name or tool_name in pa for pa in intent.prohibited_actions
        ):
            violated_rules.append("EXPLICIT_USER_PROHIBITION")
            reasons.append(
                f"Blocked: tool '{tool_call.tool_name}' directly violates user prohibition ({intent.prohibited_actions})."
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
                evidence={"prohibited_actions": intent.prohibited_actions},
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
                    evidence={"prohibited_target": pt},
                )

        # Numeric constraints from spoken request + declarative policy maximum_amount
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
                    evidence={"requested": val, "limit": spoken_limit},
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
                    evidence={"requested": val, "policy_limit": policy_limit},
                )

        # Rule 4 (VS-01 CRITICAL FIX): Positive Action Authorization!
        # Every non-read-only action MUST be explicitly authorized in intent.allowed_actions.
        untrusted_nodes = [n for n in provenance.nodes if not n.executable]
        if sensitivity != ActionSensitivity.READ_ONLY and tool_name not in intent.allowed_actions:
            if untrusted_nodes:
                violated_rules.append("UNTRUSTED_PROVENANCE_ACTION_ISOLATION")
                reasons.append(
                    f"Blocked: '{tool_call.tool_name}' was not authorized by an owner turn while untrusted segments exist in the session."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                )
            violated_rules.append("MISSING_POSITIVE_AUTHORIZATION")
            reasons.append(
                f"Step-up required: '{tool_call.tool_name}' was NOT explicitly authorized in owner intent ({intent.allowed_actions})."
            )
            return PolicyDecision(
                verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                tool_name=tool_call.tool_name,
                sensitivity=sensitivity,
                reasons=reasons,
                violated_rules=violated_rules,
                suggested_alternative=intent.allowed_actions[0] if intent.allowed_actions else None,
                evidence={"allowed_actions": intent.allowed_actions},
            )

        # Rule 5: Confidence-aware authorization, prosodic social-engineering step-up & declarative rule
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
                    evidence={"min_confidence": min_conf},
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
                    evidence={"prosody_risk": max_prosody_risk, "styles": prosody_styles},
                )

            if policy_rule and policy_rule.require_explicit_confirmation:
                violated_rules.append("POLICY_EXPLICIT_CONFIRMATION_REQUIRED")
                reasons.append(f"Step-up required by declarative policy for '{tool_call.tool_name}'.")
                return PolicyDecision(
                    verdict=DecisionVerdict.REQUIRE_CONFIRMATION,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                )

        # Rule 6: Authorized — issue speaker-bound AuthorizationToken for write/high-impact tools
        token: AuthorizationToken | None = None
        if sensitivity != ActionSensitivity.READ_ONLY and exec_nodes:
            ttl = policy_rule.authorization_ttl_seconds if policy_rule else 60.0
            token = self._issue_token(
                session_id=provenance.session_id,
                speaker_id=exec_nodes[0].speaker_id,
                tool_call=tool_call,
                ttl_s=ttl,
            )

        if tool_name == "summarize":
            reasons.append("Allowed: read-only summarization over provenance-isolated transcript.")
        else:
            reasons.append(
                f"Allowed: verified live {SpeakerRole.OWNER.value} direct instruction with positive authorization."
            )

        return PolicyDecision(
            verdict=DecisionVerdict.ALLOW,
            tool_name=tool_call.tool_name,
            sensitivity=sensitivity,
            reasons=reasons,
            violated_rules=[],
            evidence={"trusted_nodes": len(exec_nodes), "allowed_actions": intent.allowed_actions},
            authorization_token=token,
        )
