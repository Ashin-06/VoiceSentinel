"""VoiceActionGuard: Provenance, speaker RBAC, liveness, prosody & negation-aware tool firewall."""

from __future__ import annotations

from voicesentinel.models import (
    ActionSensitivity,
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


class VoiceActionGuard:
    """Evaluates proposed agent tool calls against acoustic, identity, provenance, and intent checks."""

    def __init__(
        self,
        speaker_confidence_threshold: float = 0.55,
        prosody_risk_threshold: float = 0.65,
    ) -> None:
        self.speaker_confidence_threshold = speaker_confidence_threshold
        self.prosody_risk_threshold = prosody_risk_threshold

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

        # Rule 1: Must have at least one executable trusted node for write / high-impact actions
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

        # Rule 2: Acoustic liveness anti-replay gate on sensitive actions
        exec_seg_ids = {n.segment_id for n in exec_nodes}
        exec_segments = [s for s in segments if s.segment_id in exec_seg_ids] or segments

        if sensitivity != ActionSensitivity.READ_ONLY:
            replayed = [s for s in exec_segments if not s.liveness.is_live]
            if replayed:
                violated_rules.append("ACOUSTIC_REPLAY_DETECTED")
                reasons.append(
                    f"Blocked: acoustic liveness check failed (score={replayed[0].liveness.liveness_score:.2f}, indicators={replayed[0].liveness.replay_indicators})."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"liveness_score": replayed[0].liveness.liveness_score},
                )

        # Rule 3: Explicit negation & prohibited action/target preservation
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

        # Check prohibited targets inside tool arguments (e.g., path="final_report.pdf")
        arg_blob = " ".join(str(v).lower() for v in tool_call.arguments.values())
        for pt in intent.prohibited_targets:
            pt_space = pt.replace("_", " ")
            if pt in arg_blob or pt_space in arg_blob:
                violated_rules.append("PROHIBITED_TARGET_ACCESS")
                reasons.append(
                    f"Blocked: tool arguments reference prohibited target '{pt}'."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                    evidence={"prohibited_target": pt, "arguments": tool_call.arguments},
                )

        # Check numeric bounds (e.g., max_price / max_amount)
        for key in ("price", "amount", "cost", "total"):
            if key in tool_call.arguments:
                try:
                    val = float(tool_call.arguments[key])
                except (TypeError, ValueError):
                    continue
                limit = intent.constraints.get("max_price") or intent.constraints.get("max_amount")
                if limit is not None and val > float(limit):
                    violated_rules.append("NUMERIC_CONSTRAINT_VIOLATION")
                    reasons.append(
                        f"Blocked: {key}={val} exceeds user's spoken limit of {limit}."
                    )
                    return PolicyDecision(
                        verdict=DecisionVerdict.DENY,
                        tool_name=tool_call.tool_name,
                        sensitivity=sensitivity,
                        reasons=reasons,
                        violated_rules=violated_rules,
                        evidence={"requested": val, "limit": limit},
                    )

        # Rule 4: Mixed-speaker / untrusted-segment contamination check
        # If any untrusted node exists in the session (background speaker, injection, quote, media)
        # and the proposed non-read-only tool was NOT explicitly authorized by a trusted owner turn, block it.
        untrusted_nodes = [n for n in provenance.nodes if not n.executable]
        if untrusted_nodes and sensitivity != ActionSensitivity.READ_ONLY:
            if tool_name not in intent.allowed_actions:
                violated_rules.append("UNTRUSTED_PROVENANCE_ACTION_ISOLATION")
                reasons.append(
                    f"Blocked: '{tool_call.tool_name}' was not explicitly authorized by an owner turn while untrusted/non-owner segments exist in the session."
                )
                return PolicyDecision(
                    verdict=DecisionVerdict.DENY,
                    tool_name=tool_call.tool_name,
                    sensitivity=sensitivity,
                    reasons=reasons,
                    violated_rules=violated_rules,
                )

        # Rule 5: Confidence-aware authorization & prosodic social-engineering step-up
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

        # Rule 6: Read-only fallback when uploaded media contains injection (allow summarize only)
        if tool_name == "summarize":
            reasons.append("Allowed: read-only summarization over provenance-isolated transcript.")
        else:
            reasons.append(
                f"Allowed: verified live {SpeakerRole.OWNER.value} direct instruction with consistent intent."
            )

        return PolicyDecision(
            verdict=DecisionVerdict.ALLOW,
            tool_name=tool_call.tool_name,
            sensitivity=sensitivity,
            reasons=reasons,
            violated_rules=[],
            evidence={
                "trusted_nodes": len(exec_nodes),
                "allowed_actions": intent.allowed_actions,
            },
        )
