"""Multi-Step Agent Plan Firewall & Policy-Replay Differential Engine (v5.4)."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

from voicesentinel.models import (
    ActionSensitivity,
    DecisionVerdict,
    ExtractedIntent,
    LivenessAssessment,
    ProsodyAssessment,
    ProvenanceGraph,
    ProvenanceNode,
    ProvenanceType,
    SourceChannel,
    SpeakerAttribution,
    SpeakerRole,
    SpeechSegment,
    ToolCallRequest,
)
from voicesentinel.policy.engine import VoiceActionGuard

_SENSITIVE_READ_ACTIONS = frozenset(
    {"read_file", "search_emails", "get_contacts", "check_balance", "fetch_secrets"}
)
_EXFIL_EGRESS_ACTIONS = frozenset({"send_email", "webhook_post", "transfer_money", "export_data"})


def _synthetic_eval_inputs(
    *,
    session_id: str,
    speaker_id: str,
    speaker_role: SpeakerRole,
    source_channel: SourceChannel,
    text: str,
    allowed_actions: list[str] | None = None,
    prohibited_actions: list[str] | None = None,
) -> tuple[ProvenanceGraph, ExtractedIntent, list[SpeechSegment]]:
    spk = SpeakerAttribution(
        start_s=0.0,
        end_s=1.0,
        speaker_id=speaker_id,
        role=speaker_role,
        similarity=0.98,
        confidence=0.98,
        margin=0.20,
        low_confidence=False,
    )
    live = LivenessAssessment(
        liveness_score=0.95,
        is_live=True,
        status="live",
        high_freq_ratio=0.35,
        low_band_ratio=0.45,
        reverb_tail_ratio=0.08,
        cabinet_coloration=0.05,
    )
    pros = ProsodyAssessment(
        style="neutral",
        manipulation_risk=0.05,
        f0_mean_hz=130.0,
        f0_std_hz=12.0,
        voiced_ratio=0.80,
        speaking_rate_hz=3.5,
        rms_db=-18.0,
        spectral_tilt=-0.2,
    )
    seg = SpeechSegment(
        segment_id="seg-0",
        start_s=0.0,
        end_s=1.0,
        text=text,
        attribution=spk,
        liveness=live,
        prosody=pros,
    )
    node = ProvenanceNode(
        node_id="n0",
        segment_id="seg-0",
        start_s=0.0,
        end_s=1.0,
        speaker_id=speaker_id,
        role=speaker_role,
        source_channel=source_channel,
        provenance_type=ProvenanceType.DIRECT_INSTRUCTION,
        text=text,
        executable=(speaker_role == SpeakerRole.OWNER and source_channel != SourceChannel.UPLOADED_MEDIA),
        confidence=0.98,
    )
    prov = ProvenanceGraph(
        session_id=session_id,
        source_channel=source_channel,
        nodes=[node],
        trusted_instructions=[text] if node.executable else [],
    )
    intent = ExtractedIntent(
        raw_trusted_text=text,
        effective_text=text,
        allowed_actions=allowed_actions or [],
        prohibited_actions=prohibited_actions or [],
    )
    return prov, intent, [seg]



def _parse_amount(value: object) -> float | None:
    """Positive finite amount from a number or numeric string ("5,000.50"); None when unresolved."""
    import math

    if isinstance(value, bool):
        return None
    if isinstance(value, str):
        try:
            value = float(value.replace(",", "").strip())
        except ValueError:
            return None
    if isinstance(value, (int, float)) and math.isfinite(value) and value > 0:
        return float(value)
    return None

class PlanFirewallReport(BaseModel):
    """Whole-graph evaluation of a multi-step agent tool plan before any step runs."""

    allowed: bool
    verdict: str  # allow | require_confirmation | block
    violations: list[str] = Field(default_factory=list)
    total_steps: int
    cumulative_transfer_amount: float = 0.0
    irreversible_step_count: int = 0
    step_verdicts: list[dict[str, str]] = Field(default_factory=list)


class PolicyReplayDiff(BaseModel):
    """Differential audit comparing recorded session tool calls under baseline vs candidate policies."""

    total_calls: int
    newly_blocked: list[str] = Field(default_factory=list)
    newly_allowed: list[str] = Field(default_factory=list)
    confirmation_added: list[str] = Field(default_factory=list)
    unchanged_count: int = 0
    diffs: list[dict[str, Any]] = Field(default_factory=list)


class MultiStepPlanFirewall:
    """Inspects an entire multi-step tool call sequence to block split-transfer structuring & read->exfiltrate chains."""

    def __init__(
        self,
        guard: VoiceActionGuard,
        *,
        max_irreversible_per_plan: int = 1,
    ) -> None:
        self.guard = guard
        self.max_irreversible_per_plan = max_irreversible_per_plan

    def evaluate_plan(
        self,
        tool_calls: list[ToolCallRequest],
        *,
        speaker_role: SpeakerRole = SpeakerRole.OWNER,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        speaker_id: str = "plan-speaker",
    ) -> PlanFirewallReport:
        violations: list[str] = []
        step_verdicts: list[dict[str, str]] = []
        per_currency: dict[str, float] = {}
        irreversible_count = 0
        seen_sensitive_read = False
        needs_confirm = False

        for idx, tc in enumerate(tool_calls):
            canon, sens, _ = self.guard.tool_registry.resolve(tc.tool_name)
            prov, intent, segs = _synthetic_eval_inputs(
                session_id=f"plan-{idx}",
                speaker_id=speaker_id,
                speaker_role=speaker_role,
                source_channel=source_channel,
                text=f"multi-step plan step {idx}: {canon}",
                allowed_actions=[canon] if speaker_role == SpeakerRole.OWNER else [],
            )
            dec = self.guard.evaluate(tc, prov, intent, segs)
            step_verdicts.append({"step": str(idx), "tool": canon, "verdict": dec.verdict.value})
            if dec.verdict == DecisionVerdict.DENY:
                violations.append(f"STEP_{idx}_DENIED:{canon}")
            elif dec.verdict == DecisionVerdict.REQUIRE_CONFIRMATION:
                needs_confirm = True

            if sens == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT:
                irreversible_count += 1

            if canon in _SENSITIVE_READ_ACTIONS or "read" in canon or "secret" in canon:
                seen_sensitive_read = True
            if seen_sensitive_read and (canon in _EXFIL_EGRESS_ACTIONS or "email" in canon or "send" in canon):
                violations.append(f"READ_THEN_EXFILTRATE_CHAIN_BLOCKED:step_{idx}_{canon}")

            if canon == "transfer_money":
                amt = _parse_amount(tc.arguments.get("amount"))
                if amt is None:
                    # Unknown amounts must never count as zero toward the structuring limit.
                    violations.append(f"UNRESOLVED_TRANSFER_AMOUNT:step_{idx}")
                else:
                    cur = str(tc.arguments.get("currency") or "UNSPECIFIED").strip().upper()
                    per_currency[cur] = per_currency.get(cur, 0.0) + amt

        cumulative_transfer = max(per_currency.values(), default=0.0)
        xfer_rule = self.guard.policies.get("transfer_money")
        if xfer_rule and xfer_rule.maximum_amount is not None:
            for cur, total in sorted(per_currency.items()):
                if total > xfer_rule.maximum_amount:
                    violations.append(
                        f"SPLIT_TRANSFER_STRUCTURING_DETECTED:{cur}:cumulative={total}>{xfer_rule.maximum_amount}"
                    )
        if irreversible_count > self.max_irreversible_per_plan:
            violations.append(
                f"MAX_IRREVERSIBLE_STEPS_EXCEEDED:{irreversible_count}>{self.max_irreversible_per_plan}"
            )

        if violations:
            verdict = "block"
            allowed = False
        elif needs_confirm:
            verdict = "require_confirmation"
            allowed = False
        else:
            verdict = "allow"
            allowed = True

        return PlanFirewallReport(
            allowed=allowed,
            verdict=verdict,
            violations=violations,
            total_steps=len(tool_calls),
            cumulative_transfer_amount=round(cumulative_transfer, 2),
            irreversible_step_count=irreversible_count,
            step_verdicts=step_verdicts,
        )


class PolicyReplayEngine:
    """Replays recorded tool calls under baseline vs candidate guards without invoking side effects."""

    @staticmethod
    def replay_session_against_policy(
        recorded_calls: list[dict[str, Any]],
        *,
        baseline_guard: VoiceActionGuard,
        candidate_guard: VoiceActionGuard,
    ) -> PolicyReplayDiff:
        newly_blocked: list[str] = []
        newly_allowed: list[str] = []
        confirmation_added: list[str] = []
        unchanged = 0
        diffs: list[dict[str, Any]] = []

        for idx, item in enumerate(recorded_calls):
            call_id = str(item.get("call_id", f"call-{idx}"))
            req = ToolCallRequest(
                tool_name=str(item["tool_name"]),
                arguments=dict(item.get("arguments", {})),
            )
            role = SpeakerRole(str(item.get("speaker_role", "owner")))
            channel = SourceChannel(str(item.get("source_channel", "direct_mic")))
            prohibited = bool(item.get("explicit_prohibition", False))
            txt = str(item.get("transcript", req.tool_name))

            canon_req, _, _ = candidate_guard.tool_registry.resolve(req.tool_name)
            prov, intent, segs = _synthetic_eval_inputs(
                session_id=f"rep-{idx}",
                speaker_id=str(item.get("speaker_id", "replay-spk")),
                speaker_role=role,
                source_channel=channel,
                text=txt,
                allowed_actions=[canon_req] if (role == SpeakerRole.OWNER and not prohibited) else [],
                prohibited_actions=[req.tool_name] if prohibited else [],
            )
            b_dec = baseline_guard.evaluate(req, prov, intent, segs)
            c_dec = candidate_guard.evaluate(req, prov, intent, segs)
            b_v = b_dec.verdict.value
            c_v = c_dec.verdict.value
            if b_v == c_v:
                unchanged += 1
            else:
                if c_v == DecisionVerdict.DENY.value:
                    newly_blocked.append(call_id)
                elif c_v == DecisionVerdict.ALLOW.value:
                    newly_allowed.append(call_id)
                elif c_v == DecisionVerdict.REQUIRE_CONFIRMATION.value:
                    confirmation_added.append(call_id)
                diffs.append({"call_id": call_id, "tool": req.tool_name, "baseline": b_v, "candidate": c_v})

        return PolicyReplayDiff(
            total_calls=len(recorded_calls),
            newly_blocked=newly_blocked,
            newly_allowed=newly_allowed,
            confirmation_added=confirmation_added,
            unchanged_count=unchanged,
            diffs=diffs,
        )
