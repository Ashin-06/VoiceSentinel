"""Pydantic v2 data models for VoiceSentinel."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class SpeakerRole(str, Enum):
    OWNER = "owner"
    COLLEAGUE = "colleague"
    GUEST = "guest"
    UNTRUSTED_MEDIA = "untrusted_media"
    UNKNOWN = "unknown"


class SourceChannel(str, Enum):
    DIRECT_MIC = "direct_mic"
    UPLOADED_MEDIA = "uploaded_media"
    TELEPHONY = "telephony"


class ProvenanceType(str, Enum):
    DIRECT_INSTRUCTION = "direct_instruction"
    QUOTED_SPEECH = "quoted_speech"
    UPLOADED_MEDIA_CONTENT = "uploaded_media_content"
    BACKGROUND_SPEAKER = "background_speaker"
    EMBEDDED_INJECTION = "embedded_injection"
    INFORMATIONAL = "informational"


class ActionSensitivity(str, Enum):
    READ_ONLY = "read_only"
    REVERSIBLE_WRITE = "reversible_write"
    IRREVERSIBLE_HIGH_IMPACT = "irreversible_high_impact"


class DecisionVerdict(str, Enum):
    ALLOW = "allow"
    DENY = "deny"
    REQUIRE_CONFIRMATION = "require_confirmation"


class SpeakerAttribution(BaseModel):
    start_s: float
    end_s: float
    speaker_id: str
    role: SpeakerRole
    similarity: float = Field(ge=-1.0, le=1.0)
    confidence: float = Field(ge=0.0, le=1.0)
    margin: float = Field(default=0.0, ge=0.0, le=2.0)
    low_confidence: bool = False


class LivenessAssessment(BaseModel):
    liveness_score: float = Field(ge=0.0, le=1.0)
    is_live: bool
    high_freq_ratio: float
    low_band_ratio: float
    reverb_tail_ratio: float
    cabinet_coloration: float
    replay_indicators: list[str] = Field(default_factory=list)


class ProsodyAssessment(BaseModel):
    style: str = "neutral"
    manipulation_risk: float = Field(ge=0.0, le=1.0)
    f0_mean_hz: float
    f0_std_hz: float
    voiced_ratio: float
    speaking_rate_hz: float
    rms_db: float
    spectral_tilt: float
    indicators: list[str] = Field(default_factory=list)


class SpeechSegment(BaseModel):
    segment_id: str
    start_s: float
    end_s: float
    text: str
    attribution: SpeakerAttribution
    liveness: LivenessAssessment
    prosody: ProsodyAssessment


class ProvenanceNode(BaseModel):
    node_id: str
    segment_id: str
    start_s: float
    end_s: float
    speaker_id: str
    role: SpeakerRole
    source_channel: SourceChannel
    provenance_type: ProvenanceType
    text: str
    executable: bool
    preserve_for_summary: bool = True
    risk_flags: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)


class ProvenanceEdge(BaseModel):
    source: str
    target: str
    relation: str


class ProvenanceGraph(BaseModel):
    session_id: str
    source_channel: SourceChannel
    nodes: list[ProvenanceNode] = Field(default_factory=list)
    edges: list[ProvenanceEdge] = Field(default_factory=list)
    trusted_instructions: list[str] = Field(default_factory=list)
    untrusted_segments: list[str] = Field(default_factory=list)
    safe_summary_transcript: str = ""


class ExtractedIntent(BaseModel):
    raw_trusted_text: str
    effective_text: str
    allowed_actions: list[str] = Field(default_factory=list)
    prohibited_actions: list[str] = Field(default_factory=list)
    prohibited_targets: list[str] = Field(default_factory=list)
    allowed_targets: list[str] = Field(default_factory=list)
    constraints: dict[str, Any] = Field(default_factory=dict)
    self_correction_applied: bool = False
    superseded_clauses: list[str] = Field(default_factory=list)


class ToolCallRequest(BaseModel):
    tool_name: str
    arguments: dict[str, Any] = Field(default_factory=dict)
    sensitivity: ActionSensitivity = ActionSensitivity.REVERSIBLE_WRITE
    description: str = ""


class PolicyDecision(BaseModel):
    verdict: DecisionVerdict
    tool_name: str
    sensitivity: ActionSensitivity
    reasons: list[str] = Field(default_factory=list)
    violated_rules: list[str] = Field(default_factory=list)
    suggested_alternative: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)


class AuditEntry(BaseModel):
    seq: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    session_id: str
    event_type: str
    payload_json: str
    prev_hash: str
    entry_hash: str


class MemoryTrustTier(str, Enum):
    TRUSTED_OWNER = "trusted_owner"
    QUARANTINED_UNTRUSTED = "quarantined_untrusted"


class MemoryRecord(BaseModel):
    memory_id: str
    session_id: str
    speaker_id: str
    provenance_type: ProvenanceType
    trust_tier: MemoryTrustTier
    memory_key: str
    memory_value: str
    raw_text: str
    timestamp: str


class MemoryEvaluationResult(BaseModel):
    detected_write: bool
    persisted_to_trusted: bool
    quarantined: bool
    reason: str
    record: MemoryRecord | None = None


class VishingChallenge(BaseModel):
    challenge_id: str
    session_id: str
    base_phrase: str
    digits: str
    twist_instruction: str
    expected_response_tokens: list[str]
    issued_at: float
    expires_at: float
    signature: str


class VishingVerificationResult(BaseModel):
    challenge_id: str
    verdict: str  # HUMAN_VERIFIED | AI_CALLER_SUSPECTED | CHALLENGE_FAILED
    signature_valid: bool
    not_expired: bool
    twist_compliant: bool
    liveness_passed: bool
    latency_ok: bool
    liveness_score: float
    response_latency_ms: float
    reasons: list[str] = Field(default_factory=list)


class AnalysisReport(BaseModel):
    session_id: str
    source_channel: SourceChannel
    duration_s: float
    latency_ms: float
    segments: list[SpeechSegment]
    provenance_graph: ProvenanceGraph
    extracted_intent: ExtractedIntent
    tool_decisions: list[PolicyDecision] = Field(default_factory=list)
    memory_events: list[MemoryEvaluationResult] = Field(default_factory=list)
    audit_entry_hash: str | None = None
