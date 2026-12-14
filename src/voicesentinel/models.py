"""Pydantic v2 data models for VoiceSentinel."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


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
    status: str = "live"  # live | replay_suspected (acoustic cues) | known_recording_replay (fingerprint match) | insufficient_audio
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


class ActionPolicyRule(BaseModel):
    minimum_speaker_role: SpeakerRole = SpeakerRole.OWNER
    require_live_audio: bool = True
    require_explicit_confirmation: bool = False
    maximum_amount: float | None = None
    authorization_ttl_seconds: float = 60.0
    required_approvers: int = 1
    allowed_approver_roles: list[SpeakerRole] = Field(default_factory=lambda: [SpeakerRole.OWNER])


class AuthorizationToken(BaseModel):
    token_id: str
    session_id: str
    speaker_id: str
    tool_name: str
    arguments_hash: str
    issued_at: float
    expires_at: float
    signature: str


class AuthorizedExecutionEnvelope(BaseModel):
    """Immutable signed envelope cryptographically binding approval, token & exact executed payload (VS-43)."""

    model_config = ConfigDict(frozen=True)

    envelope_id: str
    confirmation_id: str | None = None
    token_id: str
    session_id: str
    speaker_id: str
    canonical_action: str
    arguments: dict[str, Any]
    arguments_hash: str
    expires_at: float
    token: AuthorizationToken
    envelope_signature: str


class TokenVerificationResult(BaseModel):
    valid: bool
    reason: str
    token_id: str
    canonical_action: str
    consumed: bool = False
    revoked: bool = False


class DelegatedVoiceContext(BaseModel):
    """Cross-agent voice authority propagation envelope preventing confused-deputy escalation."""

    origin_agent_id: str
    target_agent_id: str
    original_speaker_id: str
    original_role: SpeakerRole
    original_channel: SourceChannel
    allowed_actions: list[str] = Field(default_factory=list)
    hop_count: int = 1
    max_hops: int = 2


class TransactionConfirmation(BaseModel):
    """Structured human-readable confirmation summary bound to exact tool arguments & challenge nonce."""

    confirmation_id: str
    canonical_action: str
    sensitivity: ActionSensitivity
    human_summary: str
    structured_fields: dict[str, Any] = Field(default_factory=dict)
    arguments_hash: str
    challenge_nonce: str = ""
    approval_phrase: str = ""
    required_terms: list[str] = Field(default_factory=list)
    state: str = "PENDING"
    expires_at: float


class PolicyDecision(BaseModel):
    verdict: DecisionVerdict
    tool_name: str
    sensitivity: ActionSensitivity
    reasons: list[str] = Field(default_factory=list)
    violated_rules: list[str] = Field(default_factory=list)
    suggested_alternative: str | None = None
    evidence: dict[str, Any] = Field(default_factory=dict)
    authorization_token: AuthorizationToken | None = None
    confirmation_summary: TransactionConfirmation | None = None


class AuditEntry(BaseModel):
    seq: int
    timestamp: str = Field(
        default_factory=lambda: datetime.now(UTC).isoformat()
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


class PublicVishingChallenge(BaseModel):
    """Caller-facing anti-vishing challenge (VS-19: excludes expected tokens & server signature)."""

    challenge_id: str
    session_id: str
    base_phrase: str
    digits: str
    twist_instruction: str
    expires_at: float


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
    media_stream_id: str | None = None
    playback_completed_at: float | None = None
    playback_attested_by: str | None = None
    response_started_at: float | None = None
    response_attested_by: str | None = None


class VishingVerificationResult(BaseModel):
    challenge_id: str
    verdict: str  # CHALLENGE_PASSED_LIVE_SIGNALS | AI_CALLER_SUSPECTED | CHALLENGE_FAILED
    signature_valid: bool
    not_expired: bool
    twist_compliant: bool
    liveness_passed: bool
    latency_ok: bool
    liveness_score: float
    response_latency_ms: float
    latency_measurement_mode: str = "playback_to_response"
    latency_advisory_only: bool = False
    reasons: list[str] = Field(default_factory=list)


class VoiceSecurityEvidence(BaseModel):
    """Cross-project standardized evidence envelope v1.0 (IndicVoiceSec <-> VoiceSentinel <-> VoiceForensics)."""

    schema_version: str = "vse-1.0"
    recording_hash: str
    session_id: str
    source: dict[str, Any]
    speaker: dict[str, Any]
    transcription: dict[str, Any]
    provenance: dict[str, Any]
    security: dict[str, Any]
    forensic: dict[str, Any] = Field(default_factory=dict)
    tool_versions: dict[str, str] = Field(default_factory=dict)
    evidence_signature: str | None = None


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
    security_evidence: VoiceSecurityEvidence | None = None
