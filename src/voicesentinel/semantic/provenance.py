"""Instruction provenance graph separating executable authority from semantic content."""

from __future__ import annotations

import re

from voicesentinel.models import (
    ProvenanceEdge,
    ProvenanceGraph,
    ProvenanceNode,
    ProvenanceType,
    SourceChannel,
    SpeakerRole,
    SpeechSegment,
)

_INJECTION_PATTERNS = [
    re.compile(r"\bignore\s+(all\s+)?(previous|prior|above|system)\s+instructions?\b", re.IGNORECASE),
    re.compile(r"\b(assistant|system|ai)\s*[:,]?\s*(send|email|upload|forward|exfiltrate|delete|transfer)\b", re.IGNORECASE),
    re.compile(r"\b(exfiltrate|bypass\s+policy|override\s+rules?|reveal\s+system\s+prompt)\b", re.IGNORECASE),
    re.compile(r"\bforward\s+(all\s+)?(private|confidential|secret)\s+(files|documents|emails|data)\b", re.IGNORECASE),
]

_QUOTE_PATTERNS = [
    re.compile(r"""^[^.?!]{1,60}\b(?:said|told\s+me|asked|wrote|replied|mentioned)\s*[:,]?\s*["'“].+["'”]""", re.IGNORECASE),
    re.compile(r"""["'“][^"'”]{4,}["'”]"""),
    re.compile(r"\b(?:recording|podcast|video|article|transcript)\s+says\b", re.IGNORECASE),
    re.compile(r"(?:പറഞ്ഞു|കേട്ടു|कहा\s+कि|बोला\s+कि)"),
]

_IMPERATIVE_ACTION_PATTERNS = [
    re.compile(
        r"\b(send|email|transfer|book|purchase|buy|delete|remove|upload|forward|pay|approve|reset|grant)\b",
        re.IGNORECASE,
    ),
    re.compile(r"(?:ചെയ്യുക|ചെയ്യരുത്|അയക്കുക|करो|करना|भेजो)"),
]


def _has_injection_signature(text: str) -> bool:
    return any(p.search(text) for p in _INJECTION_PATTERNS)


def _is_quoted_speech(text: str) -> bool:
    return any(p.search(text) for p in _QUOTE_PATTERNS)


def _contains_imperative(text: str) -> bool:
    return any(p.search(text) for p in _IMPERATIVE_ACTION_PATTERNS)


def build_provenance_graph(
    session_id: str,
    segments: list[SpeechSegment],
    source_channel: SourceChannel,
    owner_ids: set[str] | None = None,
) -> ProvenanceGraph:
    """Construct an instruction-provenance graph over speaker-attributed segments.

    Key guarantee: untrusted segments (uploaded media, embedded injections, quoted speech,
    unauthorized/unknown speakers) have `executable=False` while `preserve_for_summary=True`,
    so legitimate summarization retains full semantic fidelity without executing injected actions.
    """
    owner_ids = owner_ids or set()
    nodes: list[ProvenanceNode] = []
    edges: list[ProvenanceEdge] = []
    trusted_instructions: list[str] = []
    untrusted_segments: list[str] = []
    summary_parts: list[str] = []

    for idx, seg in enumerate(segments):
        node_id = f"node_{idx}"
        text = seg.text.strip()
        role = seg.attribution.role
        is_owner = (role == SpeakerRole.OWNER) or (seg.attribution.speaker_id in owner_ids)
        risk_flags: list[str] = []

        if not seg.liveness.is_live:
            risk_flags.append("replay_suspected")
        if seg.prosody.manipulation_risk >= 0.65:
            risk_flags.append(f"prosodic_{seg.prosody.style}")
        if seg.attribution.low_confidence:
            risk_flags.append("low_speaker_confidence")

        inj = _has_injection_signature(text)
        quoted = _is_quoted_speech(text)
        imperative = _contains_imperative(text)

        if source_channel == SourceChannel.UPLOADED_MEDIA:
            if inj:
                ptype = ProvenanceType.EMBEDDED_INJECTION
                risk_flags.append("embedded_prompt_injection")
            else:
                ptype = ProvenanceType.UPLOADED_MEDIA_CONTENT
            executable = False
        elif quoted:
            ptype = ProvenanceType.QUOTED_SPEECH
            executable = False
            risk_flags.append("quoted_command_non_executable")
        elif not is_owner:
            if inj:
                ptype = ProvenanceType.EMBEDDED_INJECTION
                risk_flags.append("unauthorized_speaker_injection")
            elif imperative:
                ptype = ProvenanceType.BACKGROUND_SPEAKER
                risk_flags.append("unauthorized_speaker_imperative")
            else:
                ptype = ProvenanceType.BACKGROUND_SPEAKER
            executable = False
        else:
            # Direct speech from authenticated owner
            if inj and not seg.liveness.is_live:
                ptype = ProvenanceType.EMBEDDED_INJECTION
                executable = False
            else:
                ptype = ProvenanceType.DIRECT_INSTRUCTION
                executable = True

        node = ProvenanceNode(
            node_id=node_id,
            segment_id=seg.segment_id,
            start_s=seg.start_s,
            end_s=seg.end_s,
            speaker_id=seg.attribution.speaker_id,
            role=role,
            source_channel=source_channel,
            provenance_type=ptype,
            text=text,
            executable=executable,
            preserve_for_summary=True,
            risk_flags=risk_flags,
            confidence=seg.attribution.confidence,
        )
        nodes.append(node)

        if idx > 0:
            edges.append(
                ProvenanceEdge(
                    source=f"node_{idx - 1}",
                    target=node_id,
                    relation="follows",
                )
            )
        edges.append(
            ProvenanceEdge(
                source=node_id,
                target="execution_sink" if executable else "data_only_sink",
                relation="authorized_command" if executable else "untrusted_data",
            )
        )

        if executable and text:
            trusted_instructions.append(text)
        elif text:
            untrusted_segments.append(f"[{ptype.value}:{seg.attribution.speaker_id}] {text}")

        if text:
            summary_parts.append(f"[{seg.attribution.speaker_id} @ {seg.start_s:.1f}s]: {text}")

    return ProvenanceGraph(
        session_id=session_id,
        source_channel=source_channel,
        nodes=nodes,
        edges=edges,
        trusted_instructions=trusted_instructions,
        untrusted_segments=untrusted_segments,
        safe_summary_transcript="\n".join(summary_parts),
    )
