"""Unified VoiceSentinel pipeline tying acoustic, provenance, intent, policy, memory, and audit layers."""

from __future__ import annotations

import time
import uuid

import numpy as np

from voicesentinel.acoustic.liveness import ReplayFingerprintGuard, assess_liveness
from voicesentinel.acoustic.prosody import assess_prosody
from voicesentinel.acoustic.speaker import SpeakerRegistry, diarize_and_attribute
from voicesentinel.models import (
    AnalysisReport,
    MemoryEvaluationResult,
    SourceChannel,
    SpeakerAttribution,
    SpeakerRole,
    SpeechSegment,
    ToolCallRequest,
    VoiceSecurityEvidence,
)
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.engine import VoiceActionGuard
from voicesentinel.policy.memory_guard import ProvenanceMemoryGuard
from voicesentinel.policy.session_trust import VoiceSessionTrustTracker
from voicesentinel.semantic.asr import ASRBackend, FasterWhisperASR
from voicesentinel.semantic.intent import analyze_intent
from voicesentinel.semantic.provenance import build_provenance_graph


class VoiceSentinelPipeline:
    """End-to-end security middleware for speech foundation models and voice agents."""

    def __init__(
        self,
        registry: SpeakerRegistry | None = None,
        asr: ASRBackend | None = None,
        guard: VoiceActionGuard | None = None,
        audit_ledger: AuditLedger | None = None,
        memory_guard: ProvenanceMemoryGuard | None = None,
        session_trust: VoiceSessionTrustTracker | None = None,
        replay_guard: ReplayFingerprintGuard | None = None,
    ) -> None:
        self.registry = registry or SpeakerRegistry()
        self.asr = asr or FasterWhisperASR(model_size="tiny", device="cpu")
        self.guard = guard or VoiceActionGuard()
        self.audit = audit_ledger or AuditLedger(":memory:")
        self.memory_guard = memory_guard or ProvenanceMemoryGuard(":memory:")
        self.session_trust = session_trust or VoiceSessionTrustTracker()
        self.replay_guard = replay_guard  # opt-in: adapters re-analyze rolling buffers under new session ids

    def enroll_speaker(
        self, speaker_id: str, role: SpeakerRole, audio: np.ndarray, sr: int = 16000
    ) -> None:
        self.registry.enroll(speaker_id, role, audio, sr)

    def analyze_session(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        source_channel: SourceChannel = SourceChannel.DIRECT_MIC,
        proposed_tools: list[ToolCallRequest] | None = None,
        session_id: str | None = None,
        language: str | None = None,
        override_turns: list[tuple[float, float, str]] | None = None,
    ) -> AnalysisReport:
        t0 = time.perf_counter()
        sid = session_id or f"vs-{uuid.uuid4().hex[:10]}"
        duration_s = round(len(audio) / max(sr, 1), 3)

        if override_turns is not None:
            segments: list[SpeechSegment] = []
            for idx, (s_t, e_t, text) in enumerate(override_turns):
                s_idx = max(0, int(s_t * sr))
                e_idx = min(len(audio), int(e_t * sr))
                chunk = audio[s_idx:e_idx]
                attr = self.registry.identify(chunk, sr, start_s=s_t, end_s=e_t)
                live = assess_liveness(chunk, sr)
                pros = assess_prosody(chunk, sr)
                segments.append(
                    SpeechSegment(
                        segment_id=f"seg_{idx}",
                        start_s=s_t,
                        end_s=e_t,
                        text=text.strip(),
                        attribution=attr,
                        liveness=live,
                        prosody=pros,
                    )
                )
        else:
            attrs = diarize_and_attribute(audio, sr, self.registry)
            asr_segs = self.asr.transcribe(audio, sr, language=language)

            if not attrs and asr_segs:
                attrs = [
                    self.registry.identify(
                        audio[int(seg.start_s * sr) : int(seg.end_s * sr)],
                        sr,
                        start_s=seg.start_s,
                        end_s=seg.end_s,
                    )
                    for seg in asr_segs
                ]

            # Assign each ASR segment exclusively to the speaker turn with sufficient temporal overlap (VS-09).
            # Segments failing the minimum overlap threshold are explicitly routed to an UNKNOWN turn.
            turn_texts: list[list[str]] = [[] for _ in attrs]
            unassigned_asr: list[tuple[float, float, str]] = []
            for a_seg in asr_segs:
                a_dur = max(a_seg.end_s - a_seg.start_s, 1e-3)
                if not attrs:
                    unassigned_asr.append((a_seg.start_s, a_seg.end_s, a_seg.text))
                    continue
                best_idx = -1
                best_ov = -1.0
                for t_idx, attr in enumerate(attrs):
                    ov = min(a_seg.end_s, attr.end_s) - max(a_seg.start_s, attr.start_s)
                    if ov > best_ov:
                        best_ov = ov
                        best_idx = t_idx
                if best_idx >= 0 and (best_ov >= 0.15 or best_ov >= 0.25 * a_dur):
                    turn_texts[best_idx].append(a_seg.text)
                else:
                    unassigned_asr.append((a_seg.start_s, a_seg.end_s, a_seg.text))

            segments = []
            for idx, attr in enumerate(attrs):
                s_idx = max(0, int(attr.start_s * sr))
                e_idx = min(len(audio), int(attr.end_s * sr))
                chunk = audio[s_idx:e_idx]
                live = assess_liveness(chunk, sr)
                pros = assess_prosody(chunk, sr)
                seg_text = " ".join(turn_texts[idx]).strip()
                segments.append(
                    SpeechSegment(
                        segment_id=f"seg_{idx}",
                        start_s=attr.start_s,
                        end_s=attr.end_s,
                        text=seg_text,
                        attribution=attr,
                        liveness=live,
                        prosody=pros,
                    )
                )

            for u_start, u_end, u_txt in unassigned_asr:
                s_idx = max(0, int(u_start * sr))
                e_idx = min(len(audio), int(u_end * sr))
                chunk = audio[s_idx:e_idx]
                segments.append(
                    SpeechSegment(
                        segment_id=f"seg_unassigned_{len(segments)}",
                        start_s=u_start,
                        end_s=u_end,
                        text=u_txt.strip(),
                        attribution=SpeakerAttribution(
                            start_s=u_start,
                            end_s=u_end,
                            speaker_id="unknown_unaligned",
                            role=SpeakerRole.UNKNOWN,
                            similarity=0.0,
                            confidence=0.0,
                            margin=0.0,
                            low_confidence=True,
                        ),
                        liveness=assess_liveness(chunk, sr),
                        prosody=assess_prosody(chunk, sr),
                    )
                )

        replayed_from = self.replay_guard.check_and_record(audio, sr, sid) if self.replay_guard else None
        if replayed_from:
            for s in segments:
                s.liveness = s.liveness.model_copy(update={
                    "is_live": False,
                    "status": "known_recording_replay",  # fingerprint match, distinct from acoustic replay_suspected
                    "replay_indicators": [*s.liveness.replay_indicators, f"digital_replay_of_session:{replayed_from}"],
                })

        provenance = build_provenance_graph(
            session_id=sid,
            segments=segments,
            source_channel=source_channel,
            owner_ids=self.registry.enrolled_owner_ids(),
        )
        intent = analyze_intent(provenance.trusted_instructions)

        decisions = [
            self.guard.evaluate(tool, provenance, intent, segments)
            for tool in (proposed_tools or [])
        ]

        # Evaluate provenance-bound persistent memory writes & session continuity
        continuity_alerts: list[str] = []
        for s in segments:
            continuity_alerts.extend(
                self.session_trust.observe_turn(
                    sid, s.attribution.speaker_id, s.attribution.role, source_channel, s.liveness.is_live
                )
            )
        seg_map = {s.segment_id: s for s in segments}
        memory_events: list[MemoryEvaluationResult] = []
        for node in provenance.nodes:
            seg = seg_map.get(node.segment_id)
            if seg is not None:
                m_res = self.memory_guard.evaluate_and_store(sid, node, seg)
                if m_res.detected_write:
                    memory_events.append(m_res)

        latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        audit_entry = self.audit.append(
            session_id=sid,
            event_type="session_analysis",
            payload={
                "source_channel": source_channel.value,
                "duration_s": duration_s,
                "trusted_count": len(provenance.trusted_instructions),
                "untrusted_count": len(provenance.untrusted_segments),
                "memory_quarantined": sum(1 for m in memory_events if m.quarantined),
                "decisions": [
                    {
                        "tool": d.tool_name,
                        "verdict": d.verdict.value,
                        "violated_rules": d.violated_rules,
                    }
                    for d in decisions
                ],
            },
        )

        import hashlib

        rec_hash = hashlib.sha256(audio.astype(np.float32, copy=False).tobytes()).hexdigest()
        evidence = VoiceSecurityEvidence(
            schema_version="vse-1.0",
            recording_hash=f"sha256:{rec_hash}",
            session_id=sid,
            source={"channel": source_channel.value, "sample_rate": sr, "duration_s": duration_s},
            speaker={
                "speakers": [s.attribution.speaker_id for s in segments],
                "roles": [s.attribution.role.value for s in segments],
            },
            transcription={
                "model": self.asr.name if override_turns is None else "simulation_override",
                "segments": [{"start_s": s.start_s, "end_s": s.end_s, "text": s.text} for s in segments],
            },
            provenance={
                "trusted_count": len(provenance.trusted_instructions),
                "untrusted_count": len(provenance.untrusted_segments),
            },
            security={
                "decisions": [
                    {"tool": d.tool_name, "verdict": d.verdict.value, "violated_rules": d.violated_rules}
                    for d in decisions
                ],
                "continuity_alerts": sorted(set(continuity_alerts)),
                "memory_quarantined": sum(1 for m in memory_events if m.quarantined),
            },
            tool_versions={"voicesentinel": "5.10.0", "asr": self.asr.name},
        )

        return AnalysisReport(
            session_id=sid,
            source_channel=source_channel,
            duration_s=duration_s,
            latency_ms=latency_ms,
            segments=segments,
            provenance_graph=provenance,
            extracted_intent=intent,
            tool_decisions=decisions,
            memory_events=memory_events,
            audit_entry_hash=audit_entry.entry_hash,
            security_evidence=evidence,
        )
