"""Acoustic speaker embedding extraction, enrollment registry, and diarization."""

from __future__ import annotations

import itertools

import librosa
import numpy as np

from voicesentinel.acoustic.vad import segment_speech
from voicesentinel.models import SpeakerAttribution, SpeakerRole


def extract_speaker_embedding(audio: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Extract an L2-normalized speaker identity embedding from audio.

    Combines MFCC (20) mean/std, delta MFCC mean/std, spectral contrast (7) mean/std,
    spectral centroid/rolloff statistics, and voiced F0 pitch quantiles.
    """
    y = audio.astype(np.float32, copy=False)
    if len(y) < int(0.15 * sr):
        y = np.pad(y, (0, max(0, int(0.25 * sr) - len(y))))

    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=20, n_fft=512, hop_length=160)
    delta = librosa.feature.delta(mfcc, width=5) if mfcc.shape[1] >= 5 else np.zeros_like(mfcc)
    contrast = librosa.feature.spectral_contrast(
        y=y, sr=sr, n_fft=512, hop_length=160, fmin=100.0, n_bands=6
    )
    centroid = librosa.feature.spectral_centroid(y=y, sr=sr, n_fft=512, hop_length=160)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr, n_fft=512, hop_length=160)

    # F0 contour normalized by 400 Hz so pitch carries speaker timbre without dominating norm
    f0 = librosa.yin(y, fmin=60.0, fmax=420.0, sr=sr, frame_length=1024, hop_length=256)
    rms = librosa.feature.rms(y=y, frame_length=512, hop_length=256)[0]
    min_len = min(len(f0), len(rms))
    voiced = f0[:min_len][(rms[:min_len] > 0.01) & (f0[:min_len] > 65.0) & (f0[:min_len] < 400.0)]
    if len(voiced) >= 3:
        f0_stats = np.array(
            [
                np.mean(voiced) / 300.0,
                np.std(voiced) / 100.0,
                np.percentile(voiced, 25) / 300.0,
                np.percentile(voiced, 75) / 300.0,
            ],
            dtype=np.float32,
        )
    else:
        f0_stats = np.zeros(4, dtype=np.float32)

    # Drop c0 (overall loudness) for channel-invariant speaker timbre, weight formants/MFCCs
    mfcc_timbre = mfcc[1:]
    delta_timbre = delta[1:]
    feat = np.concatenate(
        [
            np.mean(mfcc_timbre, axis=1) / 25.0,
            np.std(mfcc_timbre, axis=1) / 25.0,
            np.mean(delta_timbre, axis=1) / 5.0,
            np.mean(contrast, axis=1) / 30.0,
            np.std(contrast, axis=1) / 20.0,
            np.array(
                [
                    np.mean(centroid) / 4000.0,
                    np.std(centroid) / 2000.0,
                    np.mean(rolloff) / 6000.0,
                ],
                dtype=np.float32,
            ),
            f0_stats * 2.5,
        ]
    ).astype(np.float32)

    norm = float(np.linalg.norm(feat))
    if norm > 1e-8:
        feat /= norm
    return feat


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-8:
        return 0.0
    return float(np.clip(np.dot(a, b) / denom, -1.0, 1.0))


class SpeakerRegistry:
    """Enrolled speaker gallery with cosine-similarity scoring & confidence margin."""

    def __init__(self) -> None:
        self._profiles: dict[str, tuple[SpeakerRole, list[np.ndarray]]] = {}

    def enroll(
        self,
        speaker_id: str,
        role: SpeakerRole,
        audio: np.ndarray,
        sr: int = 16000,
        allow_role_change: bool = False,
    ) -> None:
        emb = extract_speaker_embedding(audio, sr)
        if speaker_id not in self._profiles:
            self._profiles[speaker_id] = (role, [emb])
        else:
            existing_role, embs = self._profiles[speaker_id]
            if existing_role != role and not allow_role_change:
                raise ValueError(
                    f"Refusing silent role escalation/change for '{speaker_id}' ({existing_role.value} -> {role.value}); pass allow_role_change=True explicitly."
                )
            embs.append(emb)
            self._profiles[speaker_id] = (role, embs)

    def enrolled_owner_ids(self) -> set[str]:
        return {sid for sid, (role, _) in self._profiles.items() if role == SpeakerRole.OWNER}

    def list_speakers(self) -> list[dict[str, str]]:
        return [
            {"speaker_id": sid, "role": role.value, "utterances": str(len(embs))}
            for sid, (role, embs) in self._profiles.items()
        ]

    def _centroid(self, embs: list[np.ndarray]) -> np.ndarray:
        c = np.mean(np.stack(embs, axis=0), axis=0)
        n = float(np.linalg.norm(c))
        return c / n if n > 1e-8 else c

    def identify(
        self,
        audio: np.ndarray,
        sr: int = 16000,
        start_s: float = 0.0,
        end_s: float | None = None,
        threshold: float = 0.90,
        low_conf_margin: float = 0.05,
    ) -> SpeakerAttribution:
        if end_s is None:
            end_s = round(len(audio) / sr, 3)

        if not self._profiles:
            return SpeakerAttribution(
                start_s=start_s,
                end_s=end_s,
                speaker_id="unknown",
                role=SpeakerRole.UNKNOWN,
                similarity=0.0,
                confidence=0.0,
                margin=0.0,
                low_confidence=True,
            )

        emb = extract_speaker_embedding(audio, sr)
        scored: list[tuple[float, str, SpeakerRole]] = []
        for sid, (role, embs) in self._profiles.items():
            sim = cosine_similarity(emb, self._centroid(embs))
            scored.append((sim, sid, role))
        scored.sort(key=lambda x: x[0], reverse=True)

        best_sim, best_id, best_role = scored[0]
        second_sim = scored[1][0] if len(scored) > 1 else 0.0
        margin = max(0.0, best_sim - second_sim)

        # Calibrated confidence from similarity above threshold + inter-speaker margin
        conf = float(np.clip((best_sim - 0.40) / 0.55, 0.0, 1.0))
        if len(scored) > 1 and margin < low_conf_margin:
            conf *= 0.72

        if best_sim < threshold:
            return SpeakerAttribution(
                start_s=start_s,
                end_s=end_s,
                speaker_id="unknown",
                role=SpeakerRole.UNKNOWN,
                similarity=round(best_sim, 4),
                confidence=round(conf, 4),
                margin=round(margin, 4),
                low_confidence=True,
            )

        low_conf = (best_sim < (threshold + 0.06)) or (len(scored) > 1 and margin < low_conf_margin)
        return SpeakerAttribution(
            start_s=start_s,
            end_s=end_s,
            speaker_id=best_id,
            role=best_role,
            similarity=round(best_sim, 4),
            confidence=round(conf, 4),
            margin=round(margin, 4),
            low_confidence=low_conf,
        )


def diarize_and_attribute(
    audio: np.ndarray,
    sr: int,
    registry: SpeakerRegistry,
    window_s: float = 1.2,
    hop_s: float = 0.4,
    change_sim_threshold: float = 0.80,
) -> list[SpeakerAttribution]:
    """Run VAD + sliding-window speaker-change detection and attribute each turn."""
    vad_regions = segment_speech(audio, sr)
    if not vad_regions:
        return []

    final_turns: list[SpeakerAttribution] = []
    win_samples = int(window_s * sr)
    hop_samples = int(hop_s * sr)

    for seg_start_s, seg_end_s in vad_regions:
        s_idx = int(seg_start_s * sr)
        e_idx = int(seg_end_s * sr)
        seg_len = e_idx - s_idx

        if seg_len <= int(1.8 * sr):
            sub_audio = audio[s_idx:e_idx]
            final_turns.append(registry.identify(sub_audio, sr, seg_start_s, seg_end_s))
            continue

        # Sliding-window embedding trajectory to detect mid-segment speaker interruptions
        win_embs: list[tuple[int, np.ndarray]] = []
        pos = s_idx
        while pos + int(0.6 * sr) <= e_idx:
            w_end = min(e_idx, pos + win_samples)
            win_embs.append((pos, extract_speaker_embedding(audio[pos:w_end], sr)))
            if w_end == e_idx:
                break
            pos += hop_samples

        split_points = [s_idx]
        for idx in range(1, len(win_embs)):
            prev_emb = win_embs[idx - 1][1]
            curr_emb = win_embs[idx][1]
            if cosine_similarity(prev_emb, curr_emb) < change_sim_threshold:
                candidate = win_embs[idx][0]
                if candidate - split_points[-1] >= int(0.75 * sr):
                    split_points.append(candidate)
        split_points.append(e_idx)

        # Merge adjacent sub-segments attributed to the exact same speaker
        raw_attrs: list[SpeakerAttribution] = []
        for a, b in itertools.pairwise(split_points):
            if b - a < int(0.25 * sr):
                continue
            attr = registry.identify(audio[a:b], sr, round(a / sr, 3), round(b / sr, 3))
            if raw_attrs and raw_attrs[-1].speaker_id == attr.speaker_id:
                prev = raw_attrs[-1]
                merged_audio = audio[int(prev.start_s * sr) : b]
                raw_attrs[-1] = registry.identify(merged_audio, sr, prev.start_s, round(b / sr, 3))
            else:
                raw_attrs.append(attr)

        final_turns.extend(raw_attrs)

    # Merge consecutive VAD turns attributed to the same speaker across short pauses (<= 0.65s)
    merged_turns: list[SpeakerAttribution] = []
    for turn in final_turns:
        if (
            merged_turns
            and merged_turns[-1].speaker_id == turn.speaker_id
            and (turn.start_s - merged_turns[-1].end_s) <= 0.65
        ):
            prev = merged_turns[-1]
            s_i = max(0, int(prev.start_s * sr))
            e_i = min(len(audio), int(turn.end_s * sr))
            merged_turns[-1] = registry.identify(audio[s_i:e_i], sr, prev.start_s, turn.end_s)
        else:
            merged_turns.append(turn)

    return merged_turns
