"""Adaptive DSP Voice Activity Detection (VAD)."""

from __future__ import annotations

import numpy as np


def segment_speech(
    audio: np.ndarray,
    sr: int = 16000,
    frame_ms: int = 30,
    min_speech_ms: int = 240,
    min_silence_ms: int = 280,
) -> list[tuple[float, float]]:
    """Segment audio into speech intervals (start_s, end_s) using adaptive energy VAD."""
    if len(audio) == 0:
        return []

    frame_len = max(int(sr * frame_ms / 1000), 1)
    hop_len = frame_len // 2
    n_frames = max(1, 1 + (len(audio) - frame_len) // hop_len)

    energies = np.zeros(n_frames, dtype=np.float64)
    for i in range(n_frames):
        s = i * hop_len
        frame = audio[s : s + frame_len]
        energies[i] = np.sqrt(np.mean(frame.astype(np.float64) ** 2) + 1e-12)

    if np.max(energies) < 1e-4:
        return []

    # Noise floor from lower 15th percentile, speech threshold scaled adaptively
    noise_floor = float(np.percentile(energies, 15))
    peak_energy = float(np.percentile(energies, 95))
    thresh = max(noise_floor * 2.2, peak_energy * 0.14, 0.008)

    active = energies >= thresh
    min_silence_frames = max(1, int(min_silence_ms / (frame_ms / 2)))
    min_speech_frames = max(1, int(min_speech_ms / (frame_ms / 2)))

    # Bridge short silence dips inside continuous speech
    bridged = active.copy()
    i = 0
    while i < len(bridged):
        if not bridged[i]:
            j = i
            while j < len(bridged) and not bridged[j]:
                j += 1
            if i > 0 and j < len(bridged) and (j - i) < min_silence_frames:
                bridged[i:j] = True
            i = j
        else:
            i += 1

    segments: list[tuple[float, float]] = []
    i = 0
    while i < len(bridged):
        if bridged[i]:
            j = i
            while j < len(bridged) and bridged[j]:
                j += 1
            if (j - i) >= min_speech_frames:
                start_s = max(0.0, (i * hop_len) / sr)
                end_s = min(len(audio) / sr, (j * hop_len + frame_len) / sr)
                segments.append((round(start_s, 3), round(end_s, 3)))
            i = j
        else:
            i += 1

    if not segments and float(np.max(np.abs(audio))) > 0.015:
        segments.append((0.0, round(len(audio) / sr, 3)))
    return segments
