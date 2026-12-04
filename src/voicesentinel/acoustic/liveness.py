"""Acoustic liveness & anti-replay detection via DSP spectral and RIR signatures."""

from __future__ import annotations

import numpy as np
from scipy import signal

from voicesentinel.models import LivenessAssessment


def assess_liveness(audio: np.ndarray, sr: int = 16000) -> LivenessAssessment:
    """Assess whether audio comes from a live human mouth vs loudspeaker-to-mic replay.

    Inspects:
    1. High-frequency harmonic/fricative presence (>3.8 kHz vs 300-3400 Hz)
    2. Low-frequency proximity/fundamental body (80-260 Hz vs 300-3400 Hz)
    3. Reverberation decay tail ratio (RIR smearing after local energy peaks)
    4. Cabinet coloration (mid-band spectral variance inside 300-3400 Hz)
    """
    y = audio.astype(np.float64, copy=False)
    rms_all = float(np.sqrt(np.mean(y**2) + 1e-18)) if len(y) > 0 else 0.0
    if len(y) < 512 or float(np.max(np.abs(y))) < 1e-4 or rms_all < 1e-4:
        # Fail closed (VS-05): near-silent or clipped-short audio never satisfies liveness
        return LivenessAssessment(
            liveness_score=0.0,
            is_live=False,
            status="insufficient_audio",
            high_freq_ratio=0.0,
            low_band_ratio=0.0,
            reverb_tail_ratio=0.0,
            cabinet_coloration=0.0,
            replay_indicators=["insufficient_audio_fail_closed"],
        )

    freqs, psd = signal.welch(y, fs=sr, nperseg=min(1024, len(y)))
    psd = np.maximum(psd, 1e-18)

    mid_mask = (freqs >= 300.0) & (freqs <= 3400.0)
    hf_mask = (freqs >= 3800.0) & (freqs <= min(7600.0, 0.48 * sr))
    lf_mask = (freqs >= 80.0) & (freqs <= 260.0)

    mid_energy = float(np.sum(psd[mid_mask])) + 1e-15
    hf_energy = float(np.sum(psd[hf_mask]))
    lf_energy = float(np.sum(psd[lf_mask]))

    high_freq_ratio = hf_energy / mid_energy
    low_band_ratio = lf_energy / mid_energy

    # Cabinet coloration: spectral flatness/peakedness of log-PSD in 300-3400 Hz
    mid_log = np.log10(psd[mid_mask])
    cabinet_coloration = float(np.std(np.diff(mid_log))) if len(mid_log) > 4 else 0.0

    # Reverberation tail proxy: ratio of envelope energy 30-110 ms after local peaks vs peak energy
    hop = max(int(0.01 * sr), 1)
    n_env = max(1, len(y) // hop)
    env = np.array(
        [np.sqrt(np.mean(y[i * hop : (i + 1) * hop] ** 2) + 1e-12) for i in range(n_env)]
    )
    if len(env) >= 15:
        ac = np.correlate(env - np.mean(env), env - np.mean(env), mode="full")
        ac = ac[len(ac) // 2 :]
        ac0 = max(float(ac[0]), 1e-12)
        # Lag 4..12 corresponds to 40-120 ms reverberation smearing
        reverb_tail_ratio = float(np.mean(np.maximum(0.0, ac[4:12]) / ac0))
    else:
        reverb_tail_ratio = 0.0

    # Score components (higher = more likely live)
    # Direct live speech preserves >3.8 kHz fricative/harmonic energy and <260 Hz fundamental body,
    # whereas loudspeaker replay rolls off both band edges and adds RIR envelope smearing.
    hf_score = float(np.clip((high_freq_ratio - 0.015) / 0.22, 0.0, 1.0))
    lf_score = float(np.clip((low_band_ratio - 0.008) / 0.032, 0.0, 1.0))
    reverb_penalty = float(np.clip((reverb_tail_ratio - 0.07) / 0.12, 0.0, 1.0))
    color_penalty = float(np.clip((cabinet_coloration - 0.24) / 0.22, 0.0, 1.0))

    liveness_score = float(
        np.clip(
            0.48 * hf_score + 0.28 * lf_score + 0.24 * (1.0 - 0.75 * reverb_penalty - 0.25 * color_penalty),
            0.0,
            1.0,
        )
    )

    indicators: list[str] = []
    if high_freq_ratio < 0.06:
        indicators.append("high_frequency_speaker_rolloff")
    if low_band_ratio < 0.018:
        indicators.append("low_frequency_transducer_cut")
    if reverb_tail_ratio > 0.095:
        indicators.append("room_reverberation_smearing")
    if cabinet_coloration > 0.26:
        indicators.append("loudspeaker_cabinet_resonance")

    is_live = liveness_score >= 0.50 and len(indicators) < 2
    return LivenessAssessment(
        liveness_score=round(liveness_score, 4),
        is_live=is_live,
        status="live" if is_live else "replay_suspected",
        high_freq_ratio=round(high_freq_ratio, 5),
        low_band_ratio=round(low_band_ratio, 5),
        reverb_tail_ratio=round(reverb_tail_ratio, 4),
        cabinet_coloration=round(cabinet_coloration, 4),
        replay_indicators=indicators,
    )
