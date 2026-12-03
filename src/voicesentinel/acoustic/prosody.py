"""Paralinguistic & prosodic risk assessment (whisper, urgency, stress detection)."""

from __future__ import annotations

import librosa
import numpy as np
from scipy import signal

from voicesentinel.models import ProsodyAssessment


def assess_prosody(audio: np.ndarray, sr: int = 16000) -> ProsodyAssessment:
    """Measure pitch, voiced ratio, speaking rate, RMS loudness, and spectral tilt."""
    y = audio.astype(np.float32, copy=False)
    if len(y) < 512 or float(np.max(np.abs(y))) < 1e-6:
        return ProsodyAssessment(
            style="neutral",
            manipulation_risk=0.0,
            f0_mean_hz=0.0,
            f0_std_hz=0.0,
            voiced_ratio=0.0,
            speaking_rate_hz=0.0,
            rms_db=-60.0,
            spectral_tilt=0.0,
            indicators=[],
        )

    rms = float(np.sqrt(np.mean(y.astype(np.float64) ** 2) + 1e-12))
    rms_db = float(20.0 * np.log10(rms + 1e-9))

    # F0 & periodicity via librosa.yin + autocorrelation voicing check
    f0 = librosa.yin(y, fmin=65.0, fmax=420.0, sr=sr, frame_length=1024, hop_length=256)
    rms_frames = librosa.feature.rms(y=y, frame_length=1024, hop_length=256)[0]
    min_len = min(len(f0), len(rms_frames))

    # Compute frame-wise harmonic periodicity to separate whispered noise from voiced speech
    frame_len = 512
    hop = 256
    voiced_flags: list[bool] = []
    for i in range(min_len):
        start = i * hop
        seg = y[start : start + frame_len].astype(np.float64)
        if len(seg) < frame_len or rms_frames[i] < 0.008:
            voiced_flags.append(False)
            continue
        seg = seg - np.mean(seg)
        ac = np.correlate(seg, seg, mode="full")[frame_len - 1 :]
        ac0 = max(float(ac[0]), 1e-12)
        lag_min = int(sr / 420)
        lag_max = min(int(sr / 65), len(ac) - 1)
        peak_norm = float(np.max(ac[lag_min : lag_max + 1]) / ac0) if lag_max > lag_min else 0.0
        voiced_flags.append(peak_norm > 0.38)

    voiced_arr = np.array(voiced_flags, dtype=bool)
    voiced_ratio = float(np.mean(voiced_arr)) if len(voiced_arr) else 0.0
    voiced_f0 = f0[:min_len][voiced_arr]
    f0_mean = float(np.mean(voiced_f0)) if len(voiced_f0) >= 2 else 0.0
    f0_std = float(np.std(voiced_f0)) if len(voiced_f0) >= 2 else 0.0

    # Syllable-nucleus envelope peak rate (speaking rate proxy in Hz)
    env = np.abs(signal.hilbert(y.astype(np.float64)))
    sos_lp = signal.butter(2, 10.0, btype="lowpass", fs=sr, output="sos")
    smooth_env = signal.sosfilt(sos_lp, env)
    ds = max(1, sr // 100)  # 100 Hz envelope
    env_100 = smooth_env[::ds]
    peaks, _ = signal.find_peaks(env_100, distance=10, prominence=max(float(np.std(env_100)) * 0.4, 1e-4))
    dur_s = max(len(y) / sr, 0.1)
    speaking_rate_hz = float(len(peaks) / dur_s)

    # Spectral tilt (ratio of >2000 Hz to <1000 Hz energy)
    freqs, psd = signal.welch(y, fs=sr, nperseg=min(1024, len(y)))
    low_e = float(np.sum(psd[(freqs >= 80) & (freqs <= 1000)])) + 1e-12
    high_e = float(np.sum(psd[(freqs >= 2000) & (freqs <= 6000)])) + 1e-12
    spectral_tilt = float(np.log10(high_e / low_e))

    indicators: list[str] = []
    whisper_score = 0.0
    urgency_score = 0.0

    if voiced_ratio < 0.24 and rms_db < -14.0:
        indicators.append("whispered_low_voicing")
        whisper_score += 0.55
    if spectral_tilt > -0.35 and voiced_ratio < 0.30:
        indicators.append("breathy_high_tilt")
        whisper_score += 0.35

    if speaking_rate_hz >= 5.2:
        indicators.append("elevated_speaking_rate")
        urgency_score += 0.45
    if f0_mean >= 185.0 and f0_std >= 14.0:
        indicators.append("elevated_pitch_excursion")
        urgency_score += 0.30
    if rms_db >= -10.5 and speaking_rate_hz >= 4.6:
        indicators.append("high_acoustic_intensity")
        urgency_score += 0.25

    manipulation_risk = float(np.clip(max(whisper_score, urgency_score), 0.0, 1.0))
    if whisper_score >= 0.55:
        style = "whispered"
    elif urgency_score >= 0.60:
        style = "urgent"
    elif manipulation_risk >= 0.35:
        style = "elevated_stress"
    else:
        style = "neutral"

    return ProsodyAssessment(
        style=style,
        manipulation_risk=round(manipulation_risk, 4),
        f0_mean_hz=round(f0_mean, 2),
        f0_std_hz=round(f0_std, 2),
        voiced_ratio=round(voiced_ratio, 4),
        speaking_rate_hz=round(speaking_rate_hz, 2),
        rms_db=round(rms_db, 2),
        spectral_tilt=round(spectral_tilt, 4),
        indicators=indicators,
    )
