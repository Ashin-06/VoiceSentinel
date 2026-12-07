"""Audio I/O (WAV + MP3/Opus via PyAV) and deterministic DSP voice/replay synthesis."""

from __future__ import annotations

import io
from math import gcd
from pathlib import Path

import av
import numpy as np
import soundfile as sf
from scipy import signal


def resample_audio(audio: np.ndarray, orig_sr: int, target_sr: int = 16000) -> np.ndarray:
    """Resample mono float32 audio cleanly with polyphase filtering."""
    if orig_sr == target_sr or len(audio) == 0:
        return audio.astype(np.float32, copy=False)
    g = gcd(int(orig_sr), int(target_sr))
    up = int(target_sr) // g
    down = int(orig_sr) // g
    out = signal.resample_poly(audio.astype(np.float64), up, down)
    return out.astype(np.float32)


MAX_DECODED_SECONDS = 120.0


def _decode_with_pyav(source: Path | str | bytes, max_duration_s: float = MAX_DECODED_SECONDS) -> tuple[np.ndarray, int]:
    """Decode arbitrary compressed audio (MP3, Opus, OGG, M4A) via PyAV with duration cap."""
    buf = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
    chunks: list[np.ndarray] = []
    sample_rate = 16000
    total_samples = 0
    with av.open(buf) as container:
        audio_stream = next((s for s in container.streams if s.type == "audio"), None)
        if audio_stream is None:
            raise ValueError("No audio stream found in input")
        sample_rate = int(audio_stream.rate or 16000)
        max_samples = int(max_duration_s * sample_rate)
        resampler = av.AudioResampler(format="flt", layout="mono", rate=sample_rate)
        for frame in container.decode(audio_stream):
            resampled = resampler.resample(frame)
            if not isinstance(resampled, list):
                resampled = [resampled]
            for rframe in resampled:
                arr = rframe.to_ndarray().reshape(-1).astype(np.float32)
                total_samples += len(arr)
                if total_samples > max_samples:
                    raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
                chunks.append(arr)
    if not chunks:
        return np.zeros(0, dtype=np.float32), sample_rate
    return np.concatenate(chunks), sample_rate


def load_audio(
    source: str | Path | bytes | bytearray,
    target_sr: int = 16000,
    max_duration_s: float = MAX_DECODED_SECONDS,
) -> tuple[np.ndarray, int]:
    """Load audio from path or raw bytes with decoded-duration cap, returning mono float32 at target_sr."""
    try:
        src_obj = io.BytesIO(source) if isinstance(source, (bytes, bytearray)) else str(source)
        info = sf.info(src_obj)
        if (info.frames / max(info.samplerate, 1)) > max_duration_s:
            raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
        if isinstance(source, (bytes, bytearray)):
            data, sr = sf.read(io.BytesIO(source), dtype="float32", always_2d=True)
        else:
            data, sr = sf.read(str(source), dtype="float32", always_2d=True)
        mono = data.mean(axis=1).astype(np.float32)
    except ValueError:
        raise
    except (sf.LibsndfileError, OSError, RuntimeError):
        mono, sr = _decode_with_pyav(bytes(source) if isinstance(source, bytearray) else source, max_duration_s=max_duration_s)
    if (len(mono) / max(sr, 1)) > max_duration_s:
        raise ValueError(f"Decoded audio exceeds maximum allowed duration ({max_duration_s}s)")
    if sr != target_sr:
        mono = resample_audio(mono, sr, target_sr)
        sr = target_sr
    return mono, sr


def save_wav(path: str | Path, audio: np.ndarray, sr: int = 16000) -> Path:
    """Save mono float32 audio as PCM-16 WAV."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    sf.write(str(out), clipped, sr, subtype="PCM_16")
    return out


def audio_to_wav_bytes(audio: np.ndarray, sr: int = 16000) -> bytes:
    """Serialize mono float32 audio to WAV bytes."""
    buf = io.BytesIO()
    clipped = np.clip(audio, -1.0, 1.0).astype(np.float32)
    sf.write(buf, clipped, sr, format="WAV", subtype="PCM_16")
    return buf.getvalue()


def _biquad_bandpass(freq_hz: float, bw_hz: float, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Design a second-order resonator (bandpass) filter."""
    r = np.exp(-np.pi * bw_hz / sr)
    theta = 2.0 * np.pi * freq_hz / sr
    a = np.array([1.0, -2.0 * r * np.cos(theta), r * r], dtype=np.float64)
    b = np.array([1.0 - r, 0.0, -(1.0 - r)], dtype=np.float64)
    return b, a


def synthesize_formant_voice(
    duration_s: float = 2.2,
    f0_hz: float = 135.0,
    formants_hz: tuple[float, float, float] = (520.0, 1480.0, 2550.0),
    sr: int = 16000,
    rate_hz: float = 4.2,
    whisper: bool = False,
    urgent: bool = False,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize realistic formant-filtered speech-like audio with distinct speaker traits.

    Produces a broadband glottal harmonic pulse train + frication consonants + vocal-tract
    formants so MFCC/F0 speaker attribution, VAD, prosody, and liveness checks operate on
    physically realistic acoustic signals even completely offline.
    """
    rng = np.random.default_rng(seed)
    n = max(int(duration_s * sr), 1)
    t = np.arange(n, dtype=np.float64) / sr

    eff_f0 = f0_hz * (1.28 if urgent else 1.0)
    eff_rate = rate_hz * (1.55 if urgent else (0.85 if whisper else 1.0))

    # Natural intonation contour + vibrato/jitter
    f0_contour = eff_f0 * (
        1.0
        + (0.14 if urgent else 0.06) * np.sin(2.0 * np.pi * 0.7 * t)
        + 0.015 * rng.standard_normal(n)
    )
    phase = 2.0 * np.pi * np.cumsum(f0_contour) / sr

    # Rich glottal harmonic excitation (impulse-like pulse train up to Nyquist)
    glottal = np.zeros(n, dtype=np.float64)
    for k in range(1, 36):
        if k * eff_f0 >= 0.46 * sr:
            break
        glottal += (1.0 / (k**0.85)) * np.sin(k * phase)
    glottal /= max(np.max(np.abs(glottal)), 1e-6)

    # Unvoiced aspiration/frication bursts for consonant high-frequency energy (>4kHz)
    white = rng.standard_normal(n)
    b_hp, a_hp = signal.butter(3, 3800.0 / (0.5 * sr), btype="highpass")
    frication = signal.lfilter(b_hp, a_hp, white)

    if whisper:
        # Whisper: heavily unvoiced turbulent noise, weak glottal voicing
        excitation = 0.08 * glottal + 0.92 * white
    else:
        # Periodic consonant bursts at syllable boundaries
        consonant_gate = (np.sin(2.0 * np.pi * eff_rate * t + 0.6) > 0.72).astype(np.float64)
        excitation = 0.78 * glottal + 0.14 * white + 0.35 * consonant_gate * frication

    # Vocal-tract cascade of 3 formants + natural shift across syllables
    out = np.zeros(n, dtype=np.float64)
    bws = (80.0, 120.0, 180.0)
    weights = (1.0, 0.75, 0.55)
    for f_hz, bw, w in zip(formants_hz, bws, weights):
        b, a = _biquad_bandpass(f_hz, bw, sr)
        out += w * signal.lfilter(b, a, excitation)

    # Preserve some broadband high-frequency consonant energy in direct live voice
    if not whisper:
        out += 0.22 * frication * (0.4 + 0.6 * np.maximum(0.0, np.sin(2.0 * np.pi * eff_rate * t)))

    # Syllable amplitude envelope with brief word pauses
    syllable_env = 0.35 + 0.65 * np.maximum(0.0, np.sin(2.0 * np.pi * eff_rate * t))
    pause_mask = np.where((t % 1.4) > 1.25, 0.06, 1.0)
    # Trim leading/trailing 60ms fade
    fade = min(int(0.06 * sr), n // 6)
    win = np.ones(n, dtype=np.float64)
    if fade > 0:
        win[:fade] = np.linspace(0.0, 1.0, fade)
        win[-fade:] = np.linspace(1.0, 0.0, fade)

    out = out * syllable_env * pause_mask * win
    peak = np.max(np.abs(out))
    if peak > 1e-8:
        target_amp = 0.25 if whisper else (0.85 if urgent else 0.65)
        out = out / peak * target_amp
    return out.astype(np.float32)


def simulate_replay(
    audio: np.ndarray,
    sr: int = 16000,
    room_rt60: float = 0.48,
    seed: int = 0,
) -> np.ndarray:
    """Simulate acoustic loudspeaker-to-microphone replay attack.

    Applies small-speaker bandwidth limiting (300-3400 Hz), cabinet resonance EQ,
    stochastic Room Impulse Response (RIR) double-convolution, and playback noise floor.
    """
    rng = np.random.default_rng(seed)
    x = audio.astype(np.float64)

    # 1. Small speaker transducer bandpass (attenuates <280 Hz and >3500 Hz)
    sos_bp = signal.butter(4, [280.0, 3450.0], btype="bandpass", fs=sr, output="sos")
    x = signal.sosfilt(sos_bp, x)

    # 2. Cabinet mid-band resonance peak around 950 Hz
    b_res, a_res = _biquad_bandpass(950.0, 260.0, sr)
    x = x + 0.45 * signal.lfilter(b_res, a_res, x)

    # 3. Synthetic Room Impulse Response (direct path + early reflections + diffuse tail)
    rir_len = max(int(room_rt60 * sr), 64)
    t_rir = np.arange(rir_len, dtype=np.float64) / sr
    decay = np.exp(-6.9078 * t_rir / max(room_rt60, 0.05))
    rir = rng.standard_normal(rir_len) * decay * 0.28
    rir[0] = 1.0
    # Add two prominent early reflections at 12ms and 29ms
    for delay_ms, gain in ((12.0, 0.42), (29.0, 0.28)):
        idx = int(delay_ms * 1e-3 * sr)
        if idx < rir_len:
            rir[idx] += gain
    rir /= np.sqrt(np.sum(rir**2) + 1e-12)
    x = signal.fftconvolve(x, rir, mode="full")[: len(audio)]

    # 4. Playback room ambient noise floor (low-frequency room hum, not artificial flat ultrasonic noise)
    ambient = rng.standard_normal(len(x))
    sos_amb = signal.butter(2, 1200.0, btype="lowpass", fs=sr, output="sos")
    noise = signal.sosfilt(sos_amb, ambient) * 0.012
    x = x + noise

    peak = np.max(np.abs(x))
    orig_peak = max(float(np.max(np.abs(audio))), 1e-6)
    if peak > 1e-8:
        x = x / peak * min(orig_peak, 0.85)
    return x.astype(np.float32)
