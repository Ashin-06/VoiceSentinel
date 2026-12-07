"""Acoustic liveness & anti-replay detection via DSP spectral and RIR signatures."""

from __future__ import annotations

import itertools
import time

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


class ReplayFingerprintGuard:
    """Flags audio that re-plays an earlier session's recording (digital injection bypasses loudspeaker cues).

    Haitsma-Kalker style: 16 bits/frame from signs of band-energy differences across time and frequency.
    Survives gain change, mild noise, resampling and leading silence; two live utterances of the same
    phrase land near 0.5 bit-error rate, a replay well below ``max_ber``.
    """

    def __init__(
        self,
        max_ber: float = 0.25,
        min_overlap_s: float = 1.5,
        ttl_s: float = 86400.0,
        capacity: int = 256,
        db_path: str | None = None,
    ) -> None:
        """``db_path`` (SQLite file) shares history across workers/restarts; ``None`` keeps it in-process."""
        import threading
        from collections import deque

        self.db_path = None if db_path in (None, ":memory:") else str(db_path)
        self.capacity = capacity
        if self.db_path:
            with self._db() as con:
                con.execute(
                    "CREATE TABLE IF NOT EXISTS replay_fp (ts REAL, session_id TEXT, frames INTEGER, fp BLOB)"
                )
        self.max_ber = max_ber
        self.min_overlap_s = min_overlap_s
        self.ttl_s = ttl_s
        self._lock = threading.Lock()
        self._entries: deque[tuple[float, str, np.ndarray, dict[int, list[int]]]] = deque(maxlen=capacity)

    @staticmethod
    def fingerprint(audio: np.ndarray, sr: int) -> np.ndarray:
        """Return a (frames, 16) bool matrix; empty when audio is too short or silent."""
        x = np.asarray(audio, dtype=np.float64).ravel()
        nper = 1 << int(np.round(np.log2(max(sr * 0.064, 64))))
        if len(x) < nper * 4:
            return np.zeros((0, 16), dtype=bool)
        freqs, _, z = signal.stft(x, fs=sr, nperseg=nper, noverlap=nper - nper // 8, boundary=None)  # dense hop: sub-frame alignment
        edges = np.geomspace(300.0, min(3000.0, sr / 2 - 1), 18)
        power = np.abs(z) ** 2
        bands = np.stack([power[(freqs >= lo) & (freqs < hi)].sum(axis=0) for lo, hi in itertools.pairwise(edges)], axis=1)
        bands = np.log(bands + 1e-9 * max(float(bands.max()), 1e-12))
        d = bands[:, :-1] - bands[:, 1:]
        return (d[1:] - d[:-1]) > 0

    def _db(self):
        import sqlite3

        assert self.db_path is not None
        return sqlite3.connect(self.db_path, timeout=30.0, isolation_level=None)

    @staticmethod
    def _index(keys: np.ndarray) -> dict[int, list[int]]:
        index: dict[int, list[int]] = {}
        for i, k in enumerate(keys.tolist()):
            index.setdefault(k, []).append(i)
        return index

    @staticmethod
    def _keys(fp: np.ndarray) -> np.ndarray:
        return fp.astype(np.int64) @ (1 << np.arange(16, dtype=np.int64))

    def check_and_record(self, audio: np.ndarray, sr: int, session_id: str, now: float | None = None) -> str | None:
        """Return the earlier session id this audio replays (or None), then remember this audio."""
        now = time.time() if now is None else now
        fp = self.fingerprint(audio, sr)
        nper = 1 << int(np.round(np.log2(max(sr * 0.064, 64))))
        min_overlap = int(self.min_overlap_s * sr / (nper // 8))
        if len(fp) < min_overlap:
            return None
        keys = self._keys(fp)
        if self.db_path:
            # BEGIN IMMEDIATE takes SQLite's write lock: compare-and-record is atomic across processes.
            # ponytail: rebuilds the vote index per call (~capacity x frames); fine at the default capacity.
            con = self._db()
            try:
                con.execute("BEGIN IMMEDIATE")
                con.execute("DELETE FROM replay_fp WHERE ts < ?", (now - self.ttl_s,))
                rows = con.execute(
                    "SELECT ts, session_id, frames, fp FROM replay_fp ORDER BY ts DESC LIMIT ?", (self.capacity,)
                ).fetchall()
                entries = []
                for ts, sid, frames, blob in rows:
                    prev = np.unpackbits(np.frombuffer(blob, dtype=np.uint8))[: frames * 16].reshape(frames, 16).astype(bool)
                    entries.append((ts, sid, prev, self._index(self._keys(prev))))
                match = self._find(fp, keys, entries, session_id, min_overlap)
                con.execute(
                    "INSERT INTO replay_fp VALUES (?, ?, ?, ?)",
                    (now, session_id, len(fp), np.packbits(fp.ravel()).tobytes()),
                )
                con.execute(
                    "DELETE FROM replay_fp WHERE rowid NOT IN (SELECT rowid FROM replay_fp ORDER BY ts DESC LIMIT ?)",
                    (self.capacity,),
                )
                con.execute("COMMIT")
            except BaseException:
                con.execute("ROLLBACK")
                raise
            finally:
                con.close()
            return match
        with self._lock:
            while self._entries and now - self._entries[0][0] > self.ttl_s:
                self._entries.popleft()
            match = self._find(fp, keys, list(self._entries), session_id, min_overlap)
            self._entries.append((now, session_id, fp, self._index(keys)))
        return match

    def _find(self, fp, keys, entries, session_id, min_overlap) -> str | None:
        for _, prev_sid, prev_fp, index in entries:
            if prev_sid == session_id:
                continue
            votes: dict[int, int] = {}
            for i, k in enumerate(keys.tolist()):
                if k == 0:  # silence: no information
                    continue
                for j in index.get(k, ()):
                    votes[j - i] = votes.get(j - i, 0) + 1
            for off, _n in sorted(votes.items(), key=lambda kv: -kv[1])[:5]:
                a0, b0 = max(0, -off), max(0, off)
                n = min(len(fp) - a0, len(prev_fp) - b0)
                if n >= min_overlap and float(np.mean(fp[a0 : a0 + n] != prev_fp[b0 : b0 + n])) <= self.max_ber:
                    return str(prev_sid)
        return None
