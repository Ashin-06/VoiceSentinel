"""Acoustic speaker embedding extraction, AES-256-GCM persistent DuckDB gallery & diarization (VS-40/44/46)."""

from __future__ import annotations

import hashlib
import hmac
import itertools
import json
import os
import random
import secrets
import threading
import time
import uuid
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import duckdb
import librosa
import numpy as np
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from voicesentinel._ct import ct_eq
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
    """Versioned, AES-256-GCM encrypted, DuckDB-backed speaker enrollment registry (VS-40)."""

    def __init__(
        self,
        db_path: str | Path = ":memory:",
        biometric_key: str | None = None,
    ) -> None:
        self.db_path = str(db_path)
        self._is_memory = self.db_path == ":memory:"
        self._lock = threading.Lock()
        env_key = os.environ.get("VOICESENTINEL_BIOMETRIC_KEY")
        if biometric_key is not None:
            resolved = biometric_key
            self.key_source = "explicit"
        elif env_key:
            resolved = env_key
            self.key_source = "env"
        else:
            resolved = secrets.token_hex(32)
            self.key_source = "ephemeral_random"
        self._aesgcm = AESGCM(hashlib.sha256(b"voicesentinel-speaker-v53:" + resolved.encode("utf-8")).digest())
        self._hmac_key = hashlib.sha256(b"voicesentinel-speaker-role-hmac-v54:" + resolved.encode("utf-8")).digest()
        if not self._is_memory:
            Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
        self._mem_conn = duckdb.connect(":memory:") if self._is_memory else None
        self._init_schema()

    @property
    def is_durable(self) -> bool:
        return (not self._is_memory) and (self.key_source != "ephemeral_random")

    @contextmanager
    def _conn(self) -> Iterator[duckdb.DuckDBPyConnection]:
        if self._mem_conn is not None:
            yield self._mem_conn
        else:
            con = duckdb.connect(self.db_path)
            try:
                yield con
            finally:
                con.close()

    def _run_with_retry(self, op: Callable[[], Any], *, max_retries: int = 8, base_delay_s: float = 0.02) -> Any:
        """Retry cross-process DuckDB lock/conflict errors with jittered exponential backoff (VS-46)."""
        for attempt in range(max_retries):
            try:
                return op()
            except duckdb.Error as exc:
                msg = str(exc).lower()
                transient = any(tok in msg for tok in ("lock", "conflict", "busy", "cannot open file", "io error"))
                if not transient or attempt + 1 >= max_retries:
                    raise
                time.sleep(base_delay_s * (2 ** min(attempt, 4)) + random.uniform(0.0, 0.015))
        return op()

    def _sign_role_event(
        self,
        event_id: str,
        speaker_id: str,
        previous_role: str | None,
        new_role: str,
        effective_from: str,
        changed_by: str,
        authorized_by: str | None,
        reason: str,
    ) -> str:
        msg = (
            f"{event_id}|{speaker_id}|{previous_role or ''}|{new_role}|"
            f"{effective_from}|{changed_by}|{authorized_by or ''}|{reason}"
        ).encode()
        return hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()

    def _init_schema(self) -> None:
        def _create() -> None:
            with self._lock, self._conn() as con:
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS speaker_enrollments (
                        speaker_id VARCHAR NOT NULL,
                        version INTEGER NOT NULL,
                        role VARCHAR NOT NULL,
                        encrypted_embedding VARCHAR NOT NULL,
                        embedding_sha256 VARCHAR NOT NULL,
                        enrolled_at VARCHAR NOT NULL,
                        deleted BOOLEAN NOT NULL DEFAULT FALSE,
                        PRIMARY KEY (speaker_id, version)
                    )
                    """
                )
                con.execute(
                    """
                    CREATE TABLE IF NOT EXISTS speaker_role_events (
                        event_id VARCHAR PRIMARY KEY,
                        speaker_id VARCHAR NOT NULL,
                        previous_role VARCHAR,
                        new_role VARCHAR NOT NULL,
                        effective_from VARCHAR NOT NULL,
                        effective_until VARCHAR,
                        changed_by VARCHAR NOT NULL,
                        authorized_by VARCHAR,
                        reason VARCHAR NOT NULL,
                        event_signature VARCHAR NOT NULL
                    )
                    """
                )

        self._run_with_retry(_create)

    def _encrypt_vec(self, speaker_id: str, version: int, emb: np.ndarray) -> tuple[str, str]:
        vec = [round(float(x), 7) for x in emb]
        pt = json.dumps(vec, separators=(",", ":")).encode("utf-8")
        sha = f"sha256:{hashlib.sha256(pt).hexdigest()}"
        nonce = os.urandom(12)
        aad = f"{speaker_id}:v{version}".encode()
        ct = self._aesgcm.encrypt(nonce, pt, aad)
        return f"{nonce.hex()}:{ct.hex()}", sha

    def _decrypt_vec(self, speaker_id: str, version: int, blob: str) -> np.ndarray:
        nonce_hex, ct_hex = blob.split(":", 1)
        aad = f"{speaker_id}:v{version}".encode()
        pt = self._aesgcm.decrypt(bytes.fromhex(nonce_hex), bytes.fromhex(ct_hex), aad)
        return np.array(json.loads(pt.decode("utf-8")), dtype=np.float32)

    def _load_active_profiles(self) -> dict[str, tuple[SpeakerRole, list[np.ndarray]]]:
        def _read() -> tuple[list[tuple[Any, ...]], list[tuple[Any, ...]]]:
            with self._lock, self._conn() as con:
                rows = con.execute(
                    """
                    SELECT speaker_id, version, role, encrypted_embedding
                    FROM speaker_enrollments
                    WHERE deleted = FALSE
                    ORDER BY speaker_id ASC, version ASC
                    """
                ).fetchall()
                ev_rows = con.execute(
                    """
                    SELECT speaker_id, new_role
                    FROM speaker_role_events
                    WHERE effective_until IS NULL
                    """
                ).fetchall()
            return rows, ev_rows

        rows, ev_rows = self._run_with_retry(_read)
        active_role_map = {str(sid): SpeakerRole(str(r)) for sid, r in ev_rows}
        profiles: dict[str, tuple[SpeakerRole, list[np.ndarray]]] = {}
        for sid, ver, role_s, blob in rows:
            vec = self._decrypt_vec(str(sid), int(ver), str(blob))
            ver_role = SpeakerRole(str(role_s))
            effective_role = active_role_map.get(str(sid), ver_role)
            if str(sid) not in profiles:
                profiles[str(sid)] = (effective_role, [vec])
            else:
                profiles[str(sid)] = (effective_role, [*profiles[str(sid)][1], vec])
        return profiles

    def enroll(
        self,
        speaker_id: str,
        role: SpeakerRole,
        audio: np.ndarray,
        sr: int = 16000,
        allow_role_change: bool = False,
        *,
        changed_by: str = "system",
        authorized_by: str | None = None,
        reason: str = "enrollment",
    ) -> int:
        emb = extract_speaker_embedding(audio, sr)
        ts = datetime.now(UTC).isoformat()

        def _write() -> int:
            with self._lock, self._conn() as con:
                rows = con.execute(
                    """
                    SELECT version, role FROM speaker_enrollments
                    WHERE speaker_id = ? AND deleted = FALSE
                    ORDER BY version DESC
                    """,
                    [speaker_id],
                ).fetchall()
                prev_role: str | None = str(rows[0][1]) if rows else None
                if prev_role is not None:
                    existing_role = SpeakerRole(prev_role)
                    if existing_role != role:
                        if not allow_role_change:
                            raise ValueError(
                                f"Refusing silent role escalation/change for '{speaker_id}' ({existing_role.value} -> {role.value}); pass allow_role_change=True explicitly."
                            )
                        if role == SpeakerRole.OWNER and (not authorized_by or not authorized_by.strip()):
                            raise PermissionError(
                                f"OWNER_PROMOTION_REQUIRES_AUTHORIZATION: promoting '{speaker_id}' to 'owner' requires non-empty authorized_by."
                            )
                max_row = con.execute(
                    "SELECT COALESCE(MAX(version), 0) FROM speaker_enrollments WHERE speaker_id = ?",
                    [speaker_id],
                ).fetchone()
                next_ver = int(max_row[0]) + 1 if max_row else 1
                # VS-44: Historical enrollment versions remain immutable; record signed role transition event cleanly.
                if prev_role is None or prev_role != role.value:
                    if prev_role is not None:
                        con.execute(
                            "UPDATE speaker_role_events SET effective_until = ? WHERE speaker_id = ? AND effective_until IS NULL",
                            [ts, speaker_id],
                        )
                    ev_id = f"sre-{uuid.uuid4().hex[:10]}"
                    ev_sig = self._sign_role_event(
                        ev_id, speaker_id, prev_role, role.value, ts, changed_by, authorized_by, reason
                    )
                    con.execute(
                        "INSERT INTO speaker_role_events VALUES (?, ?, ?, ?, ?, NULL, ?, ?, ?, ?)",
                        [ev_id, speaker_id, prev_role, role.value, ts, changed_by, authorized_by, reason, ev_sig],
                    )
                blob, sha = self._encrypt_vec(speaker_id, next_ver, emb)
                con.execute(
                    "INSERT INTO speaker_enrollments VALUES (?, ?, ?, ?, ?, ?, FALSE)",
                    [speaker_id, next_ver, role.value, blob, sha, ts],
                )
                return next_ver

        return int(self._run_with_retry(_write))

    def get_enrollment_history(self, speaker_id: str) -> list[dict[str, Any]]:
        """Return immutable versioned enrollment history preserving historical roles (VS-44)."""
        def _read() -> list[tuple[Any, ...]]:
            with self._lock, self._conn() as con:
                return con.execute(
                    """
                    SELECT version, role, embedding_sha256, enrolled_at, deleted
                    FROM speaker_enrollments
                    WHERE speaker_id = ?
                    ORDER BY version ASC
                    """,
                    [speaker_id],
                ).fetchall()

        rows = self._run_with_retry(_read)
        return [
            {
                "speaker_id": speaker_id,
                "version": int(r[0]),
                "role": str(r[1]),
                "embedding_sha256": str(r[2]),
                "enrolled_at": str(r[3]),
                "deleted": bool(r[4]),
            }
            for r in rows
        ]

    def get_role_history(self, speaker_id: str) -> list[dict[str, Any]]:
        """Return signed speaker role-transition audit trail with signature verification (VS-44)."""
        def _read() -> list[tuple[Any, ...]]:
            with self._lock, self._conn() as con:
                return con.execute(
                    """
                    SELECT event_id, previous_role, new_role, effective_from, effective_until,
                           changed_by, authorized_by, reason, event_signature
                    FROM speaker_role_events
                    WHERE speaker_id = ?
                    ORDER BY effective_from ASC
                    """,
                    [speaker_id],
                ).fetchall()

        rows = self._run_with_retry(_read)
        out: list[dict[str, Any]] = []
        for r in rows:
            ev_id = str(r[0])
            prev_r = str(r[1]) if r[1] is not None else None
            new_r = str(r[2])
            eff_from = str(r[3])
            eff_until = str(r[4]) if r[4] is not None else None
            c_by = str(r[5])
            a_by = str(r[6]) if r[6] is not None else None
            rsn = str(r[7])
            sig = str(r[8])
            expected = self._sign_role_event(ev_id, speaker_id, prev_r, new_r, eff_from, c_by, a_by, rsn)
            out.append(
                {
                    "event_id": ev_id,
                    "speaker_id": speaker_id,
                    "previous_role": prev_r,
                    "new_role": new_r,
                    "effective_from": eff_from,
                    "effective_until": eff_until,
                    "changed_by": c_by,
                    "authorized_by": a_by,
                    "reason": rsn,
                    "signature_valid": ct_eq(expected, sig),
                }
            )
        return out

    def rotate_biometric_key(self, new_biometric_key: str) -> int:
        """Re-encrypt all active biometric templates & re-sign role events under a rotated key (VS-46)."""
        new_aes = AESGCM(hashlib.sha256(b"voicesentinel-speaker-v53:" + new_biometric_key.encode("utf-8")).digest())
        new_hmac = hashlib.sha256(b"voicesentinel-speaker-role-hmac-v54:" + new_biometric_key.encode("utf-8")).digest()

        def _rotate() -> int:
            with self._lock, self._conn() as con:
                rows = con.execute(
                    "SELECT speaker_id, version, encrypted_embedding FROM speaker_enrollments WHERE deleted = FALSE"
                ).fetchall()
                ev_rows = con.execute(
                    """
                    SELECT event_id, speaker_id, previous_role, new_role, effective_from, changed_by, authorized_by, reason
                    FROM speaker_role_events
                    """
                ).fetchall()
                for sid_r, ver_r, blob_r in rows:
                    vec = self._decrypt_vec(str(sid_r), int(ver_r), str(blob_r))
                    pt = json.dumps([round(float(x), 7) for x in vec], separators=(",", ":")).encode("utf-8")
                    nonce = os.urandom(12)
                    aad = f"{sid_r}:v{int(ver_r)}".encode()
                    new_blob = f"{nonce.hex()}:{new_aes.encrypt(nonce, pt, aad).hex()}"
                    con.execute(
                        "UPDATE speaker_enrollments SET encrypted_embedding = ? WHERE speaker_id = ? AND version = ?",
                        [new_blob, sid_r, ver_r],
                    )
                for ev_id, sid, prev_r, new_r, eff_from, c_by, a_by, rsn in ev_rows:
                    msg = (
                        f"{ev_id}|{sid}|{prev_r or ''}|{new_r}|"
                        f"{eff_from}|{c_by}|{a_by or ''}|{rsn}"
                    ).encode()
                    new_sig = hmac.new(new_hmac, msg, hashlib.sha256).hexdigest()
                    con.execute(
                        "UPDATE speaker_role_events SET event_signature = ? WHERE event_id = ?",
                        [new_sig, ev_id],
                    )
                return len(rows)

        rotated = int(self._run_with_retry(_rotate))
        self._aesgcm = new_aes
        self._hmac_key = new_hmac
        return rotated

    def delete_speaker(self, speaker_id: str) -> bool:
        """Delete encrypted speaker enrollment templates from DuckDB (right-to-erasure)."""
        def _del() -> bool:
            with self._lock, self._conn() as con:
                row = con.execute(
                    "SELECT COUNT(*) FROM speaker_enrollments WHERE speaker_id = ? AND deleted = FALSE",
                    [speaker_id],
                ).fetchone()
                existed = bool(row and int(row[0]) > 0)
                con.execute("DELETE FROM speaker_enrollments WHERE speaker_id = ?", [speaker_id])
                return existed

        return bool(self._run_with_retry(_del))

    def enrolled_owner_ids(self) -> set[str]:
        return {sid for sid, (role, _) in self._load_active_profiles().items() if role == SpeakerRole.OWNER}

    def list_speakers(self) -> list[dict[str, str]]:
        profiles = self._load_active_profiles()
        return [
            {"speaker_id": sid, "role": role.value, "utterances": str(len(embs))}
            for sid, (role, embs) in profiles.items()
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

        profiles = self._load_active_profiles()
        if not profiles:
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
        for sid, (role, embs) in profiles.items():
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

    def close(self) -> None:
        with self._lock:
            if self._mem_conn is not None:
                self._mem_conn.close()
                self._mem_conn = None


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
