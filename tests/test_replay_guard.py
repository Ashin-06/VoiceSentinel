import numpy as np

from voicesentinel.acoustic.liveness import ReplayFingerprintGuard


def _speechlike(seed: int, sr: int = 16000, secs: float = 4.0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    n = int(sr * secs)
    env = np.repeat(rng.uniform(0.05, 1.0, int(secs * 8)), n // int(secs * 8) + 1)[:n]
    t = np.arange(n) / sr
    f0 = 120 + 40 * np.sin(2 * np.pi * rng.uniform(0.3, 1.5) * t)
    return (env * (np.sin(2 * np.pi * np.cumsum(f0) / sr) + 0.3 * rng.standard_normal(n))).astype(np.float32)


def test_detects_digital_replay_but_not_fresh_audio():
    g, sr = ReplayFingerprintGuard(), 16000
    clip = _speechlike(1)
    assert g.check_and_record(clip, sr, "s1") is None
    assert g.check_and_record(clip, sr, "s1") is None  # same session re-analysis is not a replay
    rng = np.random.default_rng(9)
    tampered = np.concatenate([np.zeros(int(0.3 * sr), np.float32), 0.5 * clip + 0.01 * rng.standard_normal(len(clip))])
    assert g.check_and_record(tampered, sr, "s2") == "s1"
    assert g.check_and_record(_speechlike(2), sr, "s3") is None
    assert g.check_and_record(clip[: sr // 4], sr, "s4") is None  # too short to judge


def test_entries_expire_after_ttl():
    g = ReplayFingerprintGuard(ttl_s=10)
    clip = _speechlike(3)
    g.check_and_record(clip, 16000, "a", now=0)
    assert g.check_and_record(clip, 16000, "b", now=100) is None


def test_replay_history_is_shared_across_workers(tmp_path):
    db = str(tmp_path / "replay.sqlite")
    worker_a, worker_b = ReplayFingerprintGuard(db_path=db), ReplayFingerprintGuard(db_path=db)
    clip = _speechlike(4)
    assert worker_a.check_and_record(clip, 16000, "s1") is None
    assert worker_b.check_and_record(0.7 * clip, 16000, "s2") == "s1"
    assert ReplayFingerprintGuard(db_path=db).check_and_record(_speechlike(5), 16000, "s3") is None
