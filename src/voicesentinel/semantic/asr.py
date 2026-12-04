"""ASR backend abstractions with faster-whisper CPU/CUDA safe fallback and deterministic override."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Protocol

import numpy as np


@dataclass
class ASRSegmentResult:
    start_s: float
    end_s: float
    text: str
    avg_logprob: float = -0.2
    no_speech_prob: float = 0.05
    compression_ratio: float = 1.1


class ASRBackend(Protocol):
    name: str

    def transcribe(
        self, audio: np.ndarray, sr: int = 16000, language: str | None = None
    ) -> list[ASRSegmentResult]: ...


class FasterWhisperASR:
    """Real multilingual ASR via faster-whisper with automatic CUDA -> CPU int8 fallback."""

    def __init__(self, model_size: str = "tiny", device: str = "auto") -> None:
        self.model_size = model_size
        self.requested_device = device
        self.name = f"faster-whisper-{model_size}"
        self._model = None

    def _ensure_model(self):
        if self._model is not None:
            return self._model
        from faster_whisper import WhisperModel

        if self.requested_device == "cuda":
            try:
                self._model = WhisperModel(self.model_size, device="cuda", compute_type="float16")
                return self._model
            except (RuntimeError, OSError, ValueError) as exc:
                logging.getLogger(__name__).debug("CUDA Whisper init failed, falling back to CPU: %s", exc)
        self._model = WhisperModel(self.model_size, device="cpu", compute_type="int8")
        return self._model

    def transcribe(
        self, audio: np.ndarray, sr: int = 16000, language: str | None = None
    ) -> list[ASRSegmentResult]:
        if len(audio) == 0:
            return []
        model = self._ensure_model()
        arr = audio.astype(np.float32, copy=False)
        segments, _info = model.transcribe(
            arr,
            language=language,
            vad_filter=False,
            beam_size=2,
        )
        out: list[ASRSegmentResult] = []
        for seg in segments:
            text = (seg.text or "").strip()
            if text:
                out.append(
                    ASRSegmentResult(
                        start_s=float(seg.start),
                        end_s=float(seg.end),
                        text=text,
                        avg_logprob=float(getattr(seg, "avg_logprob", -0.2)),
                        no_speech_prob=float(getattr(seg, "no_speech_prob", 0.05)),
                        compression_ratio=float(getattr(seg, "compression_ratio", 1.1)),
                    )
                )
        return out


class TranscriptOverrideASR:
    """Deterministic time-aligned transcript backend for controlled evaluation & tests."""

    def __init__(self, aligned_segments: list[tuple[float, float, str]]) -> None:
        self.name = "transcript-override"
        self.aligned_segments = aligned_segments

    def transcribe(
        self, audio: np.ndarray, sr: int = 16000, language: str | None = None
    ) -> list[ASRSegmentResult]:
        return [
            ASRSegmentResult(start_s=s, end_s=e, text=t)
            for s, e, t in self.aligned_segments
        ]
