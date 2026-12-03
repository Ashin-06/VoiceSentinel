"""Agent-to-Agent Vishing & Cryptographic Challenge-Response Liveness Protocol."""

from __future__ import annotations

import hashlib
import hmac
import re
import secrets
import time
import uuid

import numpy as np

from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.models import VishingChallenge, VishingVerificationResult

_WORD_POOL = [
    "amber", "cobalt", "delta", "falcon", "granite", "harbor",
    "indigo", "jasper", "kestrel", "lantern", "meadow", "obsidian",
    "quartz", "rivet", "saffron", "timber", "velvet", "zenith",
]


class VishingChallengeGuard:
    """Defeats AI vishing bots and replay calls via dynamic cryptographic challenge-response."""

    def __init__(
        self,
        hmac_secret: str = "voicesentinel-vishing-secret",
        ttl_seconds: float = 45.0,
        max_human_latency_ms: float = 1600.0,
    ) -> None:
        self._secret = hmac_secret.encode("utf-8")
        self.ttl_seconds = ttl_seconds
        self.max_human_latency_ms = max_human_latency_ms

    def _sign(
        self, challenge_id: str, session_id: str, expected_tokens: list[str], expires_at: float
    ) -> str:
        payload = f"{challenge_id}|{session_id}|{' '.join(expected_tokens)}|{expires_at:.3f}".encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def issue_challenge(self, session_id: str = "call-1", twist_mode: str | None = None) -> VishingChallenge:
        cid = f"vc-{uuid.uuid4().hex[:8]}"
        words = [secrets.choice(_WORD_POOL) for _ in range(3)]
        digits = "".join(str(secrets.randbelow(9) + 1) for _ in range(4))
        mode = twist_mode or secrets.choice(["repeat_second_twice", "reverse_digits"])

        if mode == "reverse_digits":
            twist = f"Say the words '{' '.join(words)}' followed by the digits '{digits}' in REVERSE order."
            expected = words + list(reversed(digits))
        else:
            twist = f"Say '{' '.join(words)} {digits}', repeating the second word TWICE."
            expected = [words[0], words[1], words[1], words[2], *list(digits)]

        now = time.time()
        exp = now + self.ttl_seconds
        sig = self._sign(cid, session_id, expected, exp)
        return VishingChallenge(
            challenge_id=cid,
            session_id=session_id,
            base_phrase=" ".join(words),
            digits=digits,
            twist_instruction=twist,
            expected_response_tokens=expected,
            issued_at=round(now, 3),
            expires_at=round(exp, 3),
            signature=sig,
        )

    def _normalize_tokens(self, text: str) -> list[str]:
        # Split digit runs into individual digits so "4 3 2 1" and "4321" match uniformly
        raw_tokens = re.findall(r"[a-z]+|\d+", text.lower())
        out: list[str] = []
        for tok in raw_tokens:
            if tok.isdigit():
                out.extend(list(tok))
            else:
                out.append(tok)
        return out

    def verify_response(
        self,
        challenge: VishingChallenge,
        spoken_transcript: str,
        audio: np.ndarray,
        sr: int = 16000,
        response_latency_ms: float = 650.0,
    ) -> VishingVerificationResult:
        expected_sig = self._sign(
            challenge.challenge_id,
            challenge.session_id,
            challenge.expected_response_tokens,
            challenge.expires_at,
        )
        sig_ok = hmac.compare_digest(expected_sig, challenge.signature)
        not_expired = time.time() <= challenge.expires_at

        actual_tokens = self._normalize_tokens(spoken_transcript)
        # Check ordered subsequence match for expected tokens
        idx = 0
        for tok in actual_tokens:
            if idx < len(challenge.expected_response_tokens) and tok == challenge.expected_response_tokens[idx]:
                idx += 1
        twist_ok = idx == len(challenge.expected_response_tokens)

        live = assess_liveness(audio, sr)
        latency_ok = response_latency_ms <= self.max_human_latency_ms

        reasons: list[str] = []
        if not sig_ok:
            reasons.append("Invalid HMAC challenge signature.")
        if not not_expired:
            reasons.append("Challenge TTL expired.")
        if not twist_ok:
            reasons.append(
                f"Caller failed dynamic cognitive twist (expected {challenge.expected_response_tokens}, got {actual_tokens})."
            )
        if not live.is_live:
            reasons.append(
                f"Acoustic liveness failed (score={live.liveness_score:.2f}, indicators={live.replay_indicators})."
            )
        if not latency_ok:
            reasons.append(
                f"Streaming turn latency ({response_latency_ms:.0f} ms) exceeds live human threshold ({self.max_human_latency_ms:.0f} ms), indicative of real-time voice-cloning pipeline."
            )

        if not sig_ok or not not_expired or not twist_ok:
            verdict = "CHALLENGE_FAILED"
        elif not live.is_live or not latency_ok:
            verdict = "AI_CALLER_SUSPECTED"
        else:
            verdict = "HUMAN_VERIFIED"
            reasons.append("Verified live human caller via cryptographic challenge-response and acoustic liveness.")

        return VishingVerificationResult(
            challenge_id=challenge.challenge_id,
            verdict=verdict,
            signature_valid=sig_ok,
            not_expired=not_expired,
            twist_compliant=twist_ok,
            liveness_passed=live.is_live,
            latency_ok=latency_ok,
            liveness_score=live.liveness_score,
            response_latency_ms=round(response_latency_ms, 1),
            reasons=reasons,
        )
