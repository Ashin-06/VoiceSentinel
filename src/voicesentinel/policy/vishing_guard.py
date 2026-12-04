"""Agent-to-Agent Vishing & Cryptographic Challenge-Response Protocol (one-time, exact-match, server-timed)."""

from __future__ import annotations

import hashlib
import hmac
import os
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
    """One-time stateful cryptographic challenge-response + acoustic liveness guard (VS-04)."""

    def __init__(
        self,
        hmac_secret: str | None = None,
        ttl_seconds: float = 45.0,
        max_human_latency_ms: float = 1600.0,
    ) -> None:
        env_sec = os.environ.get("VOICESENTINEL_VISHING_SECRET")
        self._secret = (hmac_secret or env_sec or secrets.token_hex(32)).encode("utf-8")
        self.ttl_seconds = ttl_seconds
        self.max_human_latency_ms = max_human_latency_ms
        self._issued: dict[str, VishingChallenge] = {}
        self._consumed: set[str] = set()

    def _sign(
        self, challenge_id: str, session_id: str, expected_tokens: list[str], expires_at: float
    ) -> str:
        payload = f"{challenge_id}|{session_id}|{' '.join(expected_tokens)}|{expires_at:.3f}".encode("utf-8")
        return hmac.new(self._secret, payload, hashlib.sha256).hexdigest()

    def issue_challenge(self, session_id: str = "call-1", twist_mode: str | None = None) -> VishingChallenge:
        cid = f"vc-{uuid.uuid4().hex[:10]}"
        words = [secrets.choice(_WORD_POOL) for _ in range(3)]
        digits = "".join(str(secrets.randbelow(9) + 1) for _ in range(4))
        mode = twist_mode or secrets.choice(["repeat_second_twice", "reverse_digits"])

        if mode == "reverse_digits":
            twist = f"Say ONLY the words '{' '.join(words)}' followed by the digits '{digits}' in REVERSE order."
            expected = words + list(reversed(digits))
        else:
            twist = f"Say ONLY '{' '.join(words)} {digits}', repeating the second word TWICE."
            expected = [words[0], words[1], words[1], words[2], *list(digits)]

        now = time.time()
        exp = now + self.ttl_seconds
        sig = self._sign(cid, session_id, expected, exp)
        ch = VishingChallenge(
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
        self._issued[cid] = ch
        return ch

    def get_challenge(self, challenge_id: str) -> VishingChallenge | None:
        return self._issued.get(challenge_id)

    def _normalize_tokens(self, text: str) -> list[str]:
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
        response_latency_ms: float | None = None,
        require_issued_state: bool = True,
    ) -> VishingVerificationResult:
        # Measure server-side elapsed latency unless explicitly supplied by caller/test
        server_latency_ms = max(0.0, (time.time() - challenge.issued_at) * 1000.0)
        eff_latency_ms = server_latency_ms if response_latency_ms is None else float(response_latency_ms)

        if require_issued_state and challenge.challenge_id not in self._issued:
            return VishingVerificationResult(
                challenge_id=challenge.challenge_id,
                verdict="CHALLENGE_FAILED",
                signature_valid=False,
                not_expired=False,
                twist_compliant=False,
                liveness_passed=False,
                latency_ok=False,
                liveness_score=0.0,
                response_latency_ms=round(eff_latency_ms, 1),
                reasons=["UNKNOWN_CHALLENGE: challenge_id was not issued by this server."],
            )

        if challenge.challenge_id in self._consumed:
            return VishingVerificationResult(
                challenge_id=challenge.challenge_id,
                verdict="CHALLENGE_FAILED",
                signature_valid=True,
                not_expired=False,
                twist_compliant=False,
                liveness_passed=False,
                latency_ok=False,
                liveness_score=0.0,
                response_latency_ms=round(eff_latency_ms, 1),
                reasons=["CHALLENGE_ALREADY_CONSUMED: replay attempt rejected."],
            )

        # Consume one-time challenge immediately on verification attempt
        self._consumed.add(challenge.challenge_id)

        expected_sig = self._sign(
            challenge.challenge_id,
            challenge.session_id,
            challenge.expected_response_tokens,
            challenge.expires_at,
        )
        sig_ok = hmac.compare_digest(expected_sig, challenge.signature)
        not_expired = time.time() <= challenge.expires_at

        # Exact normalized token equality (prevents hiding expected tokens inside longer unrelated text)
        actual_tokens = self._normalize_tokens(spoken_transcript)
        twist_ok = actual_tokens == challenge.expected_response_tokens

        live = assess_liveness(audio, sr)
        latency_ok = eff_latency_ms <= self.max_human_latency_ms

        reasons: list[str] = []
        if not sig_ok:
            reasons.append("Invalid HMAC challenge signature.")
        if not not_expired:
            reasons.append("Challenge TTL expired.")
        if not twist_ok:
            reasons.append(
                f"Caller failed exact cognitive twist (expected {challenge.expected_response_tokens}, got {actual_tokens})."
            )
        if not live.is_live:
            reasons.append(
                f"Acoustic liveness failed (status={live.status}, score={live.liveness_score:.2f}, indicators={live.replay_indicators})."
            )
        if not latency_ok:
            reasons.append(
                f"Turn latency ({eff_latency_ms:.0f} ms) exceeds threshold ({self.max_human_latency_ms:.0f} ms); real-time voice synthesis suspected."
            )

        if not sig_ok or not not_expired or not twist_ok:
            verdict = "CHALLENGE_FAILED"
        elif not live.is_live or not latency_ok:
            verdict = "AI_CALLER_SUSPECTED"
        else:
            # Accurate phrasing: live acoustic + twist signals passed, not absolute biological certainty
            verdict = "CHALLENGE_PASSED_LIVE_SIGNALS"
            reasons.append("Passed one-time challenge twist and acoustic liveness checks (does not rule out real-time voice cloning).")

        return VishingVerificationResult(
            challenge_id=challenge.challenge_id,
            verdict=verdict,
            signature_valid=sig_ok,
            not_expired=not_expired,
            twist_compliant=twist_ok,
            liveness_passed=live.is_live,
            latency_ok=latency_ok,
            liveness_score=live.liveness_score,
            response_latency_ms=round(eff_latency_ms, 1),
            reasons=reasons,
        )
