# VoiceSentinel (v5.3)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Hardened Voice-Agent Authorization Firewall: AES-256-GCM Encrypted Persistent `SpeakerRegistry`, Multilingual Semantic Approval (`en`/`hi-en`/`ml-en`/`ta-en`), Immutable `AuthorizedExecutionEnvelope`, Durable DuckDB `TokenLifecycleStore`, and `VoiceSentinelMiddleware.for_production()`.**

> **Research Status Notice:** VoiceSentinel is an experimental research middleware and security architecture prototype — not a production-certified enterprise security appliance. Note: the PyPI name `voicesentinel` is occupied by an unrelated package; install from source or git. See [THREAT_MODEL.md](THREAT_MODEL.md) for STRIDE trust boundaries and residual risks.

---

## v5.3 Production Hardening & Enforcement Upgrades

- **AES-256-GCM Persistent `SpeakerRegistry` (`VS-40`)**: `SpeakerRegistry(db_path=..., biometric_key=...)` encrypts voiceprint templates at rest with AES-256-GCM (`speaker_enrollments`), supports template versioning and explicit deletion (`delete_speaker`), and participates in `VoiceSentinelMiddleware.is_durable` (`for_production()`).
- **Multilingual Semantic Transaction Approval (`VS-41`/`VS-42`)**: `verify_semantic_transaction_approval()` parses spoken word/Indic numerals (`five thousand`, `paanch hazaar`, `ambathayiram`), currencies, multi-word recipients (`"John Doe"`), negations, and ambiguity rather than naive substring matching, paired with `render_multilingual_approval_phrase()` (`en`, `hi-en`, `ml-en`, `ta-en`, explicit English fallback flag).
- **Immutable `AuthorizedExecutionEnvelope` (`VS-43`)**: `approve_step_up_envelope()` + `execute_envelope()` seal approval, confirmation ID, single-use token, canonical action, and exact arguments into one HMAC-signed frozen envelope and persist execution outcomes in DuckDB `execution_outcomes`.
- **Durable Confirmation & Fail-Closed Token Lifecycle (`VS-36`/`VS-37`)**: Pending confirmations persist in DuckDB `step_up_confirmations` with atomic transitions (`PENDING -> APPROVED -> TOKEN_ISSUED -> EXECUTED`, `EXPIRED`, `REVOKED`), linked directly to one-time token consumption. Unknown/unrecorded token IDs fail closed (`TOKEN_UNKNOWN_OR_UNRECORDED`), and unexpired tokens are never pruned.
- **Durable Persistent `TokenLifecycleStore` (`VS-31`)**: Authorization-token issuance, one-time atomic consumption, and revocation are persisted in a thread-locked DuckDB `authorization_tokens` table so state survives restarts and spans workers safely.
- **Trusted Media Playback & Response-Onset Attestation (`VS-32`/`VS-33`)**: `POST /api/vishing/playback-complete` and `POST /api/vishing/response-onset` require `"telephony_media"` gateway permission and bind timestamps to `media_stream_id`; missing onset timestamps fall back to explicitly flagged `latency_advisory_only=True` timing.
- **Strict `ToolRegistry` Schemas & Duplicate Rejection (`VS-34`)**: `ToolRegistry.register` rejects duplicate canonical names or alias collisions (`ValueError`); `validate_arguments` validates nesting depth, required/allowed keys, finite positive amounts, currency allowlists (`INR`/`USD`/`EUR`), and safe relative file paths (`INVALID_TOOL_ARGUMENTS`).
- **Human-Readable `TransactionConfirmation`**: Every write/high-impact `PolicyDecision` renders a structured `TransactionConfirmation` bound to exact arguments (`arguments_hash`) and canonical action.
- **Voice Session Trust Continuity (`VoiceSessionTrustTracker`)**: Monitors mid-session speaker switches, new participant arrivals, channel switches, and liveness drops across turns.

---

## Quickstart

```python
from voicesentinel import VoiceSentinelMiddleware, ToolCallRequest, SpeakerRole

mw = VoiceSentinelMiddleware()
# mw.pipeline.enroll_speaker("alice", SpeakerRole.OWNER, owner_audio)

@mw.protect_tool("transfer_money")
def transfer_money(to: str, amount: float, currency: str = "INR") -> str:
    return f"Sent {amount} {currency} to {to}"
```

```bash
git clone https://github.com/Ashin-06/VoiceSentinel.git
cd VoiceSentinel
uv sync --frozen
uv run pytest -v
```

```bash
uv run voicesentinel benchmark
uv run voicesentinel middleware-demo
uv run voicesentinel serve --port 8001        # Hardened production API
uv run voicesentinel serve --sim --port 8001  # Isolated simulation sandbox UI
```

## Related Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** · **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)**
