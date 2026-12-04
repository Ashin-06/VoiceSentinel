# VoiceSentinel (v5.0)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Durable Voice-Agent Authorization Firewall: Persistent Atomic `TokenLifecycleStore`, Strict `ToolRegistry` Argument Schemas, Human-Readable `TransactionConfirmation`, Attested Telephony Timing, and Session Trust Continuity.**

> **Research Status Notice:** VoiceSentinel is an experimental research middleware and security architecture prototype — not a production-certified enterprise security appliance. Note: the PyPI name `voicesentinel` is occupied by an unrelated package; install from source or git.

---

## v5.0 Enforcement Upgrades

- **Durable Persistent `TokenLifecycleStore` (`VS-31`)**: Authorization-token issuance, one-time atomic consumption, and revocation are persisted in a thread-locked DuckDB `authorization_tokens` table so state survives restarts and spans workers safely.
- **Trusted Media Playback & Response-Onset Attestation (`VS-32`/`VS-33`)**: `POST /api/vishing/playback-complete` and `POST /api/vishing/response-onset` require `"telephony_media"` gateway permission and bind timestamps to `media_stream_id`; missing onset timestamps fall back to explicitly flagged `latency_advisory_only=True` timing.
- **Strict `ToolRegistry` Schemas & Duplicate Rejection (`VS-34`)**: `ToolRegistry.register` rejects duplicate canonical names or alias collisions (`ValueError`); `validate_arguments` validates nesting depth, required/allowed keys, finite positive amounts, currency allowlists (`INR`/`USD`/`EUR`), and safe relative file paths (`INVALID_TOOL_ARGUMENTS`).
- **Human-Readable `TransactionConfirmation`**: Every write/high-impact `PolicyDecision` renders a structured `TransactionConfirmation` bound to exact arguments (`arguments_hash`) and canonical action.
- **Voice Session Trust Continuity (`VoiceSessionTrustTracker`)**: Monitors mid-session speaker switches, new participant arrivals, channel switches, and liveness drops across turns.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceSentinel.git
cd VoiceSentinel
uv sync --frozen
uv run pytest -v
```

```bash
uv run voicesentinel benchmark
uv run voicesentinel serve --port 8001        # Hardened production API
uv run voicesentinel serve --sim --port 8001  # Isolated simulation sandbox UI
```

## Related Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** · **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)**
