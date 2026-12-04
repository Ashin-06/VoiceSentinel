# VoiceSentinel (v5.2)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Hardened Voice-Agent Authorization Firewall: Challenge-Bound Step-Up Approval, Durable DuckDB Lifecycle (`TokenLifecycleStore`), Fail-Closed Token Enforcement, `VoiceSentinelMiddleware.for_production()`, Strict `ToolRegistry` Schemas, and Session Trust Continuity.**

> **Research Status Notice:** VoiceSentinel is an experimental research middleware and security architecture prototype — not a production-certified enterprise security appliance. Note: the PyPI name `voicesentinel` is occupied by an unrelated package; install from source or git. See [THREAT_MODEL.md](THREAT_MODEL.md) for STRIDE trust boundaries and residual risks.

---

## v5.2 Hardening & Enforcement Upgrades

- **Transaction-Specific Spoken Step-Up Approval (`VS-35`/`VS-39`)**: `StepUpConfirmationFlow.approve_confirmation()` rejects unrelated live utterances, bare `"yes"`, and negated phrases. Approval requires explicit affirmative verbs + server-issued one-time `challenge_nonce` + exact action/amount/currency/recipient terms (`required_terms`) — or an HMAC-verified second-channel `out_of_band_receipt` (`issue_oob_receipt`).
- **Durable Confirmation & Fail-Closed Token Lifecycle (`VS-36`/`VS-37`)**: Pending confirmations persist in DuckDB `step_up_confirmations` with atomic transitions (`PENDING -> APPROVED -> TOKEN_ISSUED -> EXECUTED`, `EXPIRED`, `REVOKED`), linked directly to one-time token consumption. Unknown/unrecorded token IDs fail closed (`TOKEN_UNKNOWN_OR_UNRECORDED`), and unexpired tokens are never pruned.
- **Explicit Durable SDK Configuration (`VS-38`)**: Use `VoiceSentinelMiddleware.for_production(db_dir, token_secret=..., audit_secret=...)` for persisted DuckDB state (`is_durable=True`). Passing `production_mode=True` with `:memory:` stores or ephemeral random secrets raises `RuntimeError`.
- **Drop-In `VoiceSentinelMiddleware` & OpenAI/LangGraph Adapters**: Wrap Python functions with `@mw.protect_tool(...)` or OpenAI/Anthropic/LangGraph payloads with `mw.execute_openai_tool_call(...)`; session trust degradation automatically revokes pending confirmations.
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
