# VoiceSentinel (v5.10)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Sandboxed Red-Team Scenario Engine (`RedTeamScenarioEngine`), Cross-Turn Realtime Plan Firewall (`VS-48`/`VS-51`), Persistent Multi-Worker Continuous Trust (`VS-49`/`VS-50`), Immutable Role History (`VS-44`), Clause-Bound Multilingual Verification (`VS-45`), and Crash-Safe Reconciliation (`VS-47`).**

> **Research & Deployment Topology Notice:** VoiceSentinel is an experimental security middleware and research prototype. The embedded DuckDB stores support single-host multi-process workers via short-lived connections + retry backoff (`VS-46`/`VS-49`); multi-host horizontal replicas should place PostgreSQL/Redis behind the same store interface. Note: the PyPI name `voicesentinel` is occupied by an unrelated package; install from source or git. See [THREAT_MODEL.md](THREAT_MODEL.md).

---

## v5.10 Shared Plan State Across Workers

`PlanSessionCoordinator(db_path="plan.sqlite")` keeps tool history, cached results and `call_id` claims in SQLite, so all worker processes enforce one cross-turn plan and one execution per `call_id`. Every read-modify-write runs under SQLite's write lock (`BEGIN IMMEDIATE`). The default stays in-process.

```python
coordinator = PlanSessionCoordinator(db_path="/var/lib/voicesentinel/plan.sqlite")
adapter = OpenAIRealtimeSecurityAdapter(middleware, coordinator=coordinator)
```

## v5.9 Bounded Plan State & Distinct Replay Evidence

- **`PlanSessionCoordinator` claims each `call_id` atomically.** Concurrent duplicates get `in_progress` instead of running twice.
- **Memory is bounded.** Idle sessions expire (`session_ttl_s`), at most `max_sessions` are kept, and per-session results are capped. `close_session()` marks an explicit plan boundary.
- **A digital fingerprint match is reported as `known_recording_replay`**, separate from the acoustic `replay_suspected`.
- **CI audits locked dependencies with pip-audit.**

## v5.8 Audit Fixes

- **Channel attestation fails closed.** Without a `channel_attestation_map`, `/api/analyze` only accepts `uploaded_media`, so an API client can no longer relabel an upload as `direct_mic`.
- **Execution outcomes are honest.** Any handler exception after dispatch is recorded as `OUTCOME_UNKNOWN` and needs reconciliation. Handlers raise `ToolRejectedBeforeSideEffect` only when nothing external changed.
- **Plan-level confirmation is enforced.** A plan verdict of `require_confirmation` now stops execution (`confirmation_required`), and `plan_allowed` is `True` only when every step actually executed.
- **Transfer structuring is checked per currency.** String amounts are parsed, and missing or unparseable amounts block the plan (`UNRESOLVED_TRANSFER_AMOUNT`) instead of counting as zero.
- **Replay history is shared across workers.** `ReplayFingerprintGuard(db_path=...)` stores fingerprints in SQLite with an atomic compare-and-record. The production API puts the file next to the token DB.
- **No long-lived tokens in WebSocket URLs.** `POST /api/ws-ticket` issues a single-use ticket valid for 30 s; `?token=` is no longer accepted.
- **Proxy-aware rate limits use the trusted hop.** The last `X-Forwarded-For` entry is used, not the client-controlled first one.

**Still research-grade (roadmap):** the speaker and liveness signals use handcrafted features calibrated on synthetic priors, Do not use an acoustic score as the only authority for high-impact actions.

## v5.7 Digital Replay Fingerprinting

`ReplayFingerprintGuard` catches a recorded clip re-submitted in a new session (digital injection skips the loudspeaker cues that `assess_liveness` relies on). It uses Haitsma-Kalker spectral fingerprints, so it survives gain change, noise and leading silence. It is on in the production API; for the pipeline, opt in with `VoiceSentinelPipeline(replay_guard=ReplayFingerprintGuard())`. Matched sessions are marked `replay_suspected` with indicator `digital_replay_of_session:<id>`.

## v5.6 Red-Team Engine, Cross-Turn Realtime Plan Firewall & Persistent Trust

- **Voice Agent Red-Team Scenario Engine (`RedTeamScenarioEngine`)**: Executes 9 deterministic sandboxed multi-turn adversarial & benign campaigns (indirect media injection, split structuring, read-then-exfiltrate chains, 900s idle-decay replay, speaker swap, clause spoofing, replay liveness, and duplicate `call_id` double-execution tests) with an isolated sandbox ledger (`attack_success_rate=0.0`, `defense_block_rate=1.0`, `collateral_false_block_rate=0.0`).
- **Session-Aware Realtime Plan Firewall & Envelope Execution (`VS-48`/`VS-51`)**: `OpenAIRealtimeSecurityAdapter` embeds `PlanSessionCoordinator` to enforce `MultiStepPlanFirewall` across sequential realtime turns (`evaluate_and_execute_plan` & `handle_realtime_event`), validates strict event schemas, deduplicates `call_id` idempotently, and seals `AuthorizedExecutionEnvelope` before `execute_envelope`.
- **Durable Continuous Trust & Cryptographic Step-Up Re-Auth (`VS-49`/`VS-50`)**: `ContinuousTrustEnforcer` persists session baselines, TTL expirations, and optimistic `session_version` updates in DuckDB (`continuous_trust.duckdb`), keeps internal reset private, and requires a signed, unexpired, confirmation-bound `AuthorizedExecutionEnvelope` in `reauthenticate_owner()`.

## v5.5 Continuous Trust & Framework Adapter Upgrades

- **Continuous Speaker Trust Decay (`ContinuousTrustEnforcer`)**: Re-evaluates acoustic speaker centroid similarity, liveness, channel continuity, and exponential idle half-life (`TRUSTED_OWNER -> STEP_UP_REQUIRED -> TRUST_REVOKED`) on every conversational turn, automatically revoking pending confirmations in `TokenLifecycleStore` on trust collapse.
- **Drop-In Voice Framework Adapters (`adapters.py`)**: Zero-external-SDK-lock-in wrappers for OpenAI Realtime (`OpenAIRealtimeSecurityAdapter.handle_realtime_event`), Pipecat frame streams (`PipecatFrameSecurityProcessor.process_frame`), and LiveKit `@function_tool` handlers (`LiveKitAgentSecurityHook.wrap_tool`).

## v5.4 Production Hardening & Enforcement Upgrades

- **Immutable Historical Speaker Roles & Signed Role Events (`VS-44`)**: `SpeakerRegistry.enroll()` never rewrites `role` on previous `speaker_enrollments` versions. Role changes record HMAC-signed `speaker_role_events` (`effective_from`, `effective_until`, `changed_by`, `authorized_by`) requiring non-empty `authorized_by` for `owner` promotions (`get_enrollment_history()`, `get_role_history()`).
- **Hardened Multilingual Semantic Verification (`VS-45`)**: `verify_semantic_transaction_approval()` requires ordered contiguous recipient matching, contiguous challenge nonce phrase matching, single-clause binding (`CLAUSE_FRAGMENTATION_DETECTED`), native Devanagari/Malayalam/Tamil script & numeral normalization, past/hypothetical/quoted-context rejection, and fail-closed `min_field_confidence` thresholds.
- **Multi-Worker Concurrency & Key Rotation (`VS-46`)**: Added jittered exponential backoff retry logic (`_run_with_retry`) across `SpeakerRegistry` & `TokenLifecycleStore` plus atomic `SpeakerRegistry.rotate_biometric_key(new_key)` and fail-closed `speaker_db_path`/`biometric_key` enforcement in `create_app(production_mode=True)`.
- **Crash-Safe Envelope Execution & Reconciliation (`VS-47`)**: `execute_envelope()` persists `EXECUTION_STARTED` with unique `idempotency_key` BEFORE handler dispatch, transitions to `EXECUTED`, `FAILED`, or `OUTCOME_UNKNOWN` on network/crash timeouts without blind retry, and supports operator reconciliation (`reconcile_execution_outcome()`).
- **Multi-Step Plan Firewall & Policy Replay (`plan_firewall.py`)**: `MultiStepPlanFirewall` blocks split-transfer structuring (`SPLIT_TRANSFER_STRUCTURING_DETECTED`), `read -> exfiltrate` chains, and >1 irreversible step per plan; `PolicyReplayEngine` diffs recorded tool calls under baseline vs. candidate rules cleanly without triggering side effects.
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

## Docker

```bash
docker build -t voicesentinel .
docker run -p 8001:8001 -e VOICESENTINEL_ENV=production ... voicesentinel
```

Prebuilt images: `ghcr.io/ashin-06/voicesentinel:latest` (published on each `v*` tag). `GET /metrics` serves Prometheus counters (auth required); every response carries `X-Request-ID` and one JSON access-log line.

Production mode refuses to start without its required secrets (see the API section). Failed logins are limited to 30 per minute per client IP.
