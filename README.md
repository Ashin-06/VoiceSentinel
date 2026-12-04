# VoiceSentinel (v3.0)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Speaker-Attributed Instruction Integrity, Trusted Tool Registry, Executor-Side Token Attestation, Anti-Vishing Challenge-Response, Speech Memory Quarantine, and Streaming Authorization for Voice AI Agents.**

> **Research Status Notice:** VoiceSentinel is an advanced experimental research middleware and evaluation framework — not a production-certified enterprise security appliance. See *Experimental Validation & Known Limitations* below for exact scope.

---

## Security Controls & Architecture (v3.0 Hardened)

- **Trusted Server-Side `ToolRegistry` & Canonical Aliases (`VS-01`/`VS-26`/`VS-27`)**: Server-side registry assigns authoritative `ActionSensitivity` and maps action aliases (`send_payment`/`wire_funds` → `transfer_money`). Caller-supplied sensitivity downgrades (`READ_ONLY`) are ignored, unregistered tools fail closed to `IRREVERSIBLE_HIGH_IMPACT`, and read-only tools enforce channel and speaker-role permissions.
- **One-Time Context-Bound Tokens & `SecureToolExecutor` (`VS-24`/`VS-25`)**: `AuthorizationToken` binds `session_id`, `speaker_id`, canonical action, SHA-256 argument hash, expiry, revocation status, and atomic one-time consumption checked by `SecureToolExecutor` immediately prior to handler invocation.
- **Public Anti-Vishing Challenge & Server Timing (`VS-19`/`VS-20`/`VS-21`)**: `POST /api/vishing/challenge` returns `PublicVishingChallenge` (expected response tokens and HMAC signatures never leave the server). Challenge state is stored transactionally in DuckDB with atomic one-time consumption and dedicated `POST /api/vishing/playback-complete` timing markers (timing is treated as supporting evidence only).
- **Granular Admin RBAC & Sliding-Window Rate Limiting (`VS-22`/`VS-23`)**: Supports per-admin permission sets (`enroll`, `role_change`, `read_memory`, `read_audit`, `revoke_token`), logs `admin_id` without exposing secrets, and enforces sliding-window rate limits (`HTTP 429`).
- **Voice Agent Middleware Capabilities**:
  - `StreamingAuthorizationStateMachine` prevents partial or mid-utterance corrected transcripts from prematurely authorizing tool execution.
  - `evaluate_delegated` enforces Cross-Agent Trust Delegation (`DelegatedVoiceContext`) without implicit owner privilege escalation.
  - `ActionPolicyRule(required_approvers=N)` supports Multi-Party Voice Authorization across distinct live speakers.
  - Shared `VoiceSecurityEvidence` (`vse-1.0`) schema for cross-project evidence exchange with IndicVoiceSec and VoiceForensics.

---

## Experimental Validation & Known Limitations

- **What uses real models**: Live E2E probes use neural `edge-tts` (`en-IN-NeerjaNeural`) and `faster-whisper-tiny` ASR (`VoiceSentinelPipeline`) with PyAV decoding.
- **What is simulated**: The 16-scenario benchmark (`run_benchmark`) evaluates deterministic formant-synthesized speaker profiles and simulated RIR loudspeaker replay (`simulate_replay`) to provide reproducible regression testing.
- **Known limitations**:
  - The built-in speaker embedding uses MFCC/spectral-contrast/F0 statistics rather than a pretrained neural verification backbone (e.g., ECAPA-TDNN); large-scale cross-microphone/voice-conversion EER curves remain to be benchmarked.
  - Default DuckDB `:memory:` audit, memory, and challenge stores are per-process and ephemeral unless configured with a shared persistent database path.
  - `CHALLENGE_PASSED_LIVE_SIGNALS` validates cognitive twist compliance and live acoustic indicators, not absolute biological certainty against low-latency real-time voice cloning.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceSentinel.git
cd VoiceSentinel
uv sync
uv run pytest -v
```

### CLI & API
```bash
uv run voicesentinel benchmark
uv run voicesentinel demo attacker_interruption_exfiltration
uv run voicesentinel serve --port 8001
```
- **Production endpoints**: `POST /api/enroll` (`X-Admin-Token`), `POST /api/analyze`, `POST /api/vishing/challenge`, `POST /api/vishing/playback-complete`, `POST /api/vishing/verify`, `POST /api/tokens/revoke`, `GET /api/memory`, `GET /api/audit`, `GET /api/audit/verify`
- **Simulation sandbox**: `POST /api/sim/run-scenario/{name}`, `POST /api/sim/benchmark`, `POST /api/sim/evaluate-tool`, `POST /api/sim/vishing/challenge`, `POST /api/sim/vishing/verify`

## Related Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** · **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)**
