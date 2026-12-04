# VoiceSentinel Threat Model (STRIDE)

> **Scope:** Research middleware and tool-execution firewall protecting voice AI agents from audio prompt injection, replay/deepfake spoofing, speaker-role confusion, persistent memory poisoning, vishing automation, and confused-deputy tool execution.

---

## 1. Trust Boundaries

```
[Untrusted Audio / Telephony / Uploaded Media]
        │  (Boundary 1: Channel Attestation & Decode Limits)
        ▼
[Acoustic Liveness + Speaker Diarization + ASR]
        │  (Boundary 2: Provenance Isolation Graph + Session Trust Tracker)
        ▼
[Intent Extractor + ToolRegistry Schemas + VoiceActionGuard]
        │  (Boundary 3: HMAC-SHA256 Token + Durable DuckDB TokenLifecycleStore)
        ▼
[StepUpConfirmationFlow + SecureToolExecutor (@protect_tool)]
        │  (Boundary 4: Protected Side-Effect Handlers & Tamper-Evident AuditLedger)
        ▼
[External Tools / Payments / Filesystem / APIs]
```

## 2. STRIDE Threat & Control Matrix

| STRIDE Category | Concrete Voice-Agent Threat | Mitigating Control in VoiceSentinel | Residual Risk / Assumption |
| :--- | :--- | :--- | :--- |
| **Spoofing** | Replayed recordings or cloned voices impersonating the owner; unaligned ASR turns attributed to an adjacent owner turn. | Acoustic liveness check (`assess_liveness`), speaker confidence/margin gating (`SpeakerRegistry`), strict minimum-overlap ASR attribution (`VS-09`), anti-vishing dynamic twist challenge (`VishingChallengeGuard`). | Acoustic liveness & speaker embeddings are heuristic/research prototypes calibrated on synthetic speech; production deployments should pair them with certified anti-spoofing models. |
| **Tampering** | Mutating tool arguments between user confirmation and execution (TOCTOU), hidden nested arguments (`meta.amount`), alias bypassing, or log alteration. | Per-tool argument schema validation (`ToolRegistry`), recursive argument walking (`_walk_arguments`), SHA-256 `arguments_hash` binding on both `TransactionConfirmation` and `AuthorizationToken`, `StepUpConfirmationFlow`, HMAC-SHA256 `AuditLedger`. | `AuditLedger` HMAC detects tampering only when `VOICESENTINEL_AUDIT_SECRET` is stored safely outside the database host. |
| **Repudiation** | Disputing whether a high-impact action was confirmed or authorized by the live owner. | Hash-chained `AuditLedger` + `VoiceSecurityEvidence` (`vse-1.0`) + `TransactionConfirmation` recording `human_summary` and `arguments_hash`. | External SIEM / WORM sink recommended for non-repudiation across host compromise. |
| **Information Disclosure** | Unauthenticated API access leaking memory/audit logs, server-computed vishing answers leaking in API responses, error stack traces. | Universal fail-closed API key authentication (`create_app`), `PublicVishingChallenge` redacting expected response & signature (`VS-19`), minimal `/health`, global sanitized error handler. | Set `VOICESENTINEL_API_KEYS_JSON`, `VOICESENTINEL_TOKEN_SECRET`, and `VOICESENTINEL_VISHING_SECRET` via environment before setting `production_mode=True`. |
| **Denial of Service** | Oversized multi-hour audio uploads exhausting memory before inspection, unbounded rate-limiter maps. | `MAX_UPLOAD_BYTES` (10 MiB) check + `MAX_DECODED_SECONDS` (120s) duration check prior to sample decoding, bounded `RateLimiter(max_keys=4096)` eviction. | CPU-bound transcription (`faster-whisper`) should run in isolated worker pools under heavy concurrency. |
| **Elevation of Privilege** | Delegated sub-agents escalating privileges (`colleague` -> `owner`), background/media speakers triggering irreversible tools, `/api/sim/*` routes on prod servers. | `evaluate_delegated` hop/role/channel scope enforcement, complete isolation between `create_app()` and `create_sim_app()`, RBAC API permissions (`telephony_media`, `enroll`, `revoke_token`). | Tool handlers must exclusively be invoked through `SecureToolExecutor` / `VoiceSentinelMiddleware.protect_tool`; bypassing the middleware bypasses token enforcement. |
