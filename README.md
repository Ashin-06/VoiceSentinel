# VoiceSentinel (v4.0)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Speaker-Attributed Instruction Integrity, Trusted Tool Registry, Executor-Side Token Attestation, Isolated Production vs Simulation Apps, Universal Route Authentication, and Decoded-Audio DoS Protection for Voice AI Agents.**

> **Research Status Notice:** VoiceSentinel is an experimental voice-agent security research framework and middleware prototype, not a production-certified security appliance. Note: the PyPI name `voicesentinel` is occupied by an unrelated package; install from source or git.

---

## v4.0 Live Red-Team Remediation

- **Complete Production vs Simulation Isolation**: Production `create_app()` has **zero `/api/sim/*` routes** and **zero pre-enrolled synthetic speakers**. Simulation and interactive demos run in an isolated `create_sim_app()` (`voicesentinel serve --sim`) with its own separate ephemeral keys — simulation tokens cannot authenticate against production `SecureToolExecutor`.
- **Universal Route Auth, Channel Attestation & Minimal `/health`**: Every API and WebSocket route except a minimal `/health` (`{"status": "ok", "service": "voicesentinel", "version": "4.0.0"}`) requires valid `X-Admin-Token` or `X-Service-Token` credentials with granular RBAC permissions. `/api/analyze` supports server-enforced `channel_attestation_map` so callers cannot self-assert `direct_mic`.
- **Production Mode Fail-Fast (`production_mode=True`)**: Refuses to start without persisted secrets (`VOICESENTINEL_TOKEN_SECRET`, `VOICESENTINEL_AUDIT_SECRET`, `VOICESENTINEL_VISHING_SECRET`), explicit admin/service tokens, and persistent non-`:memory:` DuckDB files.
- **Resource & DoS Protections**: `load_audio` enforces `MAX_DECODED_SECONDS = 120.0` before buffer allocation (blocking compressed audio bombs); `VoiceActionGuard` prunes expired tokens and caps tracked tokens; `RateLimiter` evicts stale buckets and supports authenticated/proxy-safe keying across all routes; `GET /api/audit/verify` counts rows via SQL `COUNT(*)`.
- **Dashboard XSS Hardening & Error Handling**: Escapes dynamic HTML/SVG strings in the simulation UI and maps malformed audio/inputs to HTTP `400`/`422` without tracebacks.

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceSentinel.git
cd VoiceSentinel
uv sync --frozen
uv run pytest -v
```

### CLI & Servers
```bash
uv run voicesentinel benchmark
uv run voicesentinel serve --port 8001        # Hardened production API
uv run voicesentinel serve --sim --port 8001  # Isolated simulation sandbox UI
```

## Related Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** · **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)**
