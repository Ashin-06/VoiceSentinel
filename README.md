# VoiceSentinel (v2.0)

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Speaker-Attributed Instruction Integrity, Acoustic Liveness, Prosodic Firewall, Speech Memory Quarantine, Anti-Vishing Challenge-Response, and Positive Tool Authorization for Voice AI Agents.**

---

## Security Controls (v2.0 Hardened)

- **Positive Tool Authorization (`VS-01`)**: Every non-read-only tool call must be explicitly present in the owner's `allowed_actions`; unrequested tools return `REQUIRE_CONFIRMATION` (`MISSING_POSITIVE_AUTHORIZATION`) or `DENY`.
- **Authenticated Enrollment & Anti-Role-Escalation (`VS-02`)**: `POST /api/enroll`, `GET /api/memory`, and `GET /api/audit` require `X-Admin-Token` (`VOICESENTINEL_ADMIN_TOKEN` or per-instance random token). Silent role escalation on an existing `speaker_id` fails with HTTP `409`.
- **Fail-Closed Acoustic Liveness (`VS-05`)**: Near-silent or short audio returns `is_live=False, status="insufficient_audio"` instead of passing liveness.
- **Nested & Formatted Argument Enforcement (`VS-12`)**: Recursively inspects nested dicts/lists and parses formatted/worded amounts (`"₹50,000"`, `"50k"`, `"fifty thousand"`).
- **One-Time Server-Timed Anti-Vishing (`VS-03`/`VS-04`)**: Production `POST /api/vishing/verify` requires actual uploaded caller audio transcribed server-side, enforces one-time challenge consumption, exact normalized token match, and server-side elapsed latency.
- **Thread-Safe DuckDB Audit & Ephemeral Secrets (`VS-14`/`VS-15`/`VS-16`)**: No hardcoded default HMAC secrets; thread-locked sequence allocation; paginated full-table chain verification.
- **Separated Production vs Simulation Routes (`VS-06`)**: Production `/api/analyze` requires real ASR; synthetic/override scenario runners live strictly under `/api/sim/*`.

---

## Experimental Validation & Known Limitations

- **What uses real models**: Live E2E probes use neural `edge-tts` (`en-IN-NeerjaNeural`) and `faster-whisper-tiny` ASR (`VoiceSentinelPipeline`) with PyAV decoding.
- **What is simulated**: The 16-scenario benchmark (`run_benchmark`) evaluates deterministic formant-synthesized speaker profiles and simulated RIR loudspeaker replay (`simulate_replay`) to provide reproducible regression testing.
- **Known limitations**:
  - The built-in speaker embedding uses MFCC/spectral-contrast/F0 statistics rather than a pretrained neural verification backbone (e.g., ECAPA-TDNN); EER/DET curves across real microphone/room/conversion conditions have not yet been benchmarked at scale.
  - Default DuckDB `:memory:` audit and memory databases are ephemeral unless initialized with a persistent file path.
  - Passing the anti-vishing dynamic cognitive challenge (`CHALLENGE_PASSED_LIVE_SIGNALS`) validates live acoustic and twist signals, not absolute biological certainty against low-latency real-time voice cloning.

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
- **Production endpoints**: `POST /api/enroll` (`X-Admin-Token`), `POST /api/analyze`, `POST /api/vishing/challenge`, `POST /api/vishing/verify`, `GET /api/memory`, `GET /api/audit`, `GET /api/audit/verify`
- **Simulation sandbox**: `POST /api/sim/run-scenario/{name}`, `POST /api/sim/benchmark`, `POST /api/sim/evaluate-tool`, `POST /api/sim/vishing/verify`

## Related Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** · **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)**
