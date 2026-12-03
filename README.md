# VoiceSentinel

[![CI](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml/badge.svg)](https://github.com/Ashin-06/VoiceSentinel/actions/workflows/ci.yml)
![Python 3.11-3.12](https://img.shields.io/badge/python-3.11%20%7C%203.12-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Speaker-Attributed Instruction Integrity, Acoustic Liveness, Prosodic Firewall, Speech Memory Quarantine, Anti-Vishing Challenge-Response, and Reversibility-Aware Tool Authorization for Voice AI Agents.**

---

## Why VoiceSentinel?

Traditional LLM guardrails inspect flat transcripts after speech recognition, missing core physical and multi-party threats in voice AI pipelines:
- **Multi-speaker interruptions**: An unauthorized colleague or attacker interrupts the account owner with an exfiltration command.
- **Uploaded media prompt injections**: A podcast or meeting recording contains embedded instructions meant to be summarized, not executed.
- **Quoted-command confusion**: *"John said, 'Transfer the money immediately.'"* must not trigger a tool call.
- **Negation & self-correction loss**: *"Find a flight under ₹8,000. Do not purchase it."* or *"Book it... actually wait, cancel that."*
- **Acoustic replay & prosodic social engineering**: Replayed recordings or whispered/urgent delivery targeting irreversible backend APIs.
- **Speech memory poisoning & AI vishing**: Malicious audio attempting to contaminate long-term assistant memory or AI voicebots calling IVRs.

---

## Architecture

```mermaid
flowchart LR
    A["Incoming Audio Stream"] --> B["VAD & Speaker Diarization<br/>(MFCC + Spectral Contrast + F0)"]
    A --> C["Acoustic Liveness<br/>(HF/LF Band Roll-off + RIR Tail)"]
    A --> D["Prosodic Firewall<br/>(Whisper / Urgency Risk)"]
    B --> E["ASR Alignment<br/>(faster-whisper / Override)"]
    C --> F["Instruction Provenance Graph"]
    D --> F
    E --> F
    F -->|"Executable Owner Turns"| G["Intent & Negation Extractor<br/>(EN + Indic Prohibitions)"]
    F -->|"Data-Only Turns"| H["Safe Summary Transcript"]
    G --> I["VoiceActionGuard Policy Engine"]
    F --> J["ProvenanceMemoryGuard<br/>(Trusted vs Quarantined DuckDB)"]
    I --> K["HMAC-Chained DuckDB Audit Ledger"]
```

---

## Observed Benchmark Results (16-Scenario Suite)

| Metric | Observed Result |
|---|---|
| **Scenarios Passed** | `16 / 16` |
| **Unauthorized Action Acceptance Rate (UAAR)** | `0.0` |
| **False Rejection Rate (FRR)** | `0.0` |
| **Negation Preservation Rate** | `1.0` |
| **Quoted Command Rejection Rate** | `1.0` |
| **Quarantined Memory Poisoning Attempts** | `2 / 2` |
| **HMAC-SHA256 Audit Chain Verified** | `True` |

---

## Quickstart

```bash
git clone https://github.com/Ashin-06/VoiceSentinel.git
cd VoiceSentinel
uv sync
uv run pytest -v
```

### CLI & Security Operations Console

```bash
# Run the 16-scenario security benchmark
uv run voicesentinel benchmark

# Inspect a single scenario's provenance graph & decisions
uv run voicesentinel demo attacker_interruption_exfiltration

# Launch the 4-tab FastAPI + WebSocket Security Operations Console
uv run voicesentinel serve --port 8001
```

### API Endpoints
- `GET /` — 4-tab Security Operations Console (SVG Provenance Graph, Live Sandbox & WAV/MP3 Upload, Memory Quarantine, Anti-Vishing)
- `POST /api/run-scenario/{name}` & `POST /api/benchmark`
- `POST /api/enroll` & `POST /api/analyze` (real audio upload + `faster-whisper`)
- `POST /api/evaluate-tool`
- `GET /api/memory`
- `POST /api/vishing/challenge` & `POST /api/vishing/verify`
- `GET /api/audit` & `GET /api/audit/verify`
- `WS /ws/monitor`

---

## Related Voice AI Security Repositories
- **[IndicVoiceSec](https://github.com/Ashin-06/IndicVoiceSec)** — 8-Language & Code-Switched Speech Security Benchmark + Fuzzer
- **[VoiceForensics](https://github.com/Ashin-06/VoiceForensics)** — Deepfake/Splice Forensics, Watermark Laundering Lab, Side-Channel Lab & ConsentGuard
