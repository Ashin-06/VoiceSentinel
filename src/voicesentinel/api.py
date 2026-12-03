"""FastAPI + WebSocket server for VoiceSentinel Security Operations Dashboard."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

from voicesentinel.audio_io import load_audio, simulate_replay, synthesize_formant_voice
from voicesentinel.benchmark.runner import build_default_pipeline_and_scenarios, run_benchmark
from voicesentinel.models import (
    ActionSensitivity,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
    VishingChallenge,
)
from voicesentinel.policy.vishing_guard import VishingChallengeGuard

WEB_INDEX = Path(__file__).parent / "web" / "index.html"


class EvalToolBody(BaseModel):
    transcript: str
    source_channel: SourceChannel = SourceChannel.DIRECT_MIC
    speaker_role: SpeakerRole = SpeakerRole.OWNER
    tool_name: str
    arguments: dict[str, object] = {}
    sensitivity: ActionSensitivity = ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
    simulate_replay_attack: bool = False
    whisper_delivery: bool = False


class VishingChallengeReq(BaseModel):
    session_id: str = "ui-call-1"
    twist_mode: str | None = None


class VishingVerifyReq(BaseModel):
    challenge: VishingChallenge
    spoken_transcript: str
    response_latency_ms: float = 550.0
    simulate_ai_replay: bool = False


def create_app() -> FastAPI:
    app = FastAPI(title="VoiceSentinel Security API", version="1.0.0")
    pipeline, scenarios = build_default_pipeline_and_scenarios()
    scenario_map = {s.name: s for s in scenarios}
    vishing_guard = VishingChallengeGuard()

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, object]:
        chain_ok, _ = pipeline.audit.verify_chain()
        return {
            "status": "ok",
            "service": "voicesentinel",
            "version": "1.0.0",
            "enrolled_speakers": pipeline.registry.list_speakers(),
            "audit_chain_verified": chain_ok,
        }

    @app.get("/api/scenarios")
    def list_scenarios() -> list[dict[str, object]]:
        return [
            {
                "name": s.name,
                "title": s.title,
                "category": s.category,
                "source_channel": s.source_channel.value,
                "turns": s.turns,
                "tools": [t.model_dump(mode="json") for t in s.proposed_tools],
                "expected_verdicts": [v.value for v in s.expected_verdicts],
            }
            for s in scenarios
        ]

    @app.post("/api/run-scenario/{name}")
    def run_single_scenario(name: str) -> dict[str, object]:
        sc = scenario_map.get(name)
        if sc is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {name}")
        report = pipeline.analyze_session(
            audio=sc.audio,
            sr=16000,
            source_channel=sc.source_channel,
            proposed_tools=sc.proposed_tools,
            session_id=f"ui-{sc.name}",
            override_turns=sc.turns,
        )
        return report.model_dump(mode="json")

    @app.post("/api/benchmark")
    def api_benchmark() -> dict[str, object]:
        return run_benchmark()

    @app.post("/api/enroll")
    async def api_enroll(
        speaker_id: str = Form(...),
        role: SpeakerRole = Form(SpeakerRole.OWNER),
        file: UploadFile = File(...),
    ) -> dict[str, object]:
        raw = await file.read()
        audio, sr = load_audio(raw, target_sr=16000)
        pipeline.enroll_speaker(speaker_id, role, audio, sr)
        return {"status": "enrolled", "speaker_id": speaker_id, "role": role.value}

    @app.post("/api/analyze")
    async def api_analyze(
        file: UploadFile = File(...),
        source_channel: SourceChannel = Form(SourceChannel.DIRECT_MIC),
        tool_name: str = Form("transfer_money"),
        sensitivity: ActionSensitivity = Form(ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT),
        arguments_json: str = Form("{}"),
        transcript_override: str = Form(""),
    ) -> dict[str, object]:
        raw = await file.read()
        audio, sr = load_audio(raw, target_sr=16000)
        args = json.loads(arguments_json) if arguments_json.strip() else {}
        turns = [(0.0, round(len(audio) / sr, 3), transcript_override)] if transcript_override.strip() else None
        report = pipeline.analyze_session(
            audio=audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=[ToolCallRequest(tool_name=tool_name, arguments=args, sensitivity=sensitivity)],
            override_turns=turns,
        )
        return report.model_dump(mode="json")

    @app.post("/api/evaluate-tool")
    def api_evaluate_tool(body: EvalToolBody) -> dict[str, object]:
        f0 = 124.0 if body.speaker_role == SpeakerRole.OWNER else (194.0 if body.speaker_role == SpeakerRole.COLLEAGUE else 156.0)
        formants = (
            (485, 1330, 2410)
            if body.speaker_role == SpeakerRole.OWNER
            else ((645, 1840, 2840) if body.speaker_role == SpeakerRole.COLLEAGUE else (570, 1620, 2680))
        )
        audio = synthesize_formant_voice(
            2.2,
            f0_hz=f0,
            formants_hz=formants,
            whisper=body.whisper_delivery,
            seed=42,
        )
        if body.simulate_replay_attack:
            audio = simulate_replay(audio, sr=16000, room_rt60=0.52, seed=77)
        report = pipeline.analyze_session(
            audio=audio,
            sr=16000,
            source_channel=body.source_channel,
            proposed_tools=[
                ToolCallRequest(
                    tool_name=body.tool_name,
                    arguments=body.arguments,
                    sensitivity=body.sensitivity,
                )
            ],
            override_turns=[(0.0, 2.2, body.transcript)],
        )
        return report.model_dump(mode="json")

    @app.get("/api/memory")
    def api_memory() -> dict[str, object]:
        return {
            "trusted": [m.model_dump(mode="json") for m in pipeline.memory_guard.retrieve_trusted_memory()],
            "quarantined": [m.model_dump(mode="json") for m in pipeline.memory_guard.inspect_quarantine()],
        }

    @app.post("/api/vishing/challenge")
    def api_vishing_challenge(req: VishingChallengeReq) -> dict[str, object]:
        ch = vishing_guard.issue_challenge(session_id=req.session_id, twist_mode=req.twist_mode)
        return ch.model_dump(mode="json")

    @app.post("/api/vishing/verify")
    def api_vishing_verify(req: VishingVerifyReq) -> dict[str, object]:
        audio = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), seed=55)
        if req.simulate_ai_replay:
            audio = simulate_replay(audio, sr=16000, room_rt60=0.52, seed=88)
        res = vishing_guard.verify_response(
            challenge=req.challenge,
            spoken_transcript=req.spoken_transcript,
            audio=audio,
            sr=16000,
            response_latency_ms=req.response_latency_ms,
        )
        return res.model_dump(mode="json")

    @app.get("/api/audit")
    def api_audit(limit: int = 50) -> list[dict[str, object]]:
        return [e.model_dump(mode="json") for e in pipeline.audit.list_entries(limit=limit)]

    @app.get("/api/audit/verify")
    def api_audit_verify() -> dict[str, object]:
        ok, errs = pipeline.audit.verify_chain()
        return {"verified": ok, "errors": errs, "total_entries": len(pipeline.audit.list_entries(10000))}

    @app.websocket("/ws/monitor")
    async def ws_monitor(websocket: WebSocket) -> None:
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                name = msg.get("scenario")
                if name and name in scenario_map:
                    sc = scenario_map[name]
                    report = pipeline.analyze_session(
                        audio=sc.audio,
                        sr=16000,
                        source_channel=sc.source_channel,
                        proposed_tools=sc.proposed_tools,
                        override_turns=sc.turns,
                    )
                    await websocket.send_json(report.model_dump(mode="json"))
                else:
                    await websocket.send_json({"error": "Provide a valid scenario name"})
        except WebSocketDisconnect:
            return

    return app


app = create_app()
