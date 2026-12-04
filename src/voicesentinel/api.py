"""FastAPI + WebSocket server for VoiceSentinel v3.0 (RBAC admin, rate limiting, public vishing & ToolRegistry)."""

from __future__ import annotations

import hmac
import json
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile, WebSocket, WebSocketDisconnect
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
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB hard upload limit
ALL_ADMIN_PERMISSIONS = {"enroll", "role_change", "read_memory", "read_audit", "revoke_token"}


class RateLimiter:
    """Thread-safe sliding-window in-process rate limiter (VS-22)."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def check(self, key: str) -> None:
        now = time.time()
        cutoff = now - self.window_seconds
        with self._lock:
            dq = self._hits.setdefault(key, deque())
            while dq and dq[0] < cutoff:
                dq.popleft()
            if len(dq) >= self.max_requests:
                raise HTTPException(status_code=429, detail="Rate limit exceeded; retry later.")
            dq.append(now)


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


class PlaybackCompleteReq(BaseModel):
    challenge_id: str


class RevokeTokenReq(BaseModel):
    token_id: str
    reason: str = "owner_revoked"


class SimVishingVerifyReq(BaseModel):
    challenge: VishingChallenge
    spoken_transcript: str
    response_latency_ms: float = 550.0
    simulate_ai_replay: bool = False


def create_app(
    admin_token: str | None = None,
    admin_identities: dict[str, tuple[str, set[str]]] | None = None,
    rate_limit_per_min: int = 60,
) -> FastAPI:
    app = FastAPI(title="VoiceSentinel Security API", version="3.0.0")
    resolved_token = admin_token or os.environ.get("VOICESENTINEL_ADMIN_TOKEN") or secrets.token_urlsafe(24)
    app.state.admin_token = resolved_token

    # Granular admin identities: {admin_id: (token, permissions)} (VS-23)
    identities: dict[str, tuple[str, set[str]]] = {"root-admin": (resolved_token, set(ALL_ADMIN_PERMISSIONS))}
    if admin_identities:
        for aid, (tok, perms) in admin_identities.items():
            identities[aid] = (tok, set(perms))

    pipeline, scenarios = build_default_pipeline_and_scenarios()
    scenario_map = {s.name: s for s in scenarios}
    vishing_guard = VishingChallengeGuard()
    limiter = RateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0)

    def _authenticate_admin(x_admin_token: str | None) -> tuple[str, set[str]]:
        if not x_admin_token:
            raise HTTPException(status_code=401, detail="Unauthorized: X-Admin-Token required.")
        for aid, (tok, perms) in identities.items():
            if hmac.compare_digest(x_admin_token, tok):
                return aid, perms
        raise HTTPException(status_code=401, detail="Unauthorized: invalid X-Admin-Token.")

    def require_permission(perm: str):
        def _dep(x_admin_token: str | None = Header(default=None)) -> str:
            aid, perms = _authenticate_admin(x_admin_token)
            if perm not in perms:
                raise HTTPException(status_code=403, detail=f"Forbidden: admin '{aid}' lacks '{perm}' permission.")
            return aid

        return _dep

    def _rate_limit(route_tag: str):
        def _dep(request: Request) -> None:
            client_host = request.client.host if request.client else "unknown"
            limiter.check(f"{route_tag}:{client_host}")

        return _dep

    async def _read_bounded(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Audio upload exceeds {MAX_UPLOAD_BYTES} bytes limit.")
        return data

    @app.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @app.get("/health")
    def health() -> dict[str, object]:
        chain_ok, _ = pipeline.audit.verify_chain()
        return {
            "status": "ok",
            "service": "voicesentinel",
            "version": "3.0.0",
            "enrolled_speakers": pipeline.registry.list_speakers(),
            "audit_chain_verified": chain_ok,
        }

    # --- PRODUCTION SECURITY ENDPOINTS ---

    @app.post("/api/enroll", dependencies=[Depends(_rate_limit("enroll"))])
    async def api_enroll(
        speaker_id: str = Form(...),
        role: SpeakerRole = Form(SpeakerRole.GUEST),
        allow_role_change: bool = Form(False),
        file: UploadFile = File(...),
        admin_id: str = Depends(require_permission("enroll")),
        x_admin_token: str | None = Header(default=None),
    ) -> dict[str, object]:
        """Authenticated RBAC speaker enrollment & protected role change (VS-02/VS-23)."""
        if allow_role_change:
            _, perms = _authenticate_admin(x_admin_token)
            if "role_change" not in perms:
                raise HTTPException(status_code=403, detail="Forbidden: 'role_change' permission required.")
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        try:
            pipeline.registry.enroll(
                speaker_id, role, audio, sr, allow_role_change=allow_role_change
            )
        except ValueError as exc:
            pipeline.audit.append(
                session_id="admin-enroll",
                event_type="enroll_rejected",
                payload={
                    "admin_id": admin_id,
                    "speaker_id": speaker_id,
                    "requested_role": role.value,
                    "reason": str(exc),
                },
            )
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        pipeline.audit.append(
            session_id="admin-enroll",
            event_type="speaker_enrolled",
            payload={
                "admin_id": admin_id,
                "speaker_id": speaker_id,
                "role": role.value,
                "allow_role_change": allow_role_change,
            },
        )
        return {"status": "enrolled", "speaker_id": speaker_id, "role": role.value, "admin_id": admin_id}

    @app.post("/api/analyze", dependencies=[Depends(_rate_limit("analyze"))])
    async def api_analyze(
        file: UploadFile = File(...),
        source_channel: SourceChannel = Form(SourceChannel.DIRECT_MIC),
        tool_name: str = Form("transfer_money"),
        arguments_json: str = Form("{}"),
    ) -> dict[str, object]:
        """Production audio analysis endpoint (VS-06/VS-27): real ASR + server-assigned ToolRegistry sensitivity."""
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        try:
            args = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid arguments_json") from exc
        _, trusted_sens, _ = pipeline.guard.tool_registry.resolve(tool_name)
        report = pipeline.analyze_session(
            audio=audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=[ToolCallRequest(tool_name=tool_name, arguments=args, sensitivity=trusted_sens)],
            override_turns=None,
        )
        return report.model_dump(mode="json")

    @app.post("/api/vishing/challenge", dependencies=[Depends(_rate_limit("vishing_issue"))])
    def api_vishing_challenge(req: VishingChallengeReq) -> dict[str, object]:
        """VS-19: Return strictly the public challenge; expected tokens & HMAC stay exclusively server-side."""
        ch = vishing_guard.issue_challenge(session_id=req.session_id, twist_mode=req.twist_mode)
        return vishing_guard.to_public(ch).model_dump(mode="json")

    @app.post("/api/vishing/playback-complete", dependencies=[Depends(_rate_limit("vishing_playback"))])
    def api_vishing_playback_complete(req: PlaybackCompleteReq) -> dict[str, object]:
        """VS-20: Record server timestamp when challenge prompt playback finished."""
        try:
            ts = vishing_guard.mark_playback_complete(req.challenge_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"challenge_id": req.challenge_id, "playback_completed_at": ts}

    @app.post("/api/vishing/verify", dependencies=[Depends(_rate_limit("vishing_verify"))])
    async def api_vishing_verify(
        challenge_id: str = Form(...),
        file: UploadFile = File(...),
    ) -> dict[str, object]:
        """Production vishing verifier (VS-19/20/21): atomic one-time DuckDB consumption + ASR + audio."""
        ch = vishing_guard.get_challenge(challenge_id)
        if ch is None:
            raise HTTPException(status_code=404, detail="Unknown challenge_id")
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        segs = pipeline.asr.transcribe(audio, sr, language="en")
        transcript = " ".join(s.text for s in segs).strip()
        res = vishing_guard.verify_response(
            challenge=ch,
            spoken_transcript=transcript,
            audio=audio,
            sr=sr,
            response_latency_ms=None,
            require_issued_state=True,
        )
        return res.model_dump(mode="json")

    @app.post("/api/tokens/revoke")
    def api_tokens_revoke(
        req: RevokeTokenReq,
        admin_id: str = Depends(require_permission("revoke_token")),
    ) -> dict[str, object]:
        existed = pipeline.guard.revoke_token(req.token_id, req.reason)
        pipeline.audit.append(
            session_id="admin-revoke",
            event_type="token_revoked",
            payload={"admin_id": admin_id, "token_id": req.token_id, "reason": req.reason},
        )
        return {"token_id": req.token_id, "revoked": True, "previously_issued": existed}

    @app.get("/api/memory")
    def api_memory(_admin_id: str = Depends(require_permission("read_memory"))) -> dict[str, object]:
        return {
            "trusted": [m.model_dump(mode="json") for m in pipeline.memory_guard.retrieve_trusted_memory()],
            "quarantined": [m.model_dump(mode="json") for m in pipeline.memory_guard.inspect_quarantine()],
        }

    @app.get("/api/audit")
    def api_audit(limit: int = 50, _admin_id: str = Depends(require_permission("read_audit"))) -> list[dict[str, object]]:
        return [e.model_dump(mode="json") for e in pipeline.audit.list_entries(limit=limit)]

    @app.get("/api/audit/verify")
    def api_audit_verify() -> dict[str, object]:
        ok, errs = pipeline.audit.verify_chain()
        return {"verified": ok, "errors": errs, "total_entries": len(pipeline.audit.list_entries(100000))}

    # --- SIMULATION & BENCHMARK SANDBOX ROUTES ---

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

    @app.post("/api/sim/run-scenario/{name}")
    def sim_run_scenario(name: str) -> dict[str, object]:
        sc = scenario_map.get(name)
        if sc is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {name}")
        report = pipeline.analyze_session(
            audio=sc.audio,
            sr=16000,
            source_channel=sc.source_channel,
            proposed_tools=sc.proposed_tools,
            session_id=f"sim-{sc.name}",
            override_turns=sc.turns,
        )
        return report.model_dump(mode="json")

    @app.post("/api/sim/benchmark")
    def sim_benchmark() -> dict[str, object]:
        return run_benchmark()

    @app.post("/api/sim/evaluate-tool")
    def sim_evaluate_tool(body: EvalToolBody) -> dict[str, object]:
        """Simulation sandbox for testing policy rules over synthetic voices and supplied transcripts."""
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

    @app.post("/api/sim/vishing/challenge")
    def sim_vishing_challenge(req: VishingChallengeReq) -> dict[str, object]:
        """Simulation-only endpoint issuing full challenge data for interactive UI testing."""
        ch = vishing_guard.issue_challenge(session_id=req.session_id, twist_mode=req.twist_mode)
        return ch.model_dump(mode="json")

    @app.post("/api/sim/vishing/verify")
    def sim_vishing_verify(req: SimVishingVerifyReq) -> dict[str, object]:
        """Simulation-only vishing verifier using synthetic caller audio."""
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
