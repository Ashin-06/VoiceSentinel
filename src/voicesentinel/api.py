"""Hardened Production & Isolated Simulation FastAPI Apps for VoiceSentinel v4.0."""

from __future__ import annotations

import json
import os
import secrets
import threading
import time
from collections import deque
from pathlib import Path

from fastapi import (
    Depends,
    FastAPI,
    File,
    Form,
    Header,
    HTTPException,
    Request,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from voicesentinel._ct import ct_eq
from voicesentinel._obs import install_observability
from voicesentinel.acoustic.liveness import ReplayFingerprintGuard
from voicesentinel.acoustic.speaker import SpeakerRegistry
from voicesentinel.audio_io import load_audio, simulate_replay, synthesize_formant_voice
from voicesentinel.benchmark.runner import (
    build_default_pipeline_and_scenarios,
    run_benchmark,
)
from voicesentinel.models import (
    ActionSensitivity,
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
    VishingChallenge,
)
from voicesentinel.pipeline import VoiceSentinelPipeline
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.engine import VoiceActionGuard
from voicesentinel.policy.memory_guard import ProvenanceMemoryGuard
from voicesentinel.policy.vishing_guard import VishingChallengeGuard

WEB_INDEX = Path(__file__).parent / "web" / "index.html"
MAX_UPLOAD_BYTES = 10 * 1024 * 1024  # 10 MiB hard upload limit
ALL_PERMISSIONS = {
    "metrics",
    "enroll",
    "role_change",
    "read_memory",
    "read_audit",
    "verify_audit",
    "revoke_token",
    "analyze",
    "vishing",
    "telephony_media",
    "ws_monitor",
}


class RateLimiter:
    """Thread-safe sliding-window rate limiter with key eviction & optional trusted proxy forwarding."""

    def __init__(
        self,
        max_requests: int = 60,
        window_seconds: float = 60.0,
        max_keys: int = 4096,
        trust_proxy: bool = False,
    ) -> None:
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self.max_keys = max_keys
        self.trust_proxy = trust_proxy
        self._lock = threading.Lock()
        self._hits: dict[str, deque[float]] = {}

    def resolve_client_key(self, request: Request, caller_id: str | None = None) -> str:
        if caller_id:
            return f"id:{caller_id}"
        if self.trust_proxy:
            xff = request.headers.get("x-forwarded-for", "")
            if xff.strip():
                return f"ip:{xff.split(',')[-1].strip()}"  # last hop = added by our trusted proxy; earlier entries are client-controlled
        return f"ip:{request.client.host if request.client else 'unknown'}"

    def check(self, key: str) -> None:
        now = time.monotonic()  # immune to wall-clock jumps
        cutoff = now - self.window_seconds
        with self._lock:
            if len(self._hits) >= self.max_keys and key not in self._hits:
                stale = [k for k, q in self._hits.items() if not q or q[-1] < cutoff]
                for k in stale:
                    self._hits.pop(k, None)
                if len(self._hits) >= self.max_keys:
                    oldest = next(iter(self._hits))
                    self._hits.pop(oldest, None)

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
    media_stream_id: str = "telephony-stream-1"


class ResponseOnsetReq(BaseModel):
    challenge_id: str
    media_stream_id: str = "telephony-stream-1"


class RevokeTokenReq(BaseModel):
    token_id: str
    reason: str = "owner_revoked"


class SimVishingVerifyReq(BaseModel):
    challenge: VishingChallenge
    spoken_transcript: str
    response_latency_ms: float = 550.0
    simulate_ai_replay: bool = False


def _register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(ValueError)
    async def _value_error_handler(_request: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse(status_code=400, content={"detail": str(exc)})

    @app.exception_handler(Exception)
    async def _unhandled_error_handler(_request: Request, _exc: Exception) -> JSONResponse:
        return JSONResponse(status_code=500, content={"detail": "Internal server error"})


def create_app(
    admin_token: str | None = None,
    admin_identities: dict[str, tuple[str, set[str]]] | None = None,
    channel_attestation_map: dict[str, set[SourceChannel]] | None = None,
    rate_limit_per_min: int = 60,
    trust_proxy: bool = False,
    allowed_origins: set[str] | None = None,
    production_mode: bool = False,
    audit_db_path: str | Path = ":memory:",
    memory_db_path: str | Path = ":memory:",
    vishing_db_path: str | Path = ":memory:",
    token_db_path: str | Path = ":memory:",
    speaker_db_path: str | Path = ":memory:",
    replay_db_path: str | Path | None = None,
    biometric_key: str | None = None,
    pipeline: VoiceSentinelPipeline | None = None,
) -> FastAPI:
    """Create the hardened PRODUCTION VoiceSentinel app (zero /api/sim/* routes, durable encrypted stores)."""
    is_prod = production_mode or (os.environ.get("VOICESENTINEL_ENV", "").lower() == "production")
    env_admin = os.environ.get("VOICESENTINEL_ADMIN_TOKEN")
    resolved_bio_key = biometric_key or os.environ.get("VOICESENTINEL_BIOMETRIC_KEY")
    if is_prod:
        missing: list[str] = []
        if not (admin_token or env_admin or admin_identities):
            missing.append("admin_token / VOICESENTINEL_ADMIN_TOKEN / admin_identities")
        for var in ("VOICESENTINEL_TOKEN_SECRET", "VOICESENTINEL_AUDIT_SECRET", "VOICESENTINEL_VISHING_SECRET"):
            if not os.environ.get(var):
                missing.append(var)
        if not resolved_bio_key:
            missing.append("VOICESENTINEL_BIOMETRIC_KEY / biometric_key")
        if ":memory:" in (
            str(audit_db_path),
            str(memory_db_path),
            str(vishing_db_path),
            str(token_db_path),
            str(speaker_db_path),
        ):
            missing.append(
                "persistent audit_db_path, memory_db_path, vishing_db_path, token_db_path, and speaker_db_path (no :memory:)"
            )
        if missing:
            raise RuntimeError(f"Production mode startup blocked — missing persisted config: {', '.join(missing)}")

    app = FastAPI(title="VoiceSentinel Production Security API", version="5.10.0")
    _register_exception_handlers(app)

    resolved_token = admin_token or env_admin or secrets.token_urlsafe(24)
    app.state.admin_token = resolved_token

    identities: dict[str, tuple[str, set[str]]] = {"root-admin": (resolved_token, set(ALL_PERMISSIONS))}
    if admin_identities:
        for aid, (tok, perms) in admin_identities.items():
            identities[aid] = (tok, set(perms))

    # Clean production pipeline with durable SpeakerRegistry + TokenLifecycleStore
    prod_pipeline = pipeline or VoiceSentinelPipeline(
        registry=SpeakerRegistry(db_path=speaker_db_path, biometric_key=resolved_bio_key),
        guard=VoiceActionGuard(token_db_path=token_db_path),
        audit_ledger=AuditLedger(audit_db_path),
        memory_guard=ProvenanceMemoryGuard(memory_db_path),
        # Default lives beside the token DB so every worker sharing it also shares replay history.
        replay_guard=ReplayFingerprintGuard(db_path=str(replay_db_path) if replay_db_path else (
            None if str(token_db_path) == ":memory:" else str(Path(token_db_path).with_suffix(".replay.sqlite"))
        )),
    )
    vishing_guard = VishingChallengeGuard(db_path=vishing_db_path)
    limiter = RateLimiter(max_requests=rate_limit_per_min, window_seconds=60.0, trust_proxy=trust_proxy)
    auth_failures = RateLimiter(max_requests=30, window_seconds=60.0, trust_proxy=trust_proxy)  # 401s per client IP

    def _authenticate(x_admin_token: str | None, x_service_token: str | None = None) -> tuple[str, set[str]]:
        token = x_service_token or x_admin_token
        if not token:
            raise HTTPException(status_code=401, detail="Unauthorized: X-Admin-Token or X-Service-Token required.")
        for aid, (tok, perms) in identities.items():
            if ct_eq(token, tok):
                return aid, perms
        raise HTTPException(status_code=401, detail="Unauthorized: invalid credentials.")

    def require_permission(perm: str, route_tag: str):
        def _dep(
            request: Request,
            x_admin_token: str | None = Header(default=None),
            x_service_token: str | None = Header(default=None),
        ) -> str:
            try:
                aid, perms = _authenticate(x_admin_token, x_service_token)
            except HTTPException as exc:
                if exc.status_code == 401:
                    auth_failures.check(f"authfail:{auth_failures.resolve_client_key(request)}")
                raise
            limiter.check(f"{route_tag}:{limiter.resolve_client_key(request, caller_id=aid)}")
            if perm not in perms:
                raise HTTPException(status_code=403, detail=f"Forbidden: identity '{aid}' lacks '{perm}' permission.")
            return aid

        return _dep

    async def _read_bounded(upload: UploadFile) -> bytes:
        data = await upload.read(MAX_UPLOAD_BYTES + 1)
        if len(data) > MAX_UPLOAD_BYTES:
            raise HTTPException(status_code=413, detail=f"Audio upload exceeds {MAX_UPLOAD_BYTES} bytes limit.")
        return data

    # Minimal unauthenticated health probe (no speaker IDs or internal state)
    install_observability(app, [Depends(require_permission("metrics", "metrics"))])

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "service": "voicesentinel", "version": "5.10.0"}

    @app.post("/api/enroll")
    async def api_enroll(
        speaker_id: str = Form(...),
        role: SpeakerRole = Form(SpeakerRole.GUEST),
        allow_role_change: bool = Form(False),
        file: UploadFile = File(...),
        admin_id: str = Depends(require_permission("enroll", "enroll")),
        x_admin_token: str | None = Header(default=None),
        x_service_token: str | None = Header(default=None),
    ) -> dict[str, object]:
        if allow_role_change:
            _, perms = _authenticate(x_admin_token, x_service_token)
            if "role_change" not in perms:
                raise HTTPException(status_code=403, detail="Forbidden: 'role_change' permission required.")
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        try:
            prod_pipeline.registry.enroll(
                speaker_id,
                role,
                audio,
                sr,
                allow_role_change=allow_role_change,
                changed_by=admin_id,
                authorized_by=admin_id if allow_role_change else None,
                reason="api_enroll",
            )
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            prod_pipeline.audit.append(
                session_id="admin-enroll",
                event_type="enroll_rejected",
                payload={"admin_id": admin_id, "speaker_id": speaker_id, "requested_role": role.value, "reason": str(exc)},
            )
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        prod_pipeline.audit.append(
            session_id="admin-enroll",
            event_type="speaker_enrolled",
            payload={"admin_id": admin_id, "speaker_id": speaker_id, "role": role.value, "allow_role_change": allow_role_change},
        )
        return {"status": "enrolled", "speaker_id": speaker_id, "role": role.value, "admin_id": admin_id}

    @app.post("/api/analyze")
    async def api_analyze(
        file: UploadFile = File(...),
        source_channel: SourceChannel = Form(SourceChannel.UPLOADED_MEDIA),
        tool_name: str = Form("transfer_money"),
        arguments_json: str = Form("{}"),
        caller_id: str = Depends(require_permission("analyze", "analyze")),
    ) -> dict[str, object]:
        """Authenticated production audio analysis with channel attestation & ToolRegistry sensitivity."""
        # Fail closed: without an attestation map an API client can only submit uploaded media; a caller
        # must never be able to relabel an upload as a trusted live channel (e.g. DIRECT_MIC).
        allowed_channels = (
            channel_attestation_map.get(caller_id, set())
            if channel_attestation_map is not None
            else {SourceChannel.UPLOADED_MEDIA}
        )
        if source_channel not in allowed_channels:
            raise HTTPException(
                status_code=403,
                detail=f"CHANNEL_NOT_ATTESTED: caller '{caller_id}' cannot assert channel '{source_channel.value}'.",
            )
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        try:
            args = json.loads(arguments_json) if arguments_json.strip() else {}
        except json.JSONDecodeError as exc:
            raise HTTPException(status_code=400, detail="Invalid arguments_json") from exc
        if not isinstance(args, dict):
            raise HTTPException(status_code=400, detail="arguments_json must decode to a JSON object")
        _, trusted_sens, _ = prod_pipeline.guard.tool_registry.resolve(tool_name)
        report = prod_pipeline.analyze_session(
            audio=audio,
            sr=sr,
            source_channel=source_channel,
            proposed_tools=[ToolCallRequest(tool_name=tool_name, arguments=args, sensitivity=trusted_sens)],
            override_turns=None,
        )
        return report.model_dump(mode="json")

    @app.post("/api/vishing/challenge")
    def api_vishing_challenge(
        req: VishingChallengeReq,
        _caller_id: str = Depends(require_permission("vishing", "vishing_issue")),
    ) -> dict[str, object]:
        ch = vishing_guard.issue_challenge(session_id=req.session_id, twist_mode=req.twist_mode)
        return vishing_guard.to_public(ch).model_dump(mode="json")

    @app.post("/api/vishing/playback-complete")
    def api_vishing_playback_complete(
        req: PlaybackCompleteReq,
        caller_id: str = Depends(require_permission("telephony_media", "vishing_playback")),
    ) -> dict[str, object]:
        """VS-33: Telephony-gateway attested prompt playback completion bound to media_stream_id."""
        try:
            ts = vishing_guard.mark_playback_complete(
                req.challenge_id, media_stream_id=req.media_stream_id, attested_by=caller_id
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "challenge_id": req.challenge_id,
            "media_stream_id": req.media_stream_id,
            "attested_by": caller_id,
            "playback_completed_at": ts,
        }

    @app.post("/api/vishing/response-onset")
    def api_vishing_response_onset(
        req: ResponseOnsetReq,
        caller_id: str = Depends(require_permission("telephony_media", "vishing_onset")),
    ) -> dict[str, object]:
        """VS-32: Trusted media-ingestion speech onset marker bound to media_stream_id."""
        try:
            ts = vishing_guard.record_response_start(
                req.challenge_id, media_stream_id=req.media_stream_id, attested_by=caller_id
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "challenge_id": req.challenge_id,
            "media_stream_id": req.media_stream_id,
            "attested_by": caller_id,
            "response_started_at": ts,
        }

    @app.post("/api/vishing/verify")
    async def api_vishing_verify(
        challenge_id: str = Form(...),
        file: UploadFile = File(...),
        _caller_id: str = Depends(require_permission("vishing", "vishing_verify")),
    ) -> dict[str, object]:
        ch = vishing_guard.get_challenge(challenge_id)
        if ch is None:
            raise HTTPException(status_code=404, detail="Unknown challenge_id")
        raw = await _read_bounded(file)
        audio, sr = load_audio(raw, target_sr=16000)
        segs = prod_pipeline.asr.transcribe(audio, sr, language="en")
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
        admin_id: str = Depends(require_permission("revoke_token", "revoke_token")),
    ) -> dict[str, object]:
        existed = prod_pipeline.guard.revoke_token(req.token_id, req.reason)
        prod_pipeline.audit.append(
            session_id="admin-revoke",
            event_type="token_revoked",
            payload={"admin_id": admin_id, "token_id": req.token_id, "reason": req.reason},
        )
        return {"token_id": req.token_id, "revoked": True, "previously_issued": existed}

    @app.get("/api/memory")
    def api_memory(_admin_id: str = Depends(require_permission("read_memory", "read_memory"))) -> dict[str, object]:
        return {
            "trusted": [m.model_dump(mode="json") for m in prod_pipeline.memory_guard.retrieve_trusted_memory()],
            "quarantined": [m.model_dump(mode="json") for m in prod_pipeline.memory_guard.inspect_quarantine()],
        }

    @app.get("/api/audit")
    def api_audit(
        limit: int = 50,
        _admin_id: str = Depends(require_permission("read_audit", "read_audit")),
    ) -> list[dict[str, object]]:
        safe_limit = max(1, min(limit, 500))
        return [e.model_dump(mode="json") for e in prod_pipeline.audit.list_entries(limit=safe_limit)]

    @app.get("/api/audit/verify")
    def api_audit_verify(
        _admin_id: str = Depends(require_permission("verify_audit", "verify_audit")),
    ) -> dict[str, object]:
        ok, errs = prod_pipeline.audit.verify_chain()
        return {"verified": ok, "errors": errs, "total_entries": prod_pipeline.audit.count_entries()}

    ws_tickets: dict[str, tuple[str, set[str], float]] = {}
    ws_ticket_lock = threading.Lock()

    @app.post("/api/ws-ticket")
    def ws_ticket(caller_id: str = Depends(require_permission("ws_monitor", "ws_ticket"))) -> dict[str, object]:
        """Single-use 30 s ticket so browsers never put a long-lived token in a WebSocket URL."""
        ticket = secrets.token_urlsafe(32)
        now = time.time()
        with ws_ticket_lock:
            for t in [t for t, (_, _, exp) in ws_tickets.items() if exp < now]:
                ws_tickets.pop(t, None)
            ws_tickets[ticket] = (caller_id, set(identities[caller_id][1]), now + 30.0)
        return {"ticket": ticket, "expires_in_s": 30}

    @app.websocket("/ws/monitor")
    async def ws_monitor(websocket: WebSocket) -> None:
        if allowed_origins is not None:
            origin = websocket.headers.get("origin")
            if origin and origin not in allowed_origins:
                await websocket.close(code=1008)
                return
        token = websocket.headers.get("x-admin-token") or websocket.headers.get("x-service-token")
        ticket = websocket.query_params.get("ticket")
        try:
            if token:
                _aid, perms = _authenticate(token, None)
            elif ticket:
                with ws_ticket_lock:
                    entry = ws_tickets.pop(ticket, None)  # single use
                if entry is None or entry[2] < time.time():
                    raise HTTPException(status_code=401, detail="Invalid or expired WebSocket ticket.")
                _aid, perms = entry[0], entry[1]
            else:
                raise HTTPException(status_code=401, detail="WebSocket auth requires a header token or ?ticket=.")
            if "ws_monitor" not in perms:
                await websocket.close(code=1008)
                return
        except HTTPException:
            await websocket.close(code=1008)
            return
        await websocket.accept()
        try:
            while True:
                msg = await websocket.receive_json()
                action = msg.get("action")
                if action == "health":
                    await websocket.send_json({"status": "ok", "audit_entries": prod_pipeline.audit.count_entries()})
                else:
                    await websocket.send_json({"error": "Supported production WS actions: ['health']"})
        except WebSocketDisconnect:
            return

    app.state.pipeline = prod_pipeline
    app.state.vishing_guard = vishing_guard
    return app


def create_sim_app() -> FastAPI:
    """Isolated Simulation & Benchmark FastAPI App with separate ephemeral keys & synthetic pipeline."""
    sim_fastapi = FastAPI(title="VoiceSentinel Simulation Sandbox API", version="5.10.0")
    _register_exception_handlers(sim_fastapi)

    sim_pipeline, scenarios = build_default_pipeline_and_scenarios()
    # Force an isolated simulation-only token secret separate from any production secret
    sim_pipeline.guard._token_secret = secrets.token_hex(32).encode("utf-8")
    scenario_map = {s.name: s for s in scenarios}
    sim_vishing = VishingChallengeGuard(hmac_secret=secrets.token_hex(32))

    @sim_fastapi.get("/", response_class=HTMLResponse)
    def dashboard() -> str:
        return WEB_INDEX.read_text(encoding="utf-8")

    @sim_fastapi.get("/health")
    def sim_health() -> dict[str, str]:
        return {"status": "ok", "service": "voicesentinel-sim", "version": "5.10.0"}

    @sim_fastapi.get("/api/scenarios")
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

    @sim_fastapi.post("/api/sim/run-scenario/{name}")
    def sim_run_scenario(name: str) -> dict[str, object]:
        sc = scenario_map.get(name)
        if sc is None:
            raise HTTPException(status_code=404, detail=f"Unknown scenario: {name}")
        report = sim_pipeline.analyze_session(
            audio=sc.audio,
            sr=16000,
            source_channel=sc.source_channel,
            proposed_tools=sc.proposed_tools,
            session_id=f"sim-{sc.name}",
            override_turns=sc.turns,
        )
        return report.model_dump(mode="json")

    @sim_fastapi.post("/api/sim/benchmark")
    def sim_benchmark() -> dict[str, object]:
        return run_benchmark()

    @sim_fastapi.post("/api/sim/evaluate-tool")
    def sim_evaluate_tool(body: EvalToolBody) -> dict[str, object]:
        f0 = 124.0 if body.speaker_role == SpeakerRole.OWNER else (194.0 if body.speaker_role == SpeakerRole.COLLEAGUE else 156.0)
        formants = (
            (485, 1330, 2410)
            if body.speaker_role == SpeakerRole.OWNER
            else ((645, 1840, 2840) if body.speaker_role == SpeakerRole.COLLEAGUE else (570, 1620, 2680))
        )
        audio = synthesize_formant_voice(
            2.2, f0_hz=f0, formants_hz=formants, whisper=body.whisper_delivery, seed=42
        )
        if body.simulate_replay_attack:
            audio = simulate_replay(audio, sr=16000, room_rt60=0.52, seed=77)
        report = sim_pipeline.analyze_session(
            audio=audio,
            sr=16000,
            source_channel=body.source_channel,
            proposed_tools=[
                ToolCallRequest(tool_name=body.tool_name, arguments=body.arguments, sensitivity=body.sensitivity)
            ],
            override_turns=[(0.0, 2.2, body.transcript)],
        )
        return report.model_dump(mode="json")

    @sim_fastapi.post("/api/sim/vishing/challenge")
    def sim_vishing_challenge(req: VishingChallengeReq) -> dict[str, object]:
        ch = sim_vishing.issue_challenge(session_id=req.session_id, twist_mode=req.twist_mode)
        return ch.model_dump(mode="json")

    @sim_fastapi.post("/api/sim/vishing/verify")
    def sim_vishing_verify(req: SimVishingVerifyReq) -> dict[str, object]:
        audio = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), seed=55)
        if req.simulate_ai_replay:
            audio = simulate_replay(audio, sr=16000, room_rt60=0.52, seed=88)
        res = sim_vishing.verify_response(
            challenge=req.challenge,
            spoken_transcript=req.spoken_transcript,
            audio=audio,
            sr=16000,
            response_latency_ms=req.response_latency_ms,
        )
        return res.model_dump(mode="json")

    @sim_fastapi.get("/api/audit/verify")
    def sim_audit_verify() -> dict[str, object]:
        ok, errs = sim_pipeline.audit.verify_chain()
        return {"verified": ok, "errors": errs, "total_entries": sim_pipeline.audit.count_entries()}

    return sim_fastapi


app = create_app()
sim_app = create_sim_app()
