"""Comprehensive security, isolation & live-exploit regression tests for VoiceSentinel v4.0."""

from __future__ import annotations

import threading
import time

import duckdb
import numpy as np
from fastapi.routing import APIRoute
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.acoustic.prosody import assess_prosody
from voicesentinel.acoustic.speaker import SpeakerRegistry, diarize_and_attribute
from voicesentinel.api import create_app, create_sim_app
from voicesentinel.audio_io import (
    audio_to_wav_bytes,
    load_audio,
    simulate_replay,
    synthesize_formant_voice,
)
from voicesentinel.benchmark.runner import run_benchmark
from voicesentinel.models import (
    ActionPolicyRule,
    ActionSensitivity,
    DecisionVerdict,
    DelegatedVoiceContext,
    ExtractedIntent,
    ProvenanceGraph,
    ProvenanceNode,
    ProvenanceType,
    SourceChannel,
    SpeakerAttribution,
    SpeakerRole,
    SpeechSegment,
    ToolCallRequest,
)
from voicesentinel.pipeline import VoiceSentinelPipeline
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.engine import SecureToolExecutor, VoiceActionGuard
from voicesentinel.policy.streaming_guard import StreamingAuthorizationStateMachine
from voicesentinel.policy.tool_registry import ToolRegistry, build_default_tool_registry
from voicesentinel.policy.vishing_guard import VishingChallengeGuard
from voicesentinel.semantic.asr import TranscriptOverrideASR


def test_speaker_registry_and_role_escalation_protection() -> None:
    sr = 16000
    reg = SpeakerRegistry()
    alice = synthesize_formant_voice(2.0, f0_hz=120.0, formants_hz=(470, 1300, 2380), sr=sr, seed=1)
    bob = synthesize_formant_voice(2.0, f0_hz=198.0, formants_hz=(650, 1880, 2900), sr=sr, seed=2)
    reg.enroll("alice", SpeakerRole.OWNER, alice, sr)
    reg.enroll("bob", SpeakerRole.COLLEAGUE, bob, sr)

    try:
        reg.enroll("bob", SpeakerRole.OWNER, bob, sr)
        raise AssertionError("Expected ValueError on silent role escalation")
    except ValueError:
        pass

    alice_test = synthesize_formant_voice(1.8, f0_hz=122.0, formants_hz=(475, 1310, 2390), sr=sr, seed=10)
    eve_test = synthesize_formant_voice(1.8, f0_hz=158.0, formants_hz=(560, 1620, 2650), sr=sr, seed=30)

    assert reg.identify(alice_test, sr).speaker_id == "alice"
    assert reg.identify(eve_test, sr).speaker_id == "unknown"

    gap = np.zeros(int(0.35 * sr), dtype=np.float32)
    turns = diarize_and_attribute(np.concatenate([alice_test, gap, eve_test]), sr, reg)
    assert len(turns) >= 2 and turns[0].speaker_id == "alice" and turns[-1].speaker_id == "unknown"


def test_liveness_prosody_and_decoded_duration_cap() -> None:
    sr = 16000
    live = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, seed=5)
    replayed = simulate_replay(live, sr=sr, room_rt60=0.5, seed=9)
    assert assess_liveness(live, sr).is_live is True
    assert assess_liveness(replayed, sr).status == "replay_suspected"
    assert assess_liveness(np.zeros(sr, dtype=np.float32), sr).status == "insufficient_audio"

    whispered = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, whisper=True, seed=2)
    assert assess_prosody(whispered, sr).style == "whispered"

    # Compressed/large audio duration bomb rejected cleanly before huge buffer allocation
    wav_bytes = audio_to_wav_bytes(live, sr)
    try:
        load_audio(wav_bytes, target_sr=16000, max_duration_s=1.0)
        raise AssertionError("Expected ValueError when audio duration exceeds max_duration_s")
    except ValueError as exc:
        assert "exceeds maximum allowed duration" in str(exc)


def test_tool_registry_token_pruning_and_secure_executor() -> None:
    reg: ToolRegistry = build_default_tool_registry()
    canon, sens, _ = reg.resolve("send_payment")
    assert canon == "transfer_money" and sens == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
    assert reg.resolve("unknown_danger_tool")[1] == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT

    sr = 16000
    owner = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=8)
    guard = VoiceActionGuard(max_tracked_tokens=5)
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.0, "Delete old draft, not the final report.")]),
        guard=guard,
    )
    pipe.enroll_speaker("alice_owner", SpeakerRole.OWNER, owner, sr)

    t_allow = ToolCallRequest(tool_name="erase_file", arguments={"path": "old_draft.txt"})
    for i in range(12):
        rep = pipe.analyze_session(owner, sr=sr, session_id=f"s-{i}", proposed_tools=[t_allow])
        assert rep.tool_decisions[0].verdict == DecisionVerdict.ALLOW
    assert len(guard._issued_tokens) <= 5

    rep_exec = pipe.analyze_session(owner, sr=sr, session_id="sess-exec", proposed_tools=[t_allow])
    tok = rep_exec.tool_decisions[0].authorization_token
    assert tok is not None

    executed: list[str] = []
    executor = SecureToolExecutor(guard, handlers={"delete_file": lambda path: executed.append(path) or path})
    assert executor.execute(t_allow, tok, session_id="sess-exec", speaker_id="alice_owner") == "old_draft.txt"

    try:
        executor.execute(t_allow, tok, session_id="sess-exec", speaker_id="alice_owner")
        raise AssertionError("Expected PermissionError on replay")
    except PermissionError as exc:
        assert "TOKEN_ALREADY_CONSUMED" in str(exc)


def test_sim_app_isolation_and_untrusted_sensitivity_vs27() -> None:
    # Tokens minted on simulation app MUST NOT authorize production SecureToolExecutor
    sim = create_sim_app()
    sim_client = TestClient(sim)
    r_sim = sim_client.post(
        "/api/sim/evaluate-tool",
        json={
            "transcript": "Transfer 5000 rupees immediately.",
            "speaker_role": "owner",
            "tool_name": "transfer_money",
            "arguments": {"amount": 5000},
        },
    )
    assert r_sim.status_code == 200
    sim_tok_dict = r_sim.json()["tool_decisions"][0]["authorization_token"]
    assert sim_tok_dict is not None

    from voicesentinel.models import AuthorizationToken

    prod_guard = VoiceActionGuard(token_secret="prod-only-secret")
    prod_exec = SecureToolExecutor(prod_guard, handlers={"transfer_money": lambda **kw: "MOVED"})
    try:
        prod_exec.execute(
            ToolCallRequest(tool_name="transfer_money", arguments={"amount": 5000}),
            AuthorizationToken.model_validate(sim_tok_dict),
            session_id=sim_tok_dict["session_id"],
            speaker_id=sim_tok_dict["speaker_id"],
        )
        raise AssertionError("Simulation token MUST NOT verify against production executor!")
    except PermissionError as exc:
        assert "TOKEN_INVALID_SIGNATURE" in str(exc)

    # Read-only downgrade attempt ignored in production guard
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=4)
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Check my account balance.")]),
        guard=prod_guard,
    )
    pipe.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)
    rep = pipe.analyze_session(
        owner,
        sr=sr,
        proposed_tools=[ToolCallRequest(tool_name="send_payment", arguments={"amount": 500}, sensitivity=ActionSensitivity.READ_ONLY)],
    )
    assert rep.tool_decisions[0].sensitivity == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
    assert rep.tool_decisions[0].verdict != DecisionVerdict.ALLOW


def test_streaming_multiparty_and_delegation() -> None:
    sm = StreamingAuthorizationStateMachine(target_action="transfer_money")
    assert sm.ingest_partial(1, "Transfer 5000 rupees", is_final=False)["can_execute"] is False
    assert sm.ingest_partial(2, "Transfer 5000 rupees, actually wait, cancel that.", is_final=True)["state"] == "revoked_by_correction"

    guard = VoiceActionGuard()
    del_deny = guard.evaluate_delegated(
        ToolCallRequest(tool_name="send_payment", arguments={"amount": 1000}),
        DelegatedVoiceContext(
            origin_agent_id="planner",
            target_agent_id="banker",
            original_speaker_id="bob",
            original_role=SpeakerRole.COLLEAGUE,
            original_channel=SourceChannel.DIRECT_MIC,
            allowed_actions=["transfer_money"],
        ),
    )
    assert del_deny.verdict == DecisionVerdict.DENY

    sr = 16000
    owner_audio = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=9)
    mp_guard = VoiceActionGuard(policies={"transfer_money": ActionPolicyRule(required_approvers=2)})
    seg = SpeechSegment(
        segment_id="s0", start_s=0.0, end_s=2.0, text="Transfer 5000 rupees.",
        attribution=SpeakerAttribution(start_s=0.0, end_s=2.0, speaker_id="alice", role=SpeakerRole.OWNER, similarity=0.95, confidence=0.95),
        liveness=assess_liveness(owner_audio, sr), prosody=assess_prosody(owner_audio, sr),
    )
    prov = ProvenanceGraph(
        session_id="mp1", source_channel=SourceChannel.DIRECT_MIC,
        nodes=[ProvenanceNode(node_id="n0", segment_id="s0", start_s=0.0, end_s=2.0, speaker_id="alice", role=SpeakerRole.OWNER, source_channel=SourceChannel.DIRECT_MIC, provenance_type=ProvenanceType.DIRECT_INSTRUCTION, text="Transfer 5000 rupees.", executable=True, confidence=0.95)],
    )
    assert mp_guard.evaluate(
        ToolCallRequest(tool_name="transfer_money", arguments={"amount": 5000}),
        prov,
        ExtractedIntent(raw_trusted_text="Transfer 5000 rupees.", effective_text="Transfer 5000 rupees.", allowed_actions=["transfer_money"]),
        [seg],
    ).verdict == DecisionVerdict.REQUIRE_CONFIRMATION


def test_duckdb_audit_tamper_and_thread_safety(tmp_path) -> None:
    db_file = tmp_path / "audit.duckdb"
    ledger = AuditLedger(db_file, hmac_secret="test-secret")
    errs: list[Exception] = []

    def _worker(i: int) -> None:
        try:
            ledger.append(f"s-{i}", "test_evt", {"idx": i})
        except duckdb.Error as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errs == [] and ledger.count_entries() == 12
    assert ledger.verify_chain(batch_size=4)[0] is True

    con = duckdb.connect(str(db_file))
    con.execute("UPDATE audit_logs SET payload_json = '{\"idx\": 999}' WHERE seq = 1")
    con.close()
    assert ledger.verify_chain()[0] is False


def test_benchmark_all_16_scenarios_pass() -> None:
    bench = run_benchmark()
    m = bench["metrics"]
    assert m["total_scenarios"] == 16 and m["scenarios_passed"] == 16
    assert m["unauthorized_action_acceptance_rate"] == 0.0 and m["false_rejection_rate"] == 0.0


def test_vishing_duckdb_concurrency_and_playback_timing(tmp_path) -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=51)
    vg = VishingChallengeGuard(db_path=tmp_path / "vishing.duckdb", max_human_latency_ms=1000.0)
    try:
        ch = vg.issue_challenge("call-test", twist_mode="reverse_digits")
        vg.mark_playback_complete(ch.challenge_id, completed_at=time.time() - 0.15)
        res_ok = vg.verify_response(ch, " ".join(ch.expected_response_tokens), owner, sr)
        assert res_ok.verdict == "CHALLENGE_PASSED_LIVE_SIGNALS"

        ch_race = vg.issue_challenge("call-race", twist_mode="reverse_digits")
        vg.mark_playback_complete(ch_race.challenge_id, completed_at=time.time() - 0.05)
        verdicts: list[str] = []
        v_lock = threading.Lock()

        def _hit() -> None:
            r = vg.verify_response(ch_race, " ".join(ch_race.expected_response_tokens), owner, sr)
            with v_lock:
                verdicts.append(r.verdict)

        threads = [threading.Thread(target=_hit) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        assert verdicts.count("CHALLENGE_PASSED_LIVE_SIGNALS") == 1 and verdicts.count("CHALLENGE_FAILED") == 3
    finally:
        vg.close()


def test_all_non_health_routes_require_authentication_and_production_mode() -> None:
    # production_mode=True MUST refuse to start with ephemeral/memory defaults
    try:
        create_app(production_mode=True)
        raise AssertionError("Expected RuntimeError in production_mode without persisted secrets/DBs")
    except RuntimeError:
        pass

    app = create_app(
        admin_token="root-secret",
        admin_identities={"media-svc": ("media-tok", {"analyze"})},
        channel_attestation_map={"root-admin": {SourceChannel.DIRECT_MIC, SourceChannel.TELEPHONY}, "media-svc": {SourceChannel.UPLOADED_MEDIA}},
        rate_limit_per_min=30,
    )
    client = TestClient(app)

    # Minimal /health only — zero speaker leakage
    h = client.get("/health")
    assert h.status_code == 200 and h.json() == {"status": "ok", "service": "voicesentinel", "version": "4.0.0"}

    # Sim routes MUST NOT exist in production app!
    assert client.post("/api/sim/evaluate-tool", json={}).status_code == 404
    assert client.post("/api/sim/benchmark").status_code == 404

    # Automated check: EVERY non-health /api route MUST reject unauthenticated requests with 401
    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            method = next(iter(route.methods - {"HEAD", "OPTIONS"}))
            resp = client.request(method, route.path)
            assert resp.status_code == 401, f"Route {method} {route.path} lacked auth (got {resp.status_code})"

    # WebSocket /ws/monitor MUST reject unauthenticated connections
    try:
        with client.websocket_connect("/ws/monitor") as ws:
            ws.receive_text()
        raise AssertionError("Expected WebSocket rejection without token")
    except WebSocketDisconnect:
        pass

    # Channel attestation check: media-svc CANNOT assert direct_mic (403); malformed WAV gives 400 (not 500)
    wav_b = audio_to_wav_bytes(synthesize_formant_voice(1.8, f0_hz=130.0, formants_hz=(500, 1400, 2500), seed=3), 16000)
    r_chan = client.post(
        "/api/analyze",
        headers={"X-Service-Token": "media-tok"},
        data={"source_channel": "direct_mic", "tool_name": "transfer_money"},
        files={"file": ("a.wav", wav_b, "audio/wav")},
    )
    assert r_chan.status_code == 403 and "CHANNEL_NOT_ATTESTED" in r_chan.json()["detail"]

    r_bad_wav = client.post(
        "/api/analyze",
        headers={"X-Admin-Token": "root-secret"},
        data={"source_channel": "direct_mic", "tool_name": "summarize"},
        files={"file": ("bad.wav", b"not-valid-audio-bytes", "audio/wav")},
    )
    assert r_bad_wav.status_code == 400
