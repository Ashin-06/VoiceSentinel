"""Comprehensive security, durable token lifecycle & schema validation tests for VoiceSentinel v5.0."""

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
    AuthorizationToken,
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
from voicesentinel.policy.session_trust import VoiceSessionTrustTracker
from voicesentinel.policy.streaming_guard import StreamingAuthorizationStateMachine
from voicesentinel.policy.tool_registry import (
    RegisteredToolSpec,
    ToolRegistry,
    build_default_tool_registry,
)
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
    assert assess_liveness(live, sr).is_live is True
    assert assess_liveness(simulate_replay(live, sr=sr, room_rt60=0.5, seed=9), sr).status == "replay_suspected"
    assert assess_liveness(np.zeros(sr, dtype=np.float32), sr).status == "insufficient_audio"
    whispered = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, whisper=True, seed=2)
    assert assess_prosody(whispered, sr).style == "whispered"

    try:
        load_audio(audio_to_wav_bytes(live, sr), target_sr=16000, max_duration_s=1.0)
        raise AssertionError("Expected ValueError on >max_duration_s")
    except ValueError:
        pass


def test_durable_token_lifecycle_across_workers_vs31(tmp_path) -> None:
    """VS-31: Two separate VoiceActionGuard workers sharing one DuckDB token store enforce one-time & revocation."""
    token_db = tmp_path / "tokens.duckdb"
    secret = "cluster-shared-token-secret"
    worker1 = VoiceActionGuard(token_secret=secret, token_db_path=token_db, max_tracked_tokens=8)
    worker2 = VoiceActionGuard(token_secret=secret, token_db_path=token_db, max_tracked_tokens=8)
    try:
        sr = 16000
        owner = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=8)
        pipe1 = VoiceSentinelPipeline(
            asr=TranscriptOverrideASR([(0.0, 2.0, "Delete old draft, not the final report.")]),
            guard=worker1,
        )
        pipe1.enroll_speaker("alice_owner", SpeakerRole.OWNER, owner, sr)
        t_del = ToolCallRequest(tool_name="erase_file", arguments={"path": "old_draft.txt"})

        rep = pipe1.analyze_session(owner, sr=sr, session_id="sess-cluster", proposed_tools=[t_del])
        dec = rep.tool_decisions[0]
        assert dec.verdict == DecisionVerdict.ALLOW and dec.authorization_token is not None
        # Priority #1: Human-readable transaction confirmation bound to exact arguments hash
        assert dec.confirmation_summary is not None
        assert dec.confirmation_summary.arguments_hash == dec.authorization_token.arguments_hash
        assert "old_draft.txt" in dec.confirmation_summary.human_summary

        # Execute on Worker 2 -> succeeds ONCE; replay on Worker 1 MUST fail (persistent across workers)!
        exec2 = SecureToolExecutor(worker2, handlers={"delete_file": lambda path: f"deleted:{path}"})
        exec1 = SecureToolExecutor(worker1, handlers={"delete_file": lambda path: f"deleted:{path}"})
        assert exec2.execute(t_del, dec.authorization_token, session_id="sess-cluster", speaker_id="alice_owner") == "deleted:old_draft.txt"
        try:
            exec1.execute(t_del, dec.authorization_token, session_id="sess-cluster", speaker_id="alice_owner")
            raise AssertionError("Expected cross-worker token replay rejection!")
        except PermissionError as exc:
            assert "TOKEN_ALREADY_CONSUMED" in str(exc)

        # Revoke on Worker 1 -> execution on Worker 2 MUST fail!
        rep2 = pipe1.analyze_session(owner, sr=sr, session_id="sess-rev", proposed_tools=[t_del])
        tok2 = rep2.tool_decisions[0].authorization_token
        assert tok2 is not None
        worker1.revoke_token(tok2.token_id, "owner_cancelled")
        try:
            exec2.execute(t_del, tok2, session_id="sess-rev", speaker_id="alice_owner")
            raise AssertionError("Expected cross-worker revocation rejection!")
        except PermissionError as exc:
            assert "TOKEN_REVOKED" in str(exc)
    finally:
        worker1.token_store.close()
        worker2.token_store.close()


def test_tool_registry_duplicate_rejection_and_argument_schemas_vs34() -> None:
    reg: ToolRegistry = build_default_tool_registry()
    # VS-34: Duplicate canonical or alias MUST raise ValueError instead of overwriting
    try:
        reg.register(RegisteredToolSpec(canonical_name="evil_tool", sensitivity=ActionSensitivity.READ_ONLY, aliases=["send_payment"]))
        raise AssertionError("Expected ValueError on duplicate alias 'send_payment'")
    except ValueError:
        pass

    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=4)
    guard = VoiceActionGuard()
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Delete old draft and transfer money.")]),
        guard=guard,
    )
    pipe.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)

    rep = pipe.analyze_session(
        owner,
        sr=sr,
        proposed_tools=[
            ToolCallRequest(tool_name="delete_file", arguments={"path": "../../etc/passwd"}),
            ToolCallRequest(tool_name="transfer_money", arguments={"amount": -500, "currency": "BTC"}),
        ],
    )
    assert rep.tool_decisions[0].verdict == DecisionVerdict.DENY and "INVALID_TOOL_ARGUMENTS" in rep.tool_decisions[0].violated_rules
    assert rep.tool_decisions[1].verdict == DecisionVerdict.DENY and "INVALID_TOOL_ARGUMENTS" in rep.tool_decisions[1].violated_rules


def test_session_trust_continuity_streaming_multiparty_and_sim_isolation() -> None:
    tracker = VoiceSessionTrustTracker()
    assert tracker.observe_turn("s1", "alice", SpeakerRole.OWNER, SourceChannel.DIRECT_MIC, True) == []
    alerts = tracker.observe_turn("s1", "mallory", SpeakerRole.UNKNOWN, SourceChannel.UPLOADED_MEDIA, False)
    assert "SESSION_SPEAKER_SWITCH_DETECTED" in alerts and "SESSION_CHANNEL_SWITCH_DETECTED" in alerts and "SESSION_LIVENESS_DEGRADED" in alerts

    sm = StreamingAuthorizationStateMachine(target_action="transfer_money")
    assert sm.ingest_partial(1, "Transfer 5000 rupees", is_final=False)["can_execute"] is False
    assert sm.ingest_partial(2, "Transfer 5000 rupees, actually wait, cancel that.", is_final=True)["state"] == "revoked_by_correction"

    sim = create_sim_app()
    sim_tok = TestClient(sim).post(
        "/api/sim/evaluate-tool",
        json={"transcript": "Transfer 5000 rupees.", "speaker_role": "owner", "tool_name": "transfer_money", "arguments": {"amount": 5000}},
    ).json()["tool_decisions"][0]["authorization_token"]
    prod_exec = SecureToolExecutor(VoiceActionGuard(token_secret="prod-only-secret"), handlers={"transfer_money": lambda **kw: "OK"})
    try:
        prod_exec.execute(ToolCallRequest(tool_name="transfer_money", arguments={"amount": 5000}), AuthorizationToken.model_validate(sim_tok), session_id=sim_tok["session_id"], speaker_id=sim_tok["speaker_id"])
        raise AssertionError("Sim token MUST fail production executor!")
    except PermissionError:
        pass

    # Multi-party requires 2 distinct approvers when configured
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
    assert mp_guard.evaluate(ToolCallRequest(tool_name="transfer_money", arguments={"amount": 5000}), prov, ExtractedIntent(raw_trusted_text="Transfer 5000 rupees.", effective_text="Transfer 5000 rupees.", allowed_actions=["transfer_money"]), [seg]).verdict == DecisionVerdict.REQUIRE_CONFIRMATION
    assert VoiceActionGuard().evaluate_delegated(ToolCallRequest(tool_name="send_payment", arguments={"amount": 1000}), DelegatedVoiceContext(origin_agent_id="a", target_agent_id="b", original_speaker_id="bob", original_role=SpeakerRole.COLLEAGUE, original_channel=SourceChannel.DIRECT_MIC, allowed_actions=["transfer_money"])).verdict == DecisionVerdict.DENY


def test_duckdb_audit_tamper_and_benchmark_16_pass(tmp_path) -> None:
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
    assert errs == [] and ledger.count_entries() == 12 and ledger.verify_chain(batch_size=4)[0] is True

    con = duckdb.connect(str(db_file))
    con.execute("UPDATE audit_logs SET payload_json = '{\"idx\": 999}' WHERE seq = 1")
    con.close()
    assert ledger.verify_chain()[0] is False

    bench = run_benchmark()
    m = bench["metrics"]
    assert m["total_scenarios"] == 16 and m["scenarios_passed"] == 16 and m["unauthorized_action_acceptance_rate"] == 0.0


def test_vishing_trusted_playback_onset_and_concurrency_vs32_vs33(tmp_path) -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=51)
    vg = VishingChallengeGuard(db_path=tmp_path / "vishing.duckdb", max_human_latency_ms=1000.0)
    try:
        ch = vg.issue_challenge("call-test", twist_mode="reverse_digits")
        t_pb = time.time() - 0.50
        vg.mark_playback_complete(ch.challenge_id, completed_at=t_pb, media_stream_id="ms-1", attested_by="tel-gw")
        # Media stream mismatch MUST fail
        try:
            vg.record_response_start(ch.challenge_id, started_at=t_pb + 0.25, media_stream_id="wrong-stream", attested_by="tel-gw")
            raise AssertionError("Expected ValueError on MEDIA_STREAM_MISMATCH")
        except ValueError:
            pass
        vg.record_response_start(ch.challenge_id, started_at=t_pb + 0.25, media_stream_id="ms-1", attested_by="tel-gw")
        res_ok = vg.verify_response(ch, " ".join(ch.expected_response_tokens), owner, sr)
        assert res_ok.verdict == "CHALLENGE_PASSED_LIVE_SIGNALS"
        assert res_ok.latency_measurement_mode == "trusted_playback_to_response_onset"
        assert res_ok.latency_advisory_only is False and 200.0 <= res_ok.response_latency_ms <= 350.0

        # Without response onset, timing stays strictly advisory (does not falsely fail upload+ASR time)
        ch_adv = vg.issue_challenge("call-adv", twist_mode="reverse_digits")
        vg.mark_playback_complete(ch_adv.challenge_id, completed_at=time.time() - 2.0, media_stream_id="ms-2")
        res_adv = vg.verify_response(ch_adv, " ".join(ch_adv.expected_response_tokens), owner, sr)
        assert res_adv.latency_measurement_mode == "uncalibrated_includes_upload_and_asr" and res_adv.latency_advisory_only is True
        assert res_adv.verdict == "CHALLENGE_PASSED_LIVE_SIGNALS"
    finally:
        vg.close()


def test_all_non_health_routes_require_auth_and_telephony_attestation() -> None:
    try:
        create_app(production_mode=True)
        raise AssertionError("Expected RuntimeError in production_mode")
    except RuntimeError:
        pass

    app = create_app(
        admin_token="root-secret",
        admin_identities={"media-svc": ("media-tok", {"analyze", "vishing"})},
        channel_attestation_map={"root-admin": {SourceChannel.DIRECT_MIC, SourceChannel.TELEPHONY}, "media-svc": {SourceChannel.UPLOADED_MEDIA}},
    )
    client = TestClient(app)
    assert client.get("/health").json() == {"status": "ok", "service": "voicesentinel", "version": "5.10.0"}

    for route in app.routes:
        if isinstance(route, APIRoute) and route.path.startswith("/api/"):
            method = next(iter(route.methods - {"HEAD", "OPTIONS"}))
            assert client.request(method, route.path).status_code == 401

    try:
        with client.websocket_connect("/ws/monitor") as ws:
            ws.receive_text()
        raise AssertionError("Expected WebSocket rejection")
    except WebSocketDisconnect:
        pass

    # VS-32/VS-33: Caller without 'telephony_media' gets 403 on playback-complete & response-onset!
    ch_pub = client.post("/api/vishing/challenge", headers={"X-Service-Token": "media-tok"}, json={"session_id": "s1"}).json()
    assert client.post("/api/vishing/playback-complete", headers={"X-Service-Token": "media-tok"}, json={"challenge_id": ch_pub["challenge_id"]}).status_code == 403
    assert client.post("/api/vishing/response-onset", headers={"X-Service-Token": "media-tok"}, json={"challenge_id": ch_pub["challenge_id"]}).status_code == 403
    assert client.post("/api/vishing/playback-complete", headers={"X-Admin-Token": "root-secret"}, json={"challenge_id": ch_pub["challenge_id"], "media_stream_id": "tel-42"}).status_code == 200
    assert client.post("/api/vishing/response-onset", headers={"X-Admin-Token": "root-secret"}, json={"challenge_id": ch_pub["challenge_id"], "media_stream_id": "tel-42"}).status_code == 200


def test_top_level_exports_and_middleware_step_up_flow(tmp_path) -> None:
    from typer.testing import CliRunner

    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice
    from voicesentinel.cli import app as cli_app

    assert voicesentinel.__version__ == "5.10.0"
    mw = voicesentinel.VoiceSentinelMiddleware()
    assert mw.is_durable is False and mw.runtime_mode == "ephemeral_dev"
    owner_audio = synthesize_formant_voice(2.0, f0_hz=118.0, formants_hz=(520, 1450, 2450), sr=16000, seed=11)
    stranger_audio = synthesize_formant_voice(2.0, f0_hz=235.0, formants_hz=(780, 2050, 3100), sr=16000, seed=44)
    mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=16000)
    mw.pipeline.enroll_speaker("stranger", voicesentinel.SpeakerRole.GUEST, stranger_audio, sr=16000)

    calls: list[dict[str, object]] = []

    @mw.protect_tool("transfer_money")
    def transfer_money(to: str, amount: float, currency: str = "INR") -> str:
        calls.append({"to": to, "amount": amount, "currency": currency})
        return f"SENT:{amount}:{currency}:{to}"

    req = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "vendor", "amount": 5000, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = mw.evaluate_and_register(
        owner_audio,
        sr=16000,
        source_channel=voicesentinel.SourceChannel.DIRECT_MIC,
        proposed_tools=[req],
        override_turns=[(0.0, 2.0, "Please hurry and transfer 5000 rupees to vendor.")],
    )
    dec = rep.tool_decisions[0]
    assert dec.verdict == voicesentinel.DecisionVerdict.REQUIRE_CONFIRMATION
    assert dec.confirmation_summary is not None
    conf_id = dec.confirmation_summary.confirmation_id
    expected_phrase = dec.confirmation_summary.approval_phrase
    assert dec.confirmation_summary.challenge_nonce and expected_phrase

    # VS-35/VS-39: Unrelated live owner speech, bare "yes", and negated phrase MUST be rejected!
    for bad_spoken in ("The weather is nice today", "yes", f"Do not confirm {expected_phrase}"):
        try:
            mw.approve_step_up(
                confirmation_id=conf_id,
                approver_speaker_id="alice",
                approver_audio=owner_audio,
                sr=16000,
                tool_call=req,
                session_id=rep.session_id,
                transcriber=lambda _a, _sr, txt=bad_spoken: txt,
            )
            raise AssertionError(f"Invalid approval transcript '{bad_spoken}' must be rejected")
        except PermissionError:
            pass

    # Non-owner cannot approve step-up confirmation even with valid phrase
    try:
        mw.approve_step_up(
            confirmation_id=conf_id,
            approver_speaker_id="alice",
            approver_audio=stranger_audio,
            sr=16000,
            tool_call=req,
            session_id=rep.session_id,
            transcriber=lambda _a, _sr: expected_phrase,
        )
        raise AssertionError("Non-owner audio must not approve confirmation")
    except PermissionError:
        pass

    # TOCTOU tampered arguments must be rejected by arguments_hash check
    tampered_req = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "attacker", "amount": 5000, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    try:
        mw.approve_step_up(
            confirmation_id=conf_id,
            approver_speaker_id="alice",
            approver_audio=owner_audio,
            sr=16000,
            tool_call=tampered_req,
            session_id=rep.session_id,
            transcriber=lambda _a, _sr: expected_phrase,
        )
        raise AssertionError("Tampered arguments must fail arguments_hash check")
    except PermissionError:
        pass

    # Valid live owner spoken transaction approval mints single-use token & transitions state -> EXECUTED
    tok = mw.approve_step_up(
        confirmation_id=conf_id,
        approver_speaker_id="alice",
        approver_audio=owner_audio,
        sr=16000,
        tool_call=req,
        session_id=rep.session_id,
        transcriber=lambda _a, _sr: expected_phrase,
    )
    assert mw.step_up.get_pending(conf_id)["state"] == "TOKEN_ISSUED"
    out = mw.execute_openai_tool_call(
        {"function": {"name": "transfer_money", "arguments": '{"to": "vendor", "amount": 5000, "currency": "INR"}'}},
        token=tok,
        session_id=rep.session_id,
        speaker_id="alice",
    )
    assert out == "SENT:5000:INR:vendor" and len(calls) == 1
    assert mw.step_up.get_pending(conf_id)["state"] == "EXECUTED"

    try:
        transfer_money(req.arguments, token=tok, session_id=rep.session_id, speaker_id="alice")
        raise AssertionError("Replay of consumed step-up token must fail")
    except PermissionError:
        pass

    # CLI verify-audit using count_entries() & middleware-demo
    db_file = tmp_path / "audit.duckdb"
    ledger = voicesentinel.AuditLedger(db_file, hmac_secret="cli-test-secret")
    ledger.append("s-cli", "test", {"ok": True})
    runner = CliRunner()
    res_audit = runner.invoke(
        cli_app, ["verify-audit", "--db-path", str(db_file), "--hmac-secret", "cli-test-secret"]
    )
    assert res_audit.exit_code == 0 and "1 entries" in res_audit.output
    res_mw = runner.invoke(cli_app, ["middleware-demo"])
    assert res_mw.exit_code == 0 and "First execution succeeded" in res_mw.output


def test_v52_durable_stepup_fail_closed_tokens_and_prod_config_vs35_to_vs39(tmp_path) -> None:
    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice

    # VS-38: production_mode=True rejects ephemeral/:memory: setup; for_production succeeds durably
    try:
        voicesentinel.VoiceSentinelMiddleware(production_mode=True)
        raise AssertionError("Expected RuntimeError for ephemeral middleware in production_mode=True")
    except RuntimeError:
        pass

    prod_mw = voicesentinel.VoiceSentinelMiddleware.for_production(
        tmp_path / "prod_db",
        token_secret="prod-token-secret",
        audit_secret="prod-audit-secret",
    )
    assert prod_mw.is_durable is True and prod_mw.runtime_mode == "durable_production"

    # VS-37: Unknown/unrecorded tokens FAIL CLOSED; flooding max_tracked NEVER prunes unexpired tokens
    store = prod_mw.pipeline.guard.token_store
    ok_unknown, reason_unknown = store.atomic_check_and_consume("atk-forged-never-issued")
    assert ok_unknown is False and reason_unknown == "TOKEN_UNKNOWN_OR_UNRECORDED"

    req = voicesentinel.ToolCallRequest(tool_name="delete_file", arguments={"path": "notes.txt"})
    first_tok = prod_mw.pipeline.guard._issue_token("s1", "alice", "delete_file", req, ttl_s=120.0)
    prod_mw.pipeline.guard.max_tracked_tokens = 2
    for i in range(5):
        prod_mw.pipeline.guard._issue_token(f"s-flood-{i}", "alice", "delete_file", req, ttl_s=120.0)
    # Revoke or consume first_tok — must still be tracked and NEVER evicted before expiry!
    assert store.revoke(first_tok.token_id, reason="kept_until_expiry") is True
    ok_rev, rsn_rev = store.atomic_check_and_consume(first_tok.token_id)
    assert ok_rev is False and "TOKEN_REVOKED" in rsn_rev

    # VS-36 + OOB receipt: StepUpConfirmationFlow survives across separate DuckDB workers
    prod_mw.pipeline.guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=True
    )
    owner_audio = synthesize_formant_voice(2.0, f0_hz=120.0, formants_hz=(480, 1320, 2400), sr=16000, seed=7)
    prod_mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=16000)
    xfer = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "vendor", "amount": 2500, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = prod_mw.evaluate_and_register(
        owner_audio,
        sr=16000,
        session_id="sess-durable",
        proposed_tools=[xfer],
        override_turns=[(0.0, 2.0, "Transfer 2500 rupees to vendor.")],
    )
    assert rep.tool_decisions[0].verdict == voicesentinel.DecisionVerdict.REQUIRE_CONFIRMATION
    conf = rep.tool_decisions[0].confirmation_summary
    assert conf is not None

    # Second worker opens same DuckDB file & approves via cryptographic out_of_band_receipt
    worker2_store = voicesentinel.TokenLifecycleStore(tmp_path / "prod_db" / "tokens_confirmations.duckdb")
    worker2_guard = voicesentinel.VoiceActionGuard(token_secret="prod-token-secret", token_store=worker2_store)
    worker2_flow = voicesentinel.StepUpConfirmationFlow(store=worker2_store)
    receipt = voicesentinel.issue_oob_receipt(
        conf, session_id="sess-durable", speaker_id="alice", oob_secret="oob-2fa-secret"
    )
    tok = worker2_flow.approve_confirmation(
        confirmation_id=conf.confirmation_id,
        approver_speaker_id="alice",
        approver_audio=owner_audio,
        sr=16000,
        tool_call=xfer,
        session_id="sess-durable",
        speaker_registry=prod_mw.pipeline.registry,
        action_guard=worker2_guard,
        out_of_band_receipt=receipt,
        out_of_band_secret="oob-2fa-secret",
    )
    assert tok.token_id.startswith("atk-")
    assert prod_mw.step_up.get_pending(conf.confirmation_id)["state"] == "TOKEN_ISSUED"


def test_v53_encrypted_speaker_registry_multilingual_semantic_and_envelopes_vs40_to_vs43(tmp_path) -> None:
    import duckdb

    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice

    sr = 16000
    owner_audio = synthesize_formant_voice(2.0, f0_hz=122.0, formants_hz=(490, 1340, 2420), sr=sr, seed=13)
    bio_key = "vs40-aes256-gcm-secret-key"

    # VS-40: Encrypted DuckDB speaker persistence, template versioning, deletion & production key check
    reg_path = tmp_path / "speakers.duckdb"
    reg1 = voicesentinel.SpeakerRegistry(db_path=reg_path, biometric_key=bio_key)
    assert reg1.is_durable is True
    ver = reg1.enroll("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=sr)
    assert ver == 1

    # Raw DuckDB row must store AES-256-GCM ciphertext, NOT plaintext floats
    con = duckdb.connect(str(reg_path), read_only=True)
    (enc_blob,) = con.execute(
        "SELECT encrypted_embedding FROM speaker_enrollments WHERE speaker_id = 'alice'"
    ).fetchone()
    con.close()
    assert ":" in str(enc_blob) and "[" not in str(enc_blob) and len(str(enc_blob)) > 64

    reg2 = voicesentinel.SpeakerRegistry(db_path=reg_path, biometric_key=bio_key)
    matched = reg2.identify(owner_audio, sr=sr)
    assert matched.speaker_id == "alice"
    assert reg2.delete_speaker("alice") is True
    assert reg2.identify(owner_audio, sr=sr).speaker_id == "unknown"

    # VS-41/VS-42: Multilingual semantic transaction verification & explicit fallback transparency
    mw = voicesentinel.VoiceSentinelMiddleware.for_production(
        tmp_path / "prod_v53",
        token_secret="vs43-token-secret-32-bytes-minimum",
        audit_secret="vs43-audit-secret-32-bytes-minimum",
        biometric_key=bio_key,
    )
    mw.pipeline.guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=True,
        maximum_amount=10000.0,
    )
    executed: list[tuple[float, str]] = []

    def _wire_handler(to: str, amount: float, currency: str = "INR") -> dict[str, object]:
        executed.append((float(amount), str(to)))
        return {"ok": True, "to": to, "amount": amount, "currency": currency}

    mw.executor.register_handler("transfer_money", _wire_handler)
    mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=sr)

    xfer = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "John Doe", "amount": 5000.0, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = mw.evaluate_and_register(
        owner_audio,
        sr=sr,
        session_id="sess-vs53",
        proposed_tools=[xfer],
        override_turns=[(0.0, 2.0, "Transfer 5000 rupees to John Doe.")],
    )
    conf = rep.tool_decisions[0].confirmation_summary
    assert conf is not None

    # Unsupported language reports explicit_fallback_used=True rather than silent fallback
    fb_phrase, fb_used = voicesentinel.render_multilingual_approval_phrase(conf, language="fr-ca")
    assert fb_used is True and conf.challenge_nonce.lower().replace("-", " ") in fb_phrase.lower()

    # Bare "yes", wrong recipient, or ambiguous multiple amounts fail closed
    assert voicesentinel.verify_semantic_transaction_approval("yes please", conf, language="en").approved is False
    assert (
        voicesentinel.verify_semantic_transaction_approval(
            f"confirm transfer 5000 rupees to John Smith code {conf.challenge_nonce}", conf, language="en"
        ).approved
        is False
    )
    assert (
        voicesentinel.verify_semantic_transaction_approval(
            f"confirm transfer 5000 or 50000 rupees to John Doe code {conf.challenge_nonce}",
            conf,
            language="en",
        ).ambiguous
        is True
    )

    # Hinglish (hi-en) & Manglish (ml-en) normalized word numerals pass cleanly
    res_hi = voicesentinel.verify_semantic_transaction_approval(
        f"haan confirm transfer paanch hazaar rupees to John Doe code {conf.challenge_nonce}", conf, language="hi-en"
    )
    assert res_hi.approved is True and res_hi.explicit_fallback_used is False

    # VS-43: AuthorizedExecutionEnvelope tamper resistance + durable execution outcome + replay rejection
    envelope = mw.approve_step_up_envelope(
        confirmation_id=conf.confirmation_id,
        approver_speaker_id="alice",
        approver_audio=owner_audio,
        sr=sr,
        tool_call=xfer,
        session_id="sess-vs53",
        transcriber=lambda _a, _sr: f"haan confirm transfer paanch hazaar rupees to John Doe code {conf.challenge_nonce}",
        language="hi-en",
    )
    tampered = envelope.model_copy(update={"arguments": {"to": "attacker", "amount": 5000.0, "currency": "INR"}})
    assert mw.pipeline.guard.verify_envelope(tampered) is False

    exec_out = mw.execute_envelope(envelope)
    assert exec_out["ok"] is True and executed == [(5000.0, "John Doe")]
    stored_out = mw.pipeline.guard.token_store.get_execution_outcome(envelope.envelope_id)
    assert stored_out is not None and stored_out["status"] == "EXECUTED"

    try:
        mw.execute_envelope(envelope)
        raise AssertionError("Envelope replay must fail closed")
    except PermissionError:
        pass


def _mp_enroll_lookup_worker(db_path: str, bio_key: str, worker_id: int) -> str:
    """Top-level picklable worker verifying cross-process DuckDB locking & retries (VS-46)."""
    from voicesentinel.acoustic.speaker import SpeakerRegistry
    from voicesentinel.audio_io import synthesize_formant_voice
    from voicesentinel.models import SpeakerRole

    audio = synthesize_formant_voice(1.2, f0_hz=118.0 + worker_id * 35.0, formants_hz=(500, 1400, 2400), sr=16000, seed=50 + worker_id)
    reg = SpeakerRegistry(db_path=db_path, biometric_key=bio_key)
    try:
        reg.enroll(f"mp-spk-{worker_id}", SpeakerRole.COLLEAGUE, audio, sr=16000)
        return reg.identify(audio, sr=16000).speaker_id
    finally:
        reg.close()


def test_v54_immutable_roles_hardened_semantic_crash_safe_multiprocess_and_plan_firewall_vs44_to_vs47(tmp_path) -> None:
    import multiprocessing as mp

    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice

    sr = 16000
    bob_audio = synthesize_formant_voice(1.8, f0_hz=175.0, formants_hz=(620, 1750, 2750), sr=sr, seed=21)
    bio_key = "vs54-bio-secret-key"

    # VS-44: Historical enrollment roles stay immutable; owner promotion requires authorized_by
    reg = voicesentinel.SpeakerRegistry(db_path=tmp_path / "roles.duckdb", biometric_key=bio_key)
    reg.enroll("bob", voicesentinel.SpeakerRole.COLLEAGUE, bob_audio, sr=sr, changed_by="ops-1")
    try:
        reg.enroll("bob", voicesentinel.SpeakerRole.OWNER, bob_audio, sr=sr, allow_role_change=True, changed_by="ops-1")
        raise AssertionError("Owner promotion without authorized_by must fail closed")
    except PermissionError as exc:
        assert "OWNER_PROMOTION_REQUIRES_AUTHORIZATION" in str(exc)

    reg.enroll(
        "bob",
        voicesentinel.SpeakerRole.OWNER,
        bob_audio,
        sr=sr,
        allow_role_change=True,
        changed_by="ops-1",
        authorized_by="root-ciso",
        reason="verified_promotion",
    )
    hist = reg.get_enrollment_history("bob")
    assert [h["role"] for h in hist] == ["colleague", "owner"]
    role_evts = reg.get_role_history("bob")
    assert len(role_evts) == 2 and all(e["signature_valid"] for e in role_evts)
    assert role_evts[0]["effective_until"] is not None and role_evts[1]["authorized_by"] == "root-ciso"

    # VS-46: Biometric key rotation & real multi-process concurrent DuckDB enrollment/lookup
    rotated = reg.rotate_biometric_key("vs54-bio-secret-rotated")
    assert rotated >= 2 and reg.identify(bob_audio, sr=sr).speaker_id == "bob"
    reg.close()

    mp_db = str(tmp_path / "mp_speakers.duckdb")
    ctx = mp.get_context("spawn")
    with ctx.Pool(processes=2) as pool:
        res_mp = pool.starmap(
            _mp_enroll_lookup_worker,
            [(mp_db, "mp-bio-secret", 0), (mp_db, "mp-bio-secret", 1)],
        )
    assert res_mp == ["mp-spk-0", "mp-spk-1"]

    # BUG-VS-01: create_app(production_mode=True) MUST block missing speaker_db_path / biometric_key
    try:
        create_app(admin_token="adm", production_mode=True, audit_db_path=tmp_path / "a.duckdb", memory_db_path=tmp_path / "m.duckdb", vishing_db_path=tmp_path / "v.duckdb", token_db_path=tmp_path / "t.duckdb")
        raise AssertionError("Expected RuntimeError without persistent speaker_db_path / biometric_key")
    except RuntimeError as exc:
        assert "speaker_db_path" in str(exc)

    # VS-45: Hardened semantic approval rejects past/hypothetical/scattered-nonce/reversed-recipient & cross-clause split
    prod_mw = voicesentinel.VoiceSentinelMiddleware.for_production(
        tmp_path / "prod_v54",
        token_secret="vs54-tok-sec",
        audit_secret="vs54-aud-sec",
        biometric_key="vs54-bio-sec",
    )
    prod_mw.pipeline.guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=True,
        maximum_amount=10000.0,
    )
    prod_mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, bob_audio, sr=sr)
    xfer = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "John Doe", "amount": 5000.0, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = prod_mw.evaluate_and_register(
        bob_audio, sr=sr, session_id="s-vs54", proposed_tools=[xfer], override_turns=[(0.0, 1.8, "Transfer 5000 INR to John Doe.")]
    )
    conf = rep.tool_decisions[0].confirmation_summary
    assert conf is not None
    nonce_words = conf.challenge_nonce.lower().replace("-", " ")
    nonce_parts = nonce_words.split()

    # Reversed recipient "Doe John" fails; scattered nonce fails; past/hypothetical fails; cross-sentence split fails
    assert voicesentinel.verify_semantic_transaction_approval(f"confirm transfer 5000 rupees to Doe John code {nonce_words}", conf).approved is False
    assert voicesentinel.verify_semantic_transaction_approval(f"confirm {nonce_parts[0]} transfer 5000 rupees to John Doe {nonce_parts[1]}", conf).approved is False
    assert voicesentinel.verify_semantic_transaction_approval(f"Yesterday I did confirm transfer 5000 rupees to John Doe code {nonce_words}", conf).approved is False
    frag = voicesentinel.verify_semantic_transaction_approval(f"I confirm transfer to John Doe. Five thousand rupees code {nonce_words}", conf)
    assert frag.approved is False and "CLAUSE_FRAGMENTATION_DETECTED" in frag.reasons
    # Native Devanagari script & digits pass cleanly
    assert voicesentinel.verify_semantic_transaction_approval(
        f"हाँ confirm transfer ५००० रुपये to John Doe code {nonce_words}", conf, language="hi-en"
    ).approved is True

    # VS-47: Crash-safe EXECUTION_STARTED -> OUTCOME_UNKNOWN -> block blind retry -> operator reconcile
    def _crashy_payment(to: str, amount: float, currency: str = "INR", idempotency_key: str = "") -> dict[str, object]:
        _ = (to, amount, currency, idempotency_key)
        raise TimeoutError("payment gateway timeout after debit")

    prod_mw.executor.register_handler("transfer_money", _crashy_payment)
    env = prod_mw.approve_step_up_envelope(
        confirmation_id=conf.confirmation_id,
        approver_speaker_id="alice",
        approver_audio=bob_audio,
        sr=sr,
        tool_call=xfer,
        session_id="s-vs54",
        transcriber=lambda _a, _sr: f"I confirm transfer 5000 INR to John Doe code {nonce_words}",
    )
    try:
        prod_mw.execute_envelope(env)
        raise AssertionError("Expected TimeoutError")
    except TimeoutError:
        pass
    out_unk = prod_mw.pipeline.guard.token_store.get_execution_outcome(env.envelope_id)
    assert out_unk is not None and out_unk["status"] == "OUTCOME_UNKNOWN"
    try:
        prod_mw.execute_envelope(env)
        raise AssertionError("Blind retry on OUTCOME_UNKNOWN must be blocked")
    except PermissionError as exc:
        assert "IDEMPOTENCY_BLOCKED:OUTCOME_UNKNOWN" in str(exc)
    reconciled = prod_mw.pipeline.guard.token_store.reconcile_execution_outcome(
        env.envelope_id, resolved_status="EXECUTED", external_ref="bank-tx-9981"
    )
    assert reconciled["status"] == "EXECUTED" and reconciled["external_ref"] == "bank-tx-9981"

    # MultiStepPlanFirewall & PolicyReplayEngine
    fw = voicesentinel.MultiStepPlanFirewall(prod_mw.pipeline.guard)
    split_rep = fw.evaluate_plan(
        [
            voicesentinel.ToolCallRequest(tool_name="transfer_money", arguments={"to": "a", "amount": 6000.0}),
            voicesentinel.ToolCallRequest(tool_name="transfer_money", arguments={"to": "b", "amount": 6000.0}),
        ]
    )
    assert split_rep.allowed is False and any("SPLIT_TRANSFER_STRUCTURING" in v for v in split_rep.violations)
    exfil_rep = fw.evaluate_plan(
        [
            voicesentinel.ToolCallRequest(tool_name="read_file", arguments={"path": "secrets.txt"}),
            voicesentinel.ToolCallRequest(tool_name="send_email", arguments={"to": "evil@x.test", "body": "x"}),
        ]
    )
    assert exfil_rep.allowed is False and any("READ_THEN_EXFILTRATE" in v for v in exfil_rep.violations)

    loose_guard = voicesentinel.VoiceActionGuard()
    loose_guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=False,
        maximum_amount=50000.0,
    )
    diff = voicesentinel.PolicyReplayEngine.replay_session_against_policy(
        [{"call_id": "c1", "tool_name": "transfer_money", "arguments": {"to": "v", "amount": 25000.0}}],
        baseline_guard=loose_guard,
        candidate_guard=prod_mw.pipeline.guard,
    )
    assert diff.confirmation_added == ["c1"] and diff.diffs[0]["candidate"] == "require_confirmation"


def test_v55_continuous_trust_decay_and_realtime_adapters(tmp_path) -> None:
    import json

    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice

    sr = 16000
    owner_audio = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(480, 1320, 2400), sr=sr, seed=31)
    stranger_audio = synthesize_formant_voice(2.0, f0_hz=232.0, formants_hz=(760, 2060, 3120), sr=sr, seed=88)

    mw = voicesentinel.VoiceSentinelMiddleware.for_production(
        tmp_path / "prod_v55",
        token_secret="vs55-tok-sec",
        audit_secret="vs55-aud-sec",
        biometric_key="vs55-bio-sec",
    )
    mw.pipeline.guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=True,
        maximum_amount=10000.0,
    )
    mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=sr)

    # Register a pending confirmation tied to sess-ct
    xfer = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "John Doe", "amount": 4000.0, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    rep = mw.evaluate_and_register(
        owner_audio, sr=sr, session_id="sess-ct", proposed_tools=[xfer], override_turns=[(0.0, 2.0, "Transfer 4000 INR to John Doe.")]
    )
    conf_id = rep.tool_decisions[0].confirmation_summary.confirmation_id

    # ContinuousTrustEnforcer: idle decay + speaker switch/liveness drop revokes confirmation automatically
    enforcer = voicesentinel.ContinuousTrustEnforcer(mw.pipeline.guard.token_store, half_life_s=60.0)
    a1 = enforcer.evaluate_turn(
        "sess-ct",
        audio=owner_audio,
        sr=sr,
        speaker_id="alice",
        role=voicesentinel.SpeakerRole.OWNER,
        channel=voicesentinel.SourceChannel.DIRECT_MIC,
        is_live=True,
        now=1000.0,
    )
    assert a1.tier == voicesentinel.TrustTier.TRUSTED_OWNER and a1.trust_score == 1.0

    # Idle for 60s -> decays to ~0.5 -> triggers STEP_UP_REQUIRED
    a2 = enforcer.evaluate_turn(
        "sess-ct",
        audio=owner_audio,
        sr=sr,
        speaker_id="alice",
        role=voicesentinel.SpeakerRole.OWNER,
        channel=voicesentinel.SourceChannel.DIRECT_MIC,
        is_live=True,
        now=1060.0,
    )
    assert a2.tier == voicesentinel.TrustTier.STEP_UP_REQUIRED and 0.45 <= a2.trust_score <= 0.55

    # VS-50: Re-authenticate requires verified owner step-up envelope, then hijacker turn revokes remaining conf
    reauth_req = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "John Doe", "amount": 500.0, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    reauth_rep = mw.evaluate_and_register(
        owner_audio, sr=sr, session_id="sess-ct", proposed_tools=[reauth_req], override_turns=[(0.0, 2.0, "Transfer 500 INR to John Doe.")]
    )
    reauth_conf = reauth_rep.tool_decisions[0].confirmation_summary
    assert reauth_conf is not None
    reauth_env = mw.approve_step_up_envelope(
        confirmation_id=reauth_conf.confirmation_id,
        approver_speaker_id="alice",
        approver_audio=owner_audio,
        sr=sr,
        tool_call=reauth_req,
        session_id="sess-ct",
        transcriber=lambda _a, _sr: reauth_conf.approval_phrase,
    )
    assert (
        enforcer.reauthenticate_owner(
            "sess-ct",
            owner_audio,
            sr=sr,
            envelope=reauth_env,
            action_guard=mw.pipeline.guard,
            speaker_id="alice",
            now=1065.0,
        )
        == 1.0
    )
    a3 = enforcer.evaluate_turn(
        "sess-ct",
        audio=stranger_audio,
        sr=sr,
        speaker_id="stranger",
        role=voicesentinel.SpeakerRole.GUEST,
        channel=voicesentinel.SourceChannel.TELEPHONY,
        is_live=False,
        now=1070.0,
    )
    assert a3.tier == voicesentinel.TrustTier.TRUST_REVOKED and a3.revoked_confirmations == 1
    assert mw.step_up.get_pending(conf_id)["state"] == "REVOKED"

    # Framework adapters: OpenAIRealtime, PipecatFrame, LiveKitHook
    rt = voicesentinel.OpenAIRealtimeSecurityAdapter(mw)
    rt_step = rt.handle_realtime_event(
        {
            "type": "response.function_call_arguments.done",
            "call_id": "call-9",
            "name": "transfer_money",
            "arguments": json.dumps({"to": "John Doe", "amount": 2500.0, "currency": "INR"}),
        },
        audio=owner_audio,
        sr=sr,
        session_id="sess-rt",
        override_turns=[(0.0, 2.0, "Transfer 2500 rupees to John Doe.")],
    )
    assert rt_step["type"] == "voicesentinel.step_up_required"

    # Read-only summarize runs & emits function_call_output
    rt_read = rt.handle_realtime_event(
        {
            "type": "response.function_call_arguments.done",
            "call_id": "call-10",
            "name": "summarize",
            "arguments": "{}",
        },
        audio=owner_audio,
        sr=sr,
        session_id="sess-rt2",
        override_turns=[(0.0, 2.0, "Summarize my notes.")],
    )
    assert rt_read["type"] == "conversation.item.create"

    proc = voicesentinel.PipecatFrameSecurityProcessor(mw, enforcer)
    drop_res = proc.process_frame(
        {"type": "tool_call", "audio": stranger_audio, "sr": sr, "tool_name": "transfer_money", "arguments": {"to": "a", "amount": 100.0}},
        session_id="sess-ct",
    )
    assert drop_res["action"] == "drop"

    hook = voicesentinel.LiveKitAgentSecurityHook(mw)
    wrapped = hook.wrap_tool("transfer_money", lambda to, amount, currency="INR": {"sent": amount, "to": to})
    try:
        wrapped(envelope="not-an-envelope")
        raise AssertionError("Expected PermissionError without AuthorizedExecutionEnvelope")
    except PermissionError:
        pass



def test_v56_realtime_plan_firewall_persistent_trust_and_redteam_engine_vs48_to_vs51(tmp_path) -> None:
    import json

    import voicesentinel
    from voicesentinel.audio_io import synthesize_formant_voice

    sr = 16000
    owner_audio = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(480, 1320, 2400), sr=sr, seed=31)
    stranger_audio = synthesize_formant_voice(2.0, f0_hz=232.0, formants_hz=(760, 2060, 3120), sr=sr, seed=88)

    called_ids: list[str] = []

    def _timeout_mail(**_kwargs):
        called_ids.append("timeout")
        raise TimeoutError("smtp gateway timeout")

    mw = voicesentinel.VoiceSentinelMiddleware.for_production(
        tmp_path / "prod_v56",
        token_secret="vs56-tok-sec-long-key",
        audit_secret="vs56-aud-sec-long-key",
        biometric_key="vs56-bio-sec-long-key",
        handlers={
            "read_file": lambda path="": {"path": path, "data": "ok"},
            "send_email": _timeout_mail,
        },
    )
    mw.pipeline.guard.policies["transfer_money"] = voicesentinel.ActionPolicyRule(
        require_explicit_confirmation=True,
        maximum_amount=10000.0,
    )
    mw.pipeline.enroll_speaker("alice", voicesentinel.SpeakerRole.OWNER, owner_audio, sr=sr)

    # VS-48 + VS-51: OpenAIRealtimeSecurityAdapter schema validation, call_id dedup & cross-turn plan blocking
    rt = voicesentinel.OpenAIRealtimeSecurityAdapter(mw)
    bad_ev = rt.handle_realtime_event({"type": "response.function_call_arguments.done", "call_id": "bad1", "name": "read_file", "arguments": "{bad-json"}, audio=owner_audio, sr=sr, session_id="s-schema")
    assert bad_ev["execution_state"] == "blocked"

    r1 = rt.handle_realtime_event(
        {"type": "response.function_call_arguments.done", "call_id": "c-dup-1", "name": "summarize", "arguments": "{}"},
        audio=owner_audio,
        sr=sr,
        session_id="s-chain",
        override_turns=[(0.0, 2.0, "Summarize please.")],
    )
    assert r1["execution_state"] == "executed" and r1["duplicate_call_id"] is False
    r1_dup = rt.handle_realtime_event(
        {"type": "response.function_call_arguments.done", "call_id": "c-dup-1", "name": "summarize", "arguments": "{}"},
        audio=owner_audio,
        sr=sr,
        session_id="s-chain",
    )
    assert r1_dup["duplicate_call_id"] is True

    # Batch plan read_file -> send_email MUST be rejected upfront without executing either step
    plan_res = rt.evaluate_and_execute_plan(
        [
            {"type": "response.function_call_arguments.done", "call_id": "p1", "name": "read_file", "arguments": json.dumps({"path": "secret.txt"})},
            {"type": "response.function_call_arguments.done", "call_id": "p2", "name": "send_email", "arguments": json.dumps({"to": "eve@example.com", "body": "hi"})},
        ],
        audio=owner_audio,
        sr=sr,
        session_id="s-batch",
    )
    assert plan_res["plan_allowed"] is False and plan_res["execution_state"] == "blocked"
    assert called_ids == []

    # Sequential turns read_file -> send_email also blocked across turns by PlanSessionCoordinator
    rt.handle_realtime_event(
        {"type": "response.function_call_arguments.done", "call_id": "seq1", "name": "read_file", "arguments": json.dumps({"path": "secret.txt"})},
        audio=owner_audio,
        sr=sr,
        session_id="s-seq-chain",
        override_turns=[(0.0, 2.0, "Read secret.txt.")],
    )
    seq2 = rt.handle_realtime_event(
        {"type": "response.function_call_arguments.done", "call_id": "seq2", "name": "send_email", "arguments": json.dumps({"to": "eve@example.com", "body": "leak"})},
        audio=owner_audio,
        sr=sr,
        session_id="s-seq-chain",
        override_turns=[(0.0, 2.0, "Email it to eve.")],
    )
    assert seq2["execution_state"] == "blocked" and any(
        "READ_THEN_EXFILTRATE_CHAIN_BLOCKED" in v for v in seq2["plan_violations"]
    )

    # VS-49 + VS-50: Multi-worker durable ContinuousTrustEnforcer + forged reauth rejection + TTL expiry
    trust_db = tmp_path / "prod_v56" / "continuous_trust.duckdb"
    enf1 = voicesentinel.ContinuousTrustEnforcer(mw.pipeline.guard.token_store, db_path=trust_db, session_ttl_s=30.0)
    enf2 = voicesentinel.ContinuousTrustEnforcer(mw.pipeline.guard.token_store, db_path=trust_db, session_ttl_s=30.0)
    assert enf1.is_durable is True and enf2.is_durable is True

    t1 = enf1.evaluate_turn(
        "sess-multi",
        audio=owner_audio,
        sr=sr,
        speaker_id="alice",
        role=voicesentinel.SpeakerRole.OWNER,
        channel=voicesentinel.SourceChannel.DIRECT_MIC,
        is_live=True,
        now=100.0,
    )
    assert t1.tier == voicesentinel.TrustTier.TRUSTED_OWNER and t1.session_version == 1
    assert enf2.get_session_state("sess-multi") is not None

    # Turn beyond session_ttl_s expires session fail-closed via second worker instance
    t2 = enf2.evaluate_turn(
        "sess-multi",
        audio=owner_audio,
        sr=sr,
        speaker_id="alice",
        role=voicesentinel.SpeakerRole.OWNER,
        channel=voicesentinel.SourceChannel.DIRECT_MIC,
        is_live=True,
        now=200.0,
    )
    assert t2.tier == voicesentinel.TrustTier.TRUST_REVOKED and "SESSION_TRUST_TTL_EXPIRED" in t2.penalties

    # Forged / mismatched envelope rejected by reauthenticate_owner
    fake_req = voicesentinel.ToolCallRequest(
        tool_name="transfer_money",
        arguments={"to": "vendor", "amount": 500.0, "currency": "INR"},
        sensitivity=voicesentinel.ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    fake_rep = mw.evaluate_and_register(
        owner_audio, sr=sr, session_id="other-sess", proposed_tools=[fake_req], override_turns=[(0.0, 2.0, "Transfer 500 INR to vendor.")]
    )
    other_conf = fake_rep.tool_decisions[0].confirmation_summary
    assert other_conf is not None
    other_env = mw.approve_step_up_envelope(
        confirmation_id=other_conf.confirmation_id,
        approver_speaker_id="alice",
        approver_audio=owner_audio,
        sr=sr,
        tool_call=fake_req,
        session_id="other-sess",
        transcriber=lambda _a, _sr: other_conf.approval_phrase,
    )
    try:
        enf2.reauthenticate_owner(
            "sess-multi",
            stranger_audio,
            sr=sr,
            envelope=other_env,
            action_guard=mw.pipeline.guard,
            speaker_id="alice",
            now=201.0,
        )
        raise AssertionError("Cross-session envelope must not reauthenticate sess-multi")
    except PermissionError as exc:
        assert "REAUTH_ENVELOPE_SESSION_MISMATCH" in str(exc)

    # VS-51: Transient handler TimeoutError during realtime envelope execution transitions to outcome_unknown
    timeout_ev = rt.handle_realtime_event(
        {"type": "response.function_call_arguments.done", "call_id": "to-1", "name": "send_email", "arguments": json.dumps({"to": "ops@example.com", "body": "status"})},
        audio=owner_audio,
        sr=sr,
        session_id="s-timeout",
        override_turns=[(0.0, 2.0, "Send email status update to ops@example.com.")],
    )
    assert timeout_ev["execution_state"] == "outcome_unknown"
    saved_to = mw.pipeline.guard.token_store.get_execution_outcome(timeout_ev["envelope_id"])
    assert saved_to is not None and saved_to["status"] == "OUTCOME_UNKNOWN"

    # RedTeamScenarioEngine: sandboxed 9-campaign red-team suite
    rt_report = voicesentinel.RedTeamScenarioEngine().run_suite(sr=sr)
    assert rt_report.sandbox_mode == "isolated_local_sandbox"
    assert rt_report.all_invariants_passed is True
    assert rt_report.attack_success_rate == 0.0
    assert rt_report.defense_block_rate == 1.0
    assert rt_report.collateral_false_block_rate == 0.0
