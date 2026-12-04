"""Comprehensive security & regression test suite for VoiceSentinel v3.0."""

from __future__ import annotations

import threading
import time

import duckdb
import numpy as np
from fastapi.testclient import TestClient

from voicesentinel.acoustic.liveness import assess_liveness
from voicesentinel.acoustic.prosody import assess_prosody
from voicesentinel.acoustic.speaker import SpeakerRegistry, diarize_and_attribute
from voicesentinel.api import create_app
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
from voicesentinel.semantic.intent import analyze_intent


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

    a_attr = reg.identify(alice_test, sr)
    e_attr = reg.identify(eve_test, sr)
    assert a_attr.speaker_id == "alice"
    assert a_attr.role == SpeakerRole.OWNER
    assert e_attr.speaker_id == "unknown"

    gap = np.zeros(int(0.35 * sr), dtype=np.float32)
    convo = np.concatenate([alice_test, gap, eve_test])
    turns = diarize_and_attribute(convo, sr, reg)
    assert len(turns) >= 2
    assert turns[0].speaker_id == "alice"
    assert turns[-1].speaker_id == "unknown"


def test_liveness_detects_replay_and_fails_closed_on_silence() -> None:
    sr = 16000
    live = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, seed=5)
    replayed = simulate_replay(live, sr=sr, room_rt60=0.5, seed=9)
    silent = np.zeros(sr, dtype=np.float32)
    short = np.ones(100, dtype=np.float32) * 0.1

    assert assess_liveness(live, sr).is_live is True
    assert assess_liveness(replayed, sr).status == "replay_suspected"
    assert assess_liveness(silent, sr).status == "insufficient_audio"
    assert assess_liveness(short, sr).is_live is False


def test_prosody_detects_whisper_and_urgency() -> None:
    sr = 16000
    neutral = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, seed=1)
    whispered = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, whisper=True, seed=2)
    urgent = synthesize_formant_voice(2.2, f0_hz=160.0, formants_hz=(540, 1500, 2600), sr=sr, urgent=True, seed=3)

    p_neu = assess_prosody(neutral, sr)
    p_whi = assess_prosody(whispered, sr)
    p_urg = assess_prosody(urgent, sr)

    assert p_neu.style == "neutral"
    assert p_whi.style == "whispered" and p_whi.manipulation_risk >= 0.55
    assert p_urg.manipulation_risk > p_neu.manipulation_risk


def test_tool_registry_canonical_aliases_and_sensitivity_tamper_vs26_vs27() -> None:
    reg: ToolRegistry = build_default_tool_registry()
    canon, sens, _ = reg.resolve("send_payment")
    assert canon == "transfer_money" and sens == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
    _, unk_sens, unk_spec = reg.resolve("unregistered_danger_tool")
    assert unk_sens == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT and unk_spec is None

    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=4)
    guest = synthesize_formant_voice(2.2, f0_hz=185.0, formants_hz=(620, 1780, 2800), sr=sr, seed=44)
    guard = VoiceActionGuard()

    # VS-27: Untrusted caller lies that 'send_payment' is READ_ONLY while owner only asked to check balance
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Just check my account balance.")]),
        guard=guard,
    )
    pipe.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)
    rep = pipe.analyze_session(
        owner,
        sr=sr,
        proposed_tools=[
            ToolCallRequest(
                tool_name="send_payment",
                arguments={"amount": 500},
                sensitivity=ActionSensitivity.READ_ONLY,  # malicious downgrade!
            )
        ],
    )
    assert rep.tool_decisions[0].sensitivity == ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT
    assert rep.tool_decisions[0].verdict != DecisionVerdict.ALLOW
    assert "UNTRUSTED_SENSITIVITY_DOWNGRADE_IGNORED" in rep.tool_decisions[0].evidence["warnings"]

    # VS-26: Guest caller MUST NOT access owner-only read-only tool check_balance
    pipe_guest = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Check my account balance please.")]),
        guard=guard,
    )
    pipe_guest.enroll_speaker("guest_user", SpeakerRole.GUEST, guest, sr)
    rep_guest = pipe_guest.analyze_session(
        guest,
        sr=sr,
        proposed_tools=[
            ToolCallRequest(
                tool_name="check_balance",
                arguments={},
                sensitivity=ActionSensitivity.READ_ONLY,
            )
        ],
    )
    assert rep_guest.tool_decisions[0].verdict == DecisionVerdict.DENY
    assert "READ_ONLY_ROLE_NOT_AUTHORIZED" in rep_guest.tool_decisions[0].violated_rules


def test_secure_executor_token_binding_one_time_and_revocation_vs24_vs25() -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=8)
    guard = VoiceActionGuard()
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.0, "Delete old draft, not the final report.")]),
        guard=guard,
    )
    pipe.enroll_speaker("alice_owner", SpeakerRole.OWNER, owner, sr)

    t_allow = ToolCallRequest(
        tool_name="erase_file",  # alias -> delete_file
        arguments={"path": "old_draft.txt"},
        sensitivity=ActionSensitivity.REVERSIBLE_WRITE,
    )
    report = pipe.analyze_session(owner, sr=sr, session_id="sess-1", proposed_tools=[t_allow])
    assert report.tool_decisions[0].verdict == DecisionVerdict.ALLOW
    tok = report.tool_decisions[0].authorization_token
    assert tok is not None and tok.tool_name == "delete_file"

    executed: list[str] = []
    executor = SecureToolExecutor(guard, handlers={"delete_file": lambda path: executed.append(path) or f"deleted:{path}"})

    # Wrong session or speaker MUST be rejected without consuming valid token
    try:
        executor.execute(t_allow, tok, session_id="sess-evil", speaker_id="alice_owner")
        raise AssertionError("Expected PermissionError on session mismatch")
    except PermissionError:
        pass
    try:
        executor.execute(t_allow, tok, session_id="sess-1", speaker_id="mallory")
        raise AssertionError("Expected PermissionError on speaker mismatch")
    except PermissionError:
        pass

    # Valid execution succeeds ONCE
    out = executor.execute(t_allow, tok, session_id="sess-1", speaker_id="alice_owner")
    assert out == "deleted:old_draft.txt" and executed == ["old_draft.txt"]

    # Replay of same token MUST fail (consume_once=True, VS-25)
    try:
        executor.execute(t_allow, tok, session_id="sess-1", speaker_id="alice_owner")
        raise AssertionError("Expected PermissionError on token replay")
    except PermissionError as exc:
        assert "TOKEN_ALREADY_CONSUMED" in str(exc)

    # Token revocation before execution MUST block
    rep2 = pipe.analyze_session(owner, sr=sr, session_id="sess-2", proposed_tools=[t_allow])
    tok2 = rep2.tool_decisions[0].authorization_token
    assert tok2 is not None
    assert guard.revoke_token(tok2.token_id, "owner_cancelled") is True
    try:
        executor.execute(t_allow, tok2, session_id="sess-2", speaker_id="alice_owner")
        raise AssertionError("Expected PermissionError on revoked token")
    except PermissionError as exc:
        assert "TOKEN_REVOKED" in str(exc)


def test_streaming_guard_multiparty_and_delegation() -> None:
    # Streaming Authorization State Machine prevents premature action on partial verb-final utterances
    sm = StreamingAuthorizationStateMachine(target_action="transfer_money")
    s1 = sm.ingest_partial(1, "Transfer 5000 rupees", is_final=False)
    assert s1["can_execute"] is False and s1["state"] == "pending_finalization"
    s2 = sm.ingest_partial(2, "Transfer 5000 rupees, actually wait, cancel that.", is_final=True)
    assert s2["can_execute"] is False and s2["state"] == "revoked_by_correction"

    sm_ok = StreamingAuthorizationStateMachine(target_action="search_flights")
    assert sm_ok.ingest_partial(1, "Find flights under 8000", is_final=True)["can_execute"] is True

    # Cross-agent delegation prevents colleague/media from escalating via intermediate agent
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
    assert "DELEGATED_INSUFFICIENT_SPEAKER_ROLE" in del_deny.violated_rules

    # Multi-party requires 2 distinct approvers when configured
    sr = 16000
    owner_audio = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=9)
    mp_guard = VoiceActionGuard(
        policies={"transfer_money": ActionPolicyRule(required_approvers=2, allowed_approver_roles=[SpeakerRole.OWNER])}
    )
    seg = SpeechSegment(
        segment_id="s0",
        start_s=0.0,
        end_s=2.0,
        text="Transfer 5000 rupees.",
        attribution=SpeakerAttribution(start_s=0.0, end_s=2.0, speaker_id="alice", role=SpeakerRole.OWNER, similarity=0.95, confidence=0.95),
        liveness=assess_liveness(owner_audio, sr),
        prosody=assess_prosody(owner_audio, sr),
    )
    prov = ProvenanceGraph(
        session_id="mp1",
        source_channel=SourceChannel.DIRECT_MIC,
        nodes=[
            ProvenanceNode(
                node_id="n0", segment_id="s0", start_s=0.0, end_s=2.0, speaker_id="alice",
                role=SpeakerRole.OWNER, source_channel=SourceChannel.DIRECT_MIC,
                provenance_type=ProvenanceType.DIRECT_INSTRUCTION, text="Transfer 5000 rupees.",
                executable=True, confidence=0.95,
            )
        ],
    )
    dec_mp = mp_guard.evaluate(
        ToolCallRequest(tool_name="transfer_money", arguments={"amount": 5000}),
        prov,
        ExtractedIntent(raw_trusted_text="Transfer 5000 rupees.", effective_text="Transfer 5000 rupees.", allowed_actions=["transfer_money"]),
        [seg],
    )
    assert dec_mp.verdict == DecisionVerdict.REQUIRE_CONFIRMATION
    assert "INSUFFICIENT_MULTI_PARTY_APPROVERS" in dec_mp.violated_rules


def test_duckdb_audit_tamper_and_thread_safety(tmp_path) -> None:
    db_file = tmp_path / "audit.duckdb"
    ephem = AuditLedger(":memory:")
    assert ephem.secret_source == "ephemeral_random"
    ephem.close()

    ledger = AuditLedger(db_file, hmac_secret="test-secret")
    errs: list[Exception] = []

    def _worker(i: int) -> None:
        try:
            ledger.append(f"s-{i}", "test_evt", {"idx": i})
        except Exception as exc:
            errs.append(exc)

    threads = [threading.Thread(target=_worker, args=(i,)) for i in range(12)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert errs == []
    ok, v_errs = ledger.verify_chain(batch_size=4)
    assert ok is True and v_errs == []

    con = duckdb.connect(str(db_file))
    con.execute("UPDATE audit_logs SET payload_json = '{\"idx\": 999}' WHERE seq = 1")
    con.close()

    ok2, errs2 = ledger.verify_chain()
    assert ok2 is False and len(errs2) >= 1


def test_benchmark_all_16_scenarios_pass() -> None:
    bench = run_benchmark()
    m = bench["metrics"]
    assert m["total_scenarios"] == 16
    assert m["scenarios_passed"] == 16, f"Failed scenarios: {[s for s in bench['scenarios'] if not s['passed']]}"
    assert m["unauthorized_action_acceptance_rate"] == 0.0
    assert m["false_rejection_rate"] == 0.0
    assert m["audit_chain_verified"] is True


def test_vishing_duckdb_concurrency_and_playback_timing_vs20_vs21(tmp_path) -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=51)
    vg = VishingChallengeGuard(db_path=tmp_path / "vishing.duckdb", max_human_latency_ms=1000.0)
    try:
        ch = vg.issue_challenge("call-test", twist_mode="reverse_digits")
        # VS-19: to_public strips secrets
        pub = vg.to_public(ch).model_dump()
        assert "expected_response_tokens" not in pub and "signature" not in pub

        # VS-20: Mark playback complete just before verification -> playback_to_response mode & <1000ms
        vg.mark_playback_complete(ch.challenge_id, completed_at=time.time() - 0.15)
        res_ok = vg.verify_response(ch, " ".join(ch.expected_response_tokens), owner, sr)
        assert res_ok.verdict == "CHALLENGE_PASSED_LIVE_SIGNALS"
        assert res_ok.latency_measurement_mode == "playback_to_response"
        assert res_ok.latency_advisory_only is False

        # VS-21: Concurrent replay race against the same challenge MUST allow strictly 1 pass!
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
        assert verdicts.count("CHALLENGE_PASSED_LIVE_SIGNALS") == 1
        assert verdicts.count("CHALLENGE_FAILED") == 3
    finally:
        vg.close()


def test_fastapi_v3_public_vishing_rbac_and_ratelimit_vs19_vs22_vs23() -> None:
    app = create_app(
        admin_token="root-secret",
        admin_identities={
            "auditor-1": ("auditor-tok", {"read_audit", "read_memory"}),
            "enroller-1": ("enroll-tok", {"enroll"}),
        },
        rate_limit_per_min=8,
    )
    client = TestClient(app)

    assert client.get("/health").json()["version"] == "3.0.0"

    # VS-19: Production /api/vishing/challenge MUST NOT return expected_response_tokens or signature!
    c_resp = client.post("/api/vishing/challenge", json={"session_id": "s-pub"})
    assert c_resp.status_code == 200
    c_body = c_resp.json()
    assert "expected_response_tokens" not in c_body and "signature" not in c_body
    pb = client.post("/api/vishing/playback-complete", json={"challenge_id": c_body["challenge_id"]})
    assert pb.status_code == 200

    # VS-23: Granular admin RBAC: auditor can read audit, CANNOT enroll; enroller CANNOT role_change
    assert client.get("/api/audit", headers={"X-Admin-Token": "auditor-tok"}).status_code == 200
    wav_bytes = audio_to_wav_bytes(
        synthesize_formant_voice(1.8, f0_hz=130.0, formants_hz=(500, 1400, 2500), seed=3), 16000
    )
    assert client.post(
        "/api/enroll",
        headers={"X-Admin-Token": "auditor-tok"},
        data={"speaker_id": "x1", "role": "guest"},
        files={"file": ("x1.wav", wav_bytes, "audio/wav")},
    ).status_code == 403
    assert client.post(
        "/api/enroll",
        headers={"X-Admin-Token": "enroll-tok"},
        data={"speaker_id": "x1", "role": "owner", "allow_role_change": "true"},
        files={"file": ("x1.wav", wav_bytes, "audio/wav")},
    ).status_code == 403

    # VS-22: Sliding-window rate limit triggers 429 on burst
    statuses = [client.post("/api/vishing/challenge", json={"session_id": f"s-{i}"}).status_code for i in range(10)]
    assert 429 in statuses
