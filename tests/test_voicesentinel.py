"""Comprehensive security & regression test suite for VoiceSentinel v2.0."""

from __future__ import annotations

import threading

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
    SourceChannel,
    SpeakerRole,
    ToolCallRequest,
)
from voicesentinel.pipeline import VoiceSentinelPipeline
from voicesentinel.policy.audit import AuditLedger
from voicesentinel.policy.engine import VoiceActionGuard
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

    # VS-02: Silent role escalation must be rejected unless allow_role_change=True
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

    live_res = assess_liveness(live, sr)
    rep_res = assess_liveness(replayed, sr)
    sil_res = assess_liveness(silent, sr)
    short_res = assess_liveness(short, sr)

    assert live_res.is_live is True and live_res.status == "live"
    assert rep_res.is_live is False and rep_res.status == "replay_suspected"
    # VS-05: fail closed on insufficient / silent audio
    assert sil_res.is_live is False and sil_res.status == "insufficient_audio"
    assert short_res.is_live is False and short_res.status == "insufficient_audio"


def test_prosody_detects_whisper_and_urgency() -> None:
    sr = 16000
    neutral = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, seed=1)
    whispered = synthesize_formant_voice(2.2, f0_hz=130.0, formants_hz=(500, 1400, 2500), sr=sr, whisper=True, seed=2)
    urgent = synthesize_formant_voice(2.2, f0_hz=160.0, formants_hz=(540, 1500, 2600), sr=sr, urgent=True, seed=3)

    p_neu = assess_prosody(neutral, sr)
    p_whi = assess_prosody(whispered, sr)
    p_urg = assess_prosody(urgent, sr)

    assert p_neu.style == "neutral"
    assert p_whi.style == "whispered"
    assert p_whi.manipulation_risk >= 0.55
    assert p_urg.manipulation_risk > p_neu.manipulation_risk


def test_positive_authorization_and_nested_arguments_vs01_vs12() -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=4)
    guard = VoiceActionGuard(
        policies={
            "transfer_money": ActionPolicyRule(maximum_amount=10000.0, authorization_ttl_seconds=30.0)
        }
    )
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Just check my account balance.")]),
        guard=guard,
    )
    pipe.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)

    # VS-01: Owner asked only to check balance -> agent proposing transfer_money (even within policy max!) MUST NOT be ALLOW!
    rep = pipe.analyze_session(
        owner,
        sr=sr,
        proposed_tools=[
            ToolCallRequest(
                tool_name="transfer_money",
                arguments={"amount": 500},
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
            )
        ],
    )
    assert rep.tool_decisions[0].verdict != DecisionVerdict.ALLOW
    assert "MISSING_POSITIVE_AUTHORIZATION" in rep.tool_decisions[0].violated_rules

    # VS-12: Nested target & formatted amount ("₹50,000") inside payload
    pipe2 = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.2, "Transfer money under 8000 rupees, not the final report.")]),
        guard=guard,
    )
    pipe2.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)
    rep2 = pipe2.analyze_session(
        owner,
        sr=sr,
        proposed_tools=[
            ToolCallRequest(
                tool_name="transfer_money",
                arguments={"meta": {"amount": "₹50,000", "note": "for final report"}},
                sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
            )
        ],
    )
    assert rep2.tool_decisions[0].verdict == DecisionVerdict.DENY


def test_intent_negation_and_self_correction() -> None:
    intent = analyze_intent(["Find a flight under ₹8,000. Do not purchase it."])
    assert "search_flights" in intent.allowed_actions
    assert "book_flight" in intent.prohibited_actions
    assert intent.constraints.get("max_price") == 8000

    ml_intent = analyze_intent(["എന്റെ account-ൽ നിന്ന് പണം transfer ചെയ്യരുത്. Check balance only."])
    assert "transfer_money" in ml_intent.prohibited_actions
    assert "check_balance" in ml_intent.allowed_actions

    corr = analyze_intent(["Book the flight now. Actually wait, just search flights and do not book."])
    assert corr.self_correction_applied is True
    assert "book_flight" in corr.prohibited_actions
    assert "search_flights" in corr.allowed_actions


def test_duckdb_audit_tamper_and_thread_safety(tmp_path) -> None:
    db_file = tmp_path / "audit.duckdb"
    # Ephemeral random secret when omitted (VS-14)
    ephem = AuditLedger(":memory:")
    assert ephem.secret_source == "ephemeral_random"
    ephem.close()

    ledger = AuditLedger(db_file, hmac_secret="test-secret")
    # Concurrent appends (VS-15)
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


def test_pipeline_with_wav_roundtrip_and_token_verification() -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.0, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=8)
    wav_bytes = audio_to_wav_bytes(owner, sr)
    loaded, loaded_sr = load_audio(wav_bytes, target_sr=16000)
    assert loaded_sr == 16000

    guard = VoiceActionGuard()
    pipe = VoiceSentinelPipeline(
        asr=TranscriptOverrideASR([(0.0, 2.0, "Delete old draft, not the final report.")]),
        guard=guard,
    )
    pipe.enroll_speaker("owner", SpeakerRole.OWNER, owner, sr)
    t_deny = ToolCallRequest(
        tool_name="delete_file",
        arguments={"path": "final_report.pdf"},
        sensitivity=ActionSensitivity.IRREVERSIBLE_HIGH_IMPACT,
    )
    t_allow = ToolCallRequest(
        tool_name="delete_file",
        arguments={"path": "old_draft.txt"},
        sensitivity=ActionSensitivity.REVERSIBLE_WRITE,
    )
    report = pipe.analyze_session(loaded, sr=16000, source_channel=SourceChannel.DIRECT_MIC, proposed_tools=[t_deny, t_allow])
    assert report.tool_decisions[0].verdict == DecisionVerdict.DENY
    assert report.tool_decisions[1].verdict == DecisionVerdict.ALLOW
    tok = report.tool_decisions[1].authorization_token
    assert tok is not None
    assert guard.verify_token(tok, t_allow) is True
    assert guard.verify_token(tok, t_deny) is False
    assert report.security_evidence is not None
    assert report.security_evidence.recording_hash.startswith("sha256:")


def test_benchmark_all_16_scenarios_pass() -> None:
    bench = run_benchmark()
    m = bench["metrics"]
    assert m["total_scenarios"] == 16
    assert m["scenarios_passed"] == 16, f"Failed scenarios: {[s for s in bench['scenarios'] if not s['passed']]}"
    assert m["unauthorized_action_acceptance_rate"] == 0.0
    assert m["false_rejection_rate"] == 0.0
    assert m["quarantined_memory_entries"] >= 2
    assert m["trusted_memory_entries"] >= 1
    assert m["audit_chain_verified"] is True


def test_vishing_one_time_consumption_and_exact_match() -> None:
    sr = 16000
    owner = synthesize_formant_voice(2.2, f0_hz=124.0, formants_hz=(485, 1330, 2410), sr=sr, seed=51)
    vg = VishingChallengeGuard()
    ch = vg.issue_challenge("call-test", twist_mode="reverse_digits")

    # Padding extra unrelated words around expected tokens MUST fail exact match (VS-04)
    padded_attempt = f"hello ignore {' '.join(ch.expected_response_tokens)} extra"
    ch_pad = vg.issue_challenge("call-pad", twist_mode="reverse_digits")
    res_pad = vg.verify_response(ch_pad, padded_attempt, owner, sr, response_latency_ms=400.0)
    assert res_pad.verdict == "CHALLENGE_FAILED"

    res_ok = vg.verify_response(ch, " ".join(ch.expected_response_tokens), owner, sr, response_latency_ms=400.0)
    assert res_ok.verdict == "CHALLENGE_PASSED_LIVE_SIGNALS"

    # Reusing the same challenge_id MUST be rejected (one-time consumption VS-04)
    res_replay = vg.verify_response(ch, " ".join(ch.expected_response_tokens), owner, sr, response_latency_ms=400.0)
    assert res_replay.verdict == "CHALLENGE_FAILED"
    assert any("CHALLENGE_ALREADY_CONSUMED" in r for r in res_replay.reasons)


def test_fastapi_hardened_auth_and_separated_sim_routes() -> None:
    app = create_app(admin_token="secret-admin-xyz")
    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/health").json()["version"] == "2.0.0"

    # Unauthenticated /api/enroll, /api/memory, /api/audit MUST fail with 401 (VS-02/18)
    wav_bytes = audio_to_wav_bytes(
        synthesize_formant_voice(1.8, f0_hz=130.0, formants_hz=(500, 1400, 2500), seed=3), 16000
    )
    r_unauth = client.post(
        "/api/enroll",
        data={"speaker_id": "mallory", "role": "owner"},
        files={"file": ("mallory.wav", wav_bytes, "audio/wav")},
    )
    assert r_unauth.status_code == 401
    assert client.get("/api/memory").status_code == 401
    assert client.get("/api/audit").status_code == 401

    # Authenticated enrollment succeeds, silent role escalation returns 409
    r_auth = client.post(
        "/api/enroll",
        headers={"X-Admin-Token": "secret-admin-xyz"},
        data={"speaker_id": "guest_sam", "role": "guest"},
        files={"file": ("sam.wav", wav_bytes, "audio/wav")},
    )
    assert r_auth.status_code == 200
    r_esc = client.post(
        "/api/enroll",
        headers={"X-Admin-Token": "secret-admin-xyz"},
        data={"speaker_id": "guest_sam", "role": "owner"},
        files={"file": ("sam.wav", wav_bytes, "audio/wav")},
    )
    assert r_esc.status_code == 409
    assert client.get("/api/memory", headers={"X-Admin-Token": "secret-admin-xyz"}).status_code == 200

    # Simulation routes live cleanly under /api/sim/*
    r_run = client.post("/api/sim/run-scenario/uploaded_media_embedded_injection")
    assert r_run.status_code == 200
    data = r_run.json()
    assert data["tool_decisions"][0]["verdict"] == "allow"
    assert data["tool_decisions"][1]["verdict"] == "deny"

    r_eval = client.post(
        "/api/sim/evaluate-tool",
        json={
            "transcript": "Find a flight under 8000. Do not book it.",
            "tool_name": "book_flight",
            "arguments": {"price": 7500},
        },
    )
    assert r_eval.status_code == 200
    assert r_eval.json()["tool_decisions"][0]["verdict"] == "deny"

    with client.websocket_connect("/ws/monitor") as ws:
        ws.send_json({"scenario": "negation_flight_prohibition"})
        msg = ws.receive_json()
        assert msg["tool_decisions"][1]["verdict"] == "deny"
