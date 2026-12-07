import numpy as np
import pytest
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from voicesentinel.api import create_app


def _wav_bytes() -> bytes:
    import io

    import soundfile as sf

    buf = io.BytesIO()
    sf.write(buf, (0.1 * np.sin(np.arange(16000) / 5)).astype("float32"), 16000, format="WAV")
    return buf.getvalue()


def test_uploads_cannot_claim_a_live_channel_without_attestation():
    client = TestClient(create_app(admin_token="t"))
    r = client.post(
        "/api/analyze",
        headers={"X-Admin-Token": "t"},
        files={"file": ("a.wav", _wav_bytes(), "audio/wav")},
        data={"source_channel": "direct_mic"},
    )
    assert r.status_code == 403 and "CHANNEL_NOT_ATTESTED" in r.text


def test_websocket_ticket_is_single_use_and_query_token_is_rejected():
    client = TestClient(create_app(admin_token="t"))
    ticket = client.post("/api/ws-ticket", headers={"X-Admin-Token": "t"}).json()["ticket"]
    with client.websocket_connect(f"/ws/monitor?ticket={ticket}") as ws:
        ws.send_json({"action": "health"})
        assert ws.receive_json()
    for url in (f"/ws/monitor?ticket={ticket}", "/ws/monitor?token=t"):
        with pytest.raises(WebSocketDisconnect), client.websocket_connect(url) as ws:
            ws.receive_json()


def test_plan_firewall_counts_string_amounts_and_blocks_unresolved_ones():
    from voicesentinel.policy.plan_firewall import _parse_amount

    assert _parse_amount("5,000.50") == 5000.5 and _parse_amount(3) == 3.0
    for bad in ("five thousand", float("nan"), -10, True, None, 0):
        assert _parse_amount(bad) is None
