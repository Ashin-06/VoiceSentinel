from fastapi.testclient import TestClient

from voicesentinel._ct import ct_eq
from voicesentinel.api import create_app


def test_ct_eq_handles_non_ascii_and_non_str():
    assert ct_eq("abc", "abc") and not ct_eq("abc", "abd")
    assert not ct_eq("é", "abc") and ct_eq("é", "é")
    assert not ct_eq(None, "abc") and ct_eq(b"x", "x")


def test_non_ascii_token_header_is_401_not_500():
    client = TestClient(create_app(admin_token="good-token"), raise_server_exceptions=False)
    r = client.post("/api/vishing/challenge", headers={"X-Admin-Token": "évil".encode("latin-1")})
    assert r.status_code == 401, r.text
