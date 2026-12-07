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


def test_failed_auth_is_rate_limited_per_ip():
    client = TestClient(create_app(admin_token="good-token"), raise_server_exceptions=False)
    codes = [client.post("/api/vishing/challenge", headers={"X-Admin-Token": f"bad-{i}"}).status_code for i in range(31)]
    assert codes[:30] == [401] * 30 and codes[30] == 429, codes
    assert client.post("/api/vishing/challenge", headers={"X-Admin-Token": "good-token"}).status_code not in (401, 429)


def test_metrics_requires_auth_and_counts_requests_with_request_id():
    client = TestClient(create_app(admin_token="good-token"))
    hdr = {"X-Admin-Token": "good-token"}
    assert client.get("/metrics").status_code == 401
    r = client.get("/health", headers={"X-Request-ID": "abc-123"})
    assert r.headers["X-Request-ID"] == "abc-123"
    assert len(client.get("/health", headers={"X-Request-ID": "bad id\n"}).headers["X-Request-ID"]) == 32
    body = client.get("/metrics", headers=hdr).text
    assert 'path="/health",status="200"} 2' in body and "_http_request_duration_seconds_total" in body
