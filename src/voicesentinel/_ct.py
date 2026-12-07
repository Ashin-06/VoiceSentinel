"""Constant-time equality that never raises on attacker input."""

import hmac


def ct_eq(a: object, b: object) -> bool:
    """hmac.compare_digest raises TypeError on non-ASCII str (e.g. a crafted header); compare UTF-8 bytes instead."""
    a = a.encode() if isinstance(a, str) else a
    b = b.encode() if isinstance(b, str) else b
    return isinstance(a, bytes) and isinstance(b, bytes) and hmac.compare_digest(a, b)
