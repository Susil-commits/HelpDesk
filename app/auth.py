"""Signed per-employee session tokens using HMAC-SHA256."""

import base64
import hashlib
import hmac
import json
import secrets
import time

from app.config import get_settings

_EPHEMERAL_DEV_SECRET = secrets.token_urlsafe(32)


def _get_signing_key() -> bytes:
    """Return configured SESSION_SIGNING_SECRET or an ephemeral per-process dev key."""
    secret = get_settings().session_signing_secret.strip()
    return (secret or _EPHEMERAL_DEV_SECRET).encode("utf-8")


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(token_part: str) -> bytes:
    padding = "=" * (-len(token_part) % 4)
    return base64.urlsafe_b64decode(token_part + padding)


def issue_session_token(employee_id: str, ttl_seconds: int = 3600) -> str:
    """Issue a signed HMAC-SHA256 session token bound to employee_id."""
    emp = (employee_id or "").strip().upper()
    if not emp:
        raise ValueError("employee_id is required to issue a session token.")

    now = int(time.time())
    payload = {"sub": emp, "iat": now, "exp": now + max(1, ttl_seconds)}
    payload_b64 = _b64url_encode(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
    sig = hmac.new(_get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    return f"{payload_b64}.{_b64url_encode(sig)}"


def verify_session_token(token: str) -> str:
    """Verify signature and expiry on a session token and return the bound employee_id."""
    if not token or "." not in token:
        raise ValueError("Malformed session token.")
    payload_b64, sig_b64 = token.split(".", 1)
    expected_sig = hmac.new(_get_signing_key(), payload_b64.encode("ascii"), hashlib.sha256).digest()
    try:
        actual_sig = _b64url_decode(sig_b64)
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except Exception as exc:
        raise ValueError("Invalid session token encoding.") from exc

    if not hmac.compare_digest(actual_sig, expected_sig):
        raise ValueError("Invalid session token signature.")
    if int(payload.get("exp", 0)) < int(time.time()):
        raise ValueError("Session token has expired.")

    sub = str(payload.get("sub", "")).strip().upper()
    if not sub:
        raise ValueError("Session token is missing subject employee_id.")
    return sub
