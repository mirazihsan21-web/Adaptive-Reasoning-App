"""Shared bearer-token helpers for the API and Streamlit client."""

from __future__ import annotations

from ipaddress import ip_address
from secrets import compare_digest


def build_auth_headers(api_token: str | None) -> dict[str, str]:
    """Build an Authorization header when a token has been configured."""
    token = (api_token or "").strip()
    return {"Authorization": f"Bearer {token}"} if token else {}


def bearer_token_is_valid(
    configured_token: str | None,
    authorization_header: str | None,
) -> bool:
    """Validate a Bearer header, or allow the request when auth is disabled."""
    expected = (configured_token or "").strip()
    if not expected:
        return True

    if not authorization_header:
        return False

    scheme, separator, supplied = authorization_header.partition(" ")
    supplied = supplied.strip()
    if not separator or scheme.lower() != "bearer" or not supplied:
        return False

    return compare_digest(
        supplied.encode("utf-8"),
        expected.encode("utf-8"),
    )


def host_is_loopback(host: str | None) -> bool:
    """Return whether a request peer is a numeric loopback address."""
    if not host:
        return False
    try:
        return ip_address(host).is_loopback
    except ValueError:
        return False
