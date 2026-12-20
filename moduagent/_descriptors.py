"""Pure normalization rules shared by composition and the execution runtime."""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Mapping
from enum import Enum
from typing import Any
from urllib.parse import parse_qsl, urlencode, urlsplit, urlunsplit


def engine_configuration_fingerprint(configuration: Mapping[str, Any]) -> str:
    """Use one projection both when composing an agent and checking for drift."""
    return fingerprint(redact_sensitive(configuration))


def fingerprint(value: Any) -> str:
    encoded = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    ).encode("utf-8")
    return f"sha256:{hashlib.sha256(encoded).hexdigest()}"


def qualified_type_name(value: Any) -> str:
    cls = value if isinstance(value, type) else type(value)
    return f"{cls.__module__}.{cls.__qualname__}"


_SENSITIVE_KEYS = frozenset(
    {
        "api_key",
        "apikey",
        "access_token",
        "auth_token",
        "authorization",
        "bearer",
        "bearer_token",
        "client_secret",
        "cookie",
        "credential",
        "credentials",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "set_cookie",
        "token",
    }
)
_SENSITIVE_SUFFIXES = (
    "_api_key",
    "_authorization",
    "_credential",
    "_credentials",
    "_password",
    "_private_key",
    "_refresh_token",
    "_secret",
    "_token",
)
_HEADER_CONTAINER_KEYS = frozenset({"header", "headers", "http_headers"})


def redact_sensitive(value: Any, *, key: str = "") -> Any:
    normalized_key = _normalize_key(key)
    if _is_sensitive_key(normalized_key):
        return "[REDACTED]"
    if isinstance(value, Mapping):
        if normalized_key in _HEADER_CONTAINER_KEYS:
            return {str(item_key): "[REDACTED]" for item_key in value}
        return {
            str(item_key): redact_sensitive(item, key=str(item_key))
            for item_key, item in value.items()
        }
    if isinstance(value, (list, tuple, set, frozenset)):
        return [redact_sensitive(item) for item in value]
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, str):
        return _redact_url_credentials(value)
    if value is None or isinstance(value, (int, float, bool)):
        return value
    return f"<{qualified_type_name(value)}>"


def _normalize_key(value: str) -> str:
    text = re.sub(r"(?<!^)(?=[A-Z])", "_", str(value).strip())
    return text.lower().replace("-", "_").replace(" ", "_")


def _is_sensitive_key(normalized_key: str) -> bool:
    return normalized_key in _SENSITIVE_KEYS or normalized_key.endswith(
        _SENSITIVE_SUFFIXES
    )


def _redact_url_credentials(value: str) -> str:
    """Remove URL userinfo and credential-like query parameters."""

    if "://" not in value:
        return value
    try:
        parsed = urlsplit(value)
    except ValueError:
        return value
    if not parsed.scheme or not parsed.netloc:
        return value
    host = parsed.hostname or ""
    if ":" in host and not host.startswith("["):
        host = f"[{host}]"
    port = f":{parsed.port}" if parsed.port is not None else ""
    netloc = f"{host}{port}"
    if parsed.username is not None or parsed.password is not None:
        netloc = f"[REDACTED]@{netloc}"
    query = urlencode(
        [
            (
                query_key,
                (
                    "[REDACTED]"
                    if _is_sensitive_key(_normalize_key(query_key))
                    else query_value
                ),
            )
            for query_key, query_value in parse_qsl(
                parsed.query,
                keep_blank_values=True,
            )
        ],
        doseq=True,
    )
    return urlunsplit((parsed.scheme, netloc, parsed.path, query, parsed.fragment))
