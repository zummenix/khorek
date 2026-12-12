"""API-key redaction shared by the LLM client and the verification runner.

Model replies, HTTP error bodies, tool arguments, and verification output can
all reflect the resolved API key back at us.  Every place that stores or
prints such data passes it through these helpers first.

Two encodings matter:

* a literal key appearing verbatim in the text;
* the same key inside a JSON document, where escapes (``\\uXXXX``, ``\\"``,
  ``\\\\``) change its representation, so a literal replacement misses it.
  JSON string values are therefore decoded before the replacement runs.

The structure walks are depth-bounded (:data:`MAX_REDACT_DEPTH`): a
pathologically deep document raises :class:`RedactionTooDeep` — which callers
turn into an omitted diagnostic or a sanitized agent error — instead of a
``RecursionError`` that would bypass the fixer's rollback.
"""

from __future__ import annotations

import json
import re
from typing import Any

REDACTED = "[REDACTED]"

# Depth bound for the redaction walks.  Generous for real payloads (terminal
# schemas and tool arguments nest only a few levels) and far below the
# interpreter's recursion limit, so a deep document fails closed instead of
# crashing the run.
MAX_REDACT_DEPTH = 64


class RedactionTooDeep(Exception):
    """A value exceeded the redaction depth bound and was not redacted.

    The exception deliberately carries no part of the value: a caller that
    prints it must not leak what it could not redact.
    """


def redact_text(text: str, api_key: str | None) -> str:
    """Remove *api_key* from *text* by literal replacement."""
    if not api_key:
        return text
    return text.replace(api_key, REDACTED)


def redact_json_text(text: str, api_key: str | None) -> str:
    """Remove *api_key* from *text*, decoding JSON string values first.

    When *text* looks like a JSON document (an object, an array, or a quoted
    string), every string literal whose decoded value carries the key is
    replaced in place; the rest of the document — whitespace, key order,
    duplicate members, escape style — is preserved byte for byte.  A literal
    replacement pass follows, so a key sitting outside any string literal of
    a malformed document is removed too.  Text that is not JSON-shaped gets
    the literal replacement only, unchanged when it carries no key.
    """
    if not api_key:
        return text
    if text.lstrip()[:1] not in ("{", "[", '"'):
        return redact_text(text, api_key)

    def _replace(match: re.Match[str]) -> str:
        token = match.group(0)
        try:
            decoded = json.loads(token)
        except ValueError:
            # Not a decodable string literal (e.g. an invalid escape): leave
            # it to the literal pass below.
            return token
        if api_key in decoded:
            return json.dumps(redact_text(decoded, api_key), ensure_ascii=False)
        return token

    return redact_text(_JSON_STRING.sub(_replace, text), api_key)


def redact_json(value: Any, api_key: str | None) -> Any:
    """Remove *api_key* from every string in a JSON-ish Python value.

    Raises :class:`RedactionTooDeep` when the value is too deeply nested to
    walk within :data:`MAX_REDACT_DEPTH`; the exception carries no part of
    *value*.
    """
    return _redact_json(value, api_key, 0)


def contains_secret(value: Any, api_key: str | None) -> bool:
    """True when any string inside *value* contains *api_key*.

    Raises :class:`RedactionTooDeep` under the same depth bound as
    :func:`redact_json`; callers that must decide whether to run a tool treat
    that as "cannot prove clean" and fail closed.
    """
    return _contains_secret(value, api_key, 0)


def _contains_secret(value: Any, api_key: str | None, depth: int) -> bool:
    if not api_key:
        return False
    if isinstance(value, str):
        return api_key in value
    if depth >= MAX_REDACT_DEPTH:
        raise RedactionTooDeep("value exceeds the redaction depth bound")
    if isinstance(value, list):
        return any(_contains_secret(item, api_key, depth + 1) for item in value)
    if isinstance(value, dict):
        return any(
            _contains_secret(item, api_key, depth + 1) or _contains_secret(key, api_key, depth + 1)
            for key, item in value.items()
        )
    return False


def _redact_json(value: Any, api_key: str | None, depth: int) -> Any:
    if isinstance(value, str):
        return redact_json_text(value, api_key)
    if depth >= MAX_REDACT_DEPTH:
        raise RedactionTooDeep("value exceeds the redaction depth bound")
    if isinstance(value, list):
        return [_redact_json(item, api_key, depth + 1) for item in value]
    if isinstance(value, dict):
        return {
            redact_json_text(key, api_key) if isinstance(key, str) else key: _redact_json(
                item, api_key, depth + 1
            )
            for key, item in value.items()
        }
    return value


# One JSON string literal: a quote, backslash escapes included.  Matching is
# iterative, so redacting a document cannot recurse into deep nesting.
_JSON_STRING = re.compile(r'"(?:[^"\\]|\\.)*"')


__all__ = [
    "MAX_REDACT_DEPTH",
    "REDACTED",
    "RedactionTooDeep",
    "contains_secret",
    "redact_json",
    "redact_json_text",
    "redact_text",
]
