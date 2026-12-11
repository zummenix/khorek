"""Endpoint trust gate.

The repo's own ``khorek.toml`` decides where credentials go and where model
output lands, so before khorek talks to a non-loopback endpoint the user
approves the ``(base_url, api_key_env)`` pair once per project.  The approval
is recorded in the project database (``trusted_endpoints``); any change to
either field re-prompts.  Loopback endpoints (``localhost`` or a literal
loopback IP) are exempt — no DNS resolution is ever performed.
"""

from __future__ import annotations

import ipaddress
import sys
from urllib.parse import urlsplit

from khorek.config import LLMConfig
from khorek.init import Answers, ask, default_answers


def is_loopback(base_url: str) -> bool:
    """True when *base_url* names a loopback host, without DNS resolution.

    ``localhost`` (any case, bracketed or not) and literal loopback IPs
    (``127.0.0.0/8``, ``::1``) are exempt.  ``0.0.0.0`` is not, and anything
    unparseable is not — the caller prompts in every one of those cases.
    """
    try:
        hostname = urlsplit(base_url).hostname
    except ValueError:
        return False
    if not hostname:
        return False
    if hostname == "localhost":
        return True
    try:
        address = ipaddress.ip_address(hostname)
    except ValueError:
        return False
    return address.is_loopback


def endpoint_row(base_url: str, api_key_env: str | None) -> tuple[str, str]:
    """Normalize the trust pair for storage and lookup.

    *base_url* is stored with trailing slashes stripped only (no other
    normalization); *api_key_env* becomes ``''`` when unset (never NULL —
    SQLite treats NULL primary keys as distinct).
    """
    return base_url.rstrip("/"), api_key_env or ""


def escape_control_characters(text: str) -> str:
    """Render *text* for the terminal as an escaped literal.

    A repository-controlled value (such as ``base_url``) can carry control
    characters that obscure or spoof the prompt; every non-printable
    character is shown as an escape sequence instead of being emitted raw.
    """
    rendered: list[str] = []
    for char in text:
        if char.isprintable():
            rendered.append(char)
        else:
            rendered.append(char.encode("unicode_escape").decode("ascii"))
    return "".join(rendered)


def confirm_endpoint_trust(llm: LLMConfig, *, answers: Answers | None = None) -> bool:
    """Ask the user whether to trust the configured endpoint; default No.

    Shows *base_url* as an escaped literal (control characters can never
    reach the terminal) and the *api_key_env* name (never the key value),
    with an explicit plaintext warning when the scheme is ``http://``.
    Returns True only for an explicit yes.  Raises :class:`EOFError` when
    no *answers* seam was injected and stdin is not an interactive
    terminal — a redirected or piped stdin must not be able to persist a
    first-time approval; other answers-seam failures propagate so the caller
    decides how to fail closed.
    """
    provider: Answers = answers if answers is not None else default_answers
    if answers is None and not _stdin_is_interactive():
        raise EOFError("stdin is not an interactive terminal")
    print("khorek: the model endpoint is not a loopback address and has not")
    print("been trusted for this project yet:")
    print(f"  base_url: {escape_control_characters(llm.base_url)}")
    key_env = llm.api_key_env
    print(f"  api_key_env: {key_env if key_env else '(none — no API key will be sent)'}")
    try:
        scheme = urlsplit(llm.base_url).scheme
    except ValueError:
        scheme = ""
    if scheme == "http":
        print("  WARNING: the scheme is http:// — the API key and all model")
        print("  traffic will travel in plaintext.")
    answer = ask(
        "Trust this endpoint for this project? [y/N]:",
        answers=provider,
        default="n",
    )
    return answer.strip().lower() in ("y", "yes")


def _stdin_is_interactive() -> bool:
    """True when stdin is a terminal that can answer a prompt.

    ``input()`` happily reads redirected or piped stdin, so an
    interactive-terminal check is what makes the prompts fail closed.
    """
    try:
        return sys.stdin is not None and sys.stdin.isatty()
    except (ValueError, OSError):
        # A closed or otherwise unusable stdin cannot be interactive.
        return False


__all__ = [
    "confirm_endpoint_trust",
    "endpoint_row",
    "escape_control_characters",
    "is_loopback",
]
