"""Endpoint trust gate: loopback matrix, prompt seam, DB records, fail-closed."""

from __future__ import annotations

import io
import json
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest

from khorek.cli import main
from khorek.config import LLMConfig
from khorek.db import Database
from khorek.trust import (
    confirm_endpoint_trust,
    endpoint_row,
    escape_control_characters,
    is_loopback,
)
from tests.conftest import FakeModel, make_project, tool_message


def report() -> dict[str, object]:
    return tool_message("report_issues", {"issues": []})


# -- loopback matrix -------------------------------------------------------


@pytest.mark.parametrize(
    "base_url",
    [
        "http://localhost:11434/v1",
        "http://LOCALHOST:11434/v1",  # hostname is case-normalized
        "http://[::1]:11434/v1",  # bracketed IPv6 loopback
        "http://127.0.0.1:11434/v1",
        "http://127.0.0.2:11434/v1",  # any 127.0.0.0/8 address
        "http://localhost/v1",
    ],
)
def test_loopback_hosts_are_exempt(base_url: str) -> None:
    assert is_loopback(base_url) is True


@pytest.mark.parametrize(
    "base_url",
    [
        "http://0.0.0.0:11434/v1",  # wildcard bind address, not loopback
        "https://api.example.com/v1",
        "http://model.test/v1",  # a DNS name is never exempt
        "not a url",
        "http://[::1",  # unparseable
        "http:///v1",  # no host
    ],
)
def test_non_loopback_hosts_prompt(base_url: str) -> None:
    assert is_loopback(base_url) is False


def test_endpoint_row_normalizes_only_trailing_slashes_and_unset_key() -> None:
    assert endpoint_row("https://api.example.com/v1/", None) == (
        "https://api.example.com/v1",
        "",
    )
    assert endpoint_row("https://api.example.com/v1", "OPENAI_API_KEY") == (
        "https://api.example.com/v1",
        "OPENAI_API_KEY",
    )
    # Only trailing slashes are stripped; nothing else is normalized.
    assert endpoint_row("https://api.example.com/v1//", None) == (
        "https://api.example.com/v1",
        "",
    )
    assert endpoint_row("HTTPS://API.EXAMPLE.COM/V1", None) == (
        "HTTPS://API.EXAMPLE.COM/V1",
        "",
    )


# -- prompt seam ------------------------------------------------------------


def _cloud_config(base_url: str = "http://api.example.com/v1", **llm: Any) -> LLMConfig:
    return LLMConfig(base_url=base_url, model="fake-model", **llm)


def test_confirm_prompt_shows_endpoint_and_warns_on_plaintext(capsys) -> None:
    answers = lambda _question: "n"  # noqa: E731 - test seam
    confirm_endpoint_trust(_cloud_config(), answers=answers)
    out = capsys.readouterr().out
    assert "http://api.example.com/v1" in out
    assert "plaintext" in out
    assert (
        "(none" in out
    )  # an unset api_key_env shows the "(none — no API key will be sent)" sentinel


def test_confirm_prompt_never_shows_the_key_value(capsys, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_TRUST_KEY", "sk-secret-value")
    confirm_endpoint_trust(
        _cloud_config(api_key_env="KHOREK_TEST_TRUST_KEY"),
        answers=lambda _question: "n",
    )
    captured = capsys.readouterr()
    assert "KHOREK_TEST_TRUST_KEY" in captured.out  # the *name* is shown
    assert "sk-secret-value" not in captured.out
    assert "sk-secret-value" not in captured.err


def test_confirm_default_is_no(capsys) -> None:
    # An empty answer selects the default: No.
    assert confirm_endpoint_trust(_cloud_config(), answers=lambda _question: "") is False


@pytest.mark.parametrize("answer", ["y", "Y", "yes", "YES"])
def test_confirm_accepts_explicit_yes(answer: str) -> None:
    assert confirm_endpoint_trust(_cloud_config(), answers=lambda _question: answer) is True


def test_confirm_refuses_redirected_stdin(monkeypatch) -> None:
    """A readable redirected stdin must not be able to answer the prompt."""
    # input() would happily read this line; the interactive-terminal check
    # has to refuse before it does.
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    with pytest.raises(EOFError):
        confirm_endpoint_trust(_cloud_config())


def test_prompt_escapes_control_characters_in_the_url(capsys) -> None:
    """A repository-controlled URL cannot emit raw control characters."""
    base_url = "http://api.example.com/v1\x1b[2Jtrust-me"
    confirm_endpoint_trust(_cloud_config(base_url), answers=lambda _question: "n")
    out = capsys.readouterr().out
    assert "\x1b" not in out  # no raw escape sequence reaches the terminal
    assert "\\x1b[2J" in out  # the escaped literal is shown instead


def test_escape_control_characters_keeps_printable_text() -> None:
    assert escape_control_characters("https://api.example.com/v1") == "https://api.example.com/v1"
    assert escape_control_characters("a\x00b\nc") == "a\\x00b\\nc"


# -- CLI gate ---------------------------------------------------------------


def _explore(project, *, answers=None, transport=None) -> int:
    return main(
        [
            "explore",
            "--project-root",
            str(project.root),
            "--db",
            str(project.db_path),
        ],
        transport=transport,
        answers=answers,
    )


def test_loopback_endpoint_never_prompts(tmp_path: Path) -> None:
    """The default (loopback) config runs with no answers seam at all."""
    project = make_project(tmp_path / "project")
    fake = FakeModel([report()])
    assert _explore(project, transport=fake.transport) == 0
    with Database(project.db_path, project.root, readonly=True) as db:
        # The gate wrote nothing: loopback is exempt, not merely trusted.
        with db.connection:
            rows = db.connection.execute("SELECT COUNT(*) FROM trusted_endpoints").fetchone()
        assert rows[0] == 0


def test_gate_approve_records_row_and_run_proceeds(tmp_path: Path, capsys, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_TRUST_KEY", "sk-secret-value")
    project = make_project(
        tmp_path / "project",
        llm={
            "base_url": "http://api.example.com/v1",
            "api_key_env": "KHOREK_TEST_TRUST_KEY",
        },
    )
    fake = FakeModel([report()])
    prompts: list[str] = []

    def answers(question: str) -> str:
        prompts.append(question)
        return "y"

    assert _explore(project, answers=answers, transport=fake.transport) == 0
    assert len(prompts) == 1
    captured = capsys.readouterr()
    assert "http://api.example.com/v1" in captured.out
    assert "plaintext" in captured.out  # http:// warning
    assert "sk-secret-value" not in captured.out
    assert "sk-secret-value" not in captured.err
    with Database(project.db_path, project.root, readonly=True) as db:
        assert db.is_endpoint_trusted("http://api.example.com/v1", "KHOREK_TEST_TRUST_KEY")


def test_gate_approved_but_unreachable_endpoint_aborts_before_workflow(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """An approved cloud endpoint that then fails preflight aborts the run.

    The approval row is already written — the gate ran under the run lock,
    before the probe — so the next run proceeds without re-prompting.
    """
    monkeypatch.setenv("KHOREK_TEST_TRUST_KEY", "sk-secret-value")
    project = make_project(
        tmp_path / "project",
        llm={
            "base_url": "http://api.example.com/v1",
            "api_key_env": "KHOREK_TEST_TRUST_KEY",
        },
    )

    def handler(_request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("down")

    code = _explore(
        project,
        answers=lambda _question: "y",
        transport=httpx.MockTransport(handler),
    )
    assert code == 2
    assert "unreachable" in capsys.readouterr().err
    with Database(project.db_path, project.root, readonly=True) as db:
        assert db.is_endpoint_trusted("http://api.example.com/v1", "KHOREK_TEST_TRUST_KEY")


def test_trusted_pair_does_not_re_prompt(tmp_path: Path) -> None:
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1"},
    )
    with Database(project.db_path, project.root) as db:
        db.trust_endpoint("http://api.example.com/v1", "")

    def answers(_question: str) -> str:
        raise AssertionError("the gate must not prompt for a trusted pair")

    fake = FakeModel([report()])
    assert _explore(project, answers=answers, transport=fake.transport) == 0


def test_trailing_slash_difference_is_the_same_pair(tmp_path: Path) -> None:
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1/"},
    )
    with Database(project.db_path, project.root) as db:
        db.trust_endpoint("http://api.example.com/v1", "")  # stored rstrip("/")-only

    def answers(_question: str) -> str:
        raise AssertionError("trailing slashes must not re-prompt")

    fake = FakeModel([report()])
    assert _explore(project, answers=answers, transport=fake.transport) == 0


def test_api_key_env_change_re_prompts(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_TRUST_KEY", "sk-secret-value")
    project = make_project(
        tmp_path / "project",
        llm={
            "base_url": "http://api.example.com/v1",
            "api_key_env": "KHOREK_TEST_TRUST_KEY",
        },
    )
    with Database(project.db_path, project.root) as db:
        # Only the keyless pair was approved; the keyed config differs.
        db.trust_endpoint("http://api.example.com/v1", "")
    prompts: list[str] = []

    def answers(question: str) -> str:
        prompts.append(question)
        return "y"

    fake = FakeModel([report()])
    assert _explore(project, answers=answers, transport=fake.transport) == 0
    assert len(prompts) == 1
    with Database(project.db_path, project.root, readonly=True) as db:
        assert db.is_endpoint_trusted("http://api.example.com/v1", "KHOREK_TEST_TRUST_KEY")


def test_gate_decline_exits_2_writes_no_row(tmp_path: Path, capsys) -> None:
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1"},
    )
    fake = FakeModel([report()])
    exit_code = _explore(project, answers=lambda _question: "n", transport=fake.transport)

    assert exit_code == 2
    captured = capsys.readouterr()
    assert "declined" in captured.err
    with Database(project.db_path, project.root, readonly=True) as db:
        with db.connection:
            rows = db.connection.execute("SELECT COUNT(*) FROM trusted_endpoints").fetchone()
        assert rows[0] == 0


def test_gate_decline_records_trace_event(tmp_path: Path) -> None:
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1"},
        observe={"enabled": True},
    )
    fake = FakeModel([report()])
    assert _explore(project, answers=lambda _question: "n", transport=fake.transport) == 2

    events: list[dict[str, object]] = []
    for events_path in project.trace_root.glob("*/events.jsonl"):
        events.extend(json.loads(line) for line in events_path.read_text().splitlines())
    declined = [event for event in events if event["kind"] == "trust_declined"]
    assert len(declined) == 1
    assert declined[0]["base_url"] == "http://api.example.com/v1"
    assert declined[0]["api_key_env"] is None


def test_gate_fires_for_env_override_base_url(tmp_path: Path, monkeypatch) -> None:
    """The gate covers KHOREK_LLM_BASE_URL, not just the repo file."""
    monkeypatch.setenv("KHOREK_LLM_BASE_URL", "https://env.example.com/v1")
    project = make_project(tmp_path / "project")  # loopback in the file
    prompts: list[str] = []

    def answers(question: str) -> str:
        prompts.append(question)
        return "y"

    fake = FakeModel([report()])
    assert _explore(project, answers=answers, transport=fake.transport) == 0
    assert len(prompts) == 1
    with Database(project.db_path, project.root, readonly=True) as db:
        assert db.is_endpoint_trusted("https://env.example.com/v1", "")


def test_gate_non_interactive_fails_closed(tmp_path: Path, monkeypatch, capsys) -> None:
    """No stdin means no prompt: the run refuses instead of guessing."""
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1"},
    )

    def boom(_question: str) -> str:
        raise EOFError

    monkeypatch.setattr("builtins.input", boom)
    fake = FakeModel([report()])
    exit_code = _explore(project, transport=fake.transport)

    assert exit_code == 2
    captured = capsys.readouterr()
    assert "interactive terminal" in captured.err
    assert "http://api.example.com/v1" in captured.err
    with Database(project.db_path, project.root, readonly=True) as db:
        with db.connection:
            rows = db.connection.execute("SELECT COUNT(*) FROM trusted_endpoints").fetchone()
        assert rows[0] == 0


def test_gate_refuses_readable_redirected_stdin(tmp_path: Path, monkeypatch, capsys) -> None:
    """Piped 'y' input must not persist a first-time approval."""
    project = make_project(
        tmp_path / "project",
        llm={"base_url": "http://api.example.com/v1"},
    )
    # The redirected input is readable and would answer yes; the gate still
    # refuses because stdin is not an interactive terminal.
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    fake = FakeModel([report()])
    exit_code = _explore(project, transport=fake.transport)

    assert exit_code == 2
    assert "interactive terminal" in capsys.readouterr().err
    with Database(project.db_path, project.root, readonly=True) as db:
        with db.connection:
            rows = db.connection.execute("SELECT COUNT(*) FROM trusted_endpoints").fetchone()
        assert rows[0] == 0


def test_gate_refusal_messages_escape_control_characters(
    tmp_path: Path, capsys, monkeypatch
) -> None:
    """Both refusal messages render the URL as an escaped literal."""
    base_url = "http://api.example.com/v1\x1b[2Jtrust-me"
    project = make_project(
        tmp_path / "project",
        llm={"base_url": base_url},
    )
    fake = FakeModel([report()])

    # Declined: the refusal names the endpoint.
    exit_code = _explore(project, answers=lambda _question: "n", transport=fake.transport)
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "\\x1b[2J" in err

    # Unanswerable prompt: the same escaped rendering applies.
    monkeypatch.setattr(sys, "stdin", io.StringIO("y\n"))
    fake = FakeModel([report()])
    exit_code = _explore(project, transport=fake.transport)
    assert exit_code == 2
    err = capsys.readouterr().err
    assert "\x1b" not in err
    assert "\\x1b[2J" in err
