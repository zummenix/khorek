"""Deterministic verification and fixup command runner.

Pass/fail is never model-decided: the configured commands run in order in the
project root and the exit code decides.  The run stops at the first failure and
the captured output tail is handed to the fixer on the next round.

Commands come from the config (``[[verify]]`` and ``[[fixup]]``) only; the model
can never choose or alter them.
"""

from __future__ import annotations

import os
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

from khorek.config import CommandSpec
from khorek.redact import redact_json_text

FAILURE_OUTPUT_TAIL_CHARS = 4000


@dataclass(frozen=True)
class Failure:
    """One failed verification or fixup command."""

    cmd: str
    exit_code: int | None
    output_tail: str
    timed_out: bool = False


@dataclass(frozen=True)
class VerifyResult:
    """Outcome of running the configured commands in order."""

    passed: bool
    failures: tuple[Failure, ...] = ()

    @property
    def failure(self) -> Failure | None:
        """The first (and only) failure, if the run failed."""
        return self.failures[0] if self.failures else None


def output_tail(text: str, limit: int = FAILURE_OUTPUT_TAIL_CHARS) -> str:
    """Keep roughly the last *limit* characters of *text*, trimmed."""
    if len(text) <= limit:
        return text.strip()
    return text[-limit:].lstrip("\n").strip()


def run_commands(
    project_root: Path,
    commands: Sequence[CommandSpec],
    *,
    api_key_env: str | None = None,
    api_key: str | None = None,
) -> VerifyResult:
    """Run *commands* in order, stopping at the first failure.

    The environment variable named by *api_key_env* (the configured
    credential source) is removed from every command's environment unless
    that command sets ``keep_api_key_env = true``.  ``api_key`` (the
    resolved key value) is redacted from failure and timeout output before
    the tail is taken, so a command that echoes the key cannot leak it into
    the fixer prompt, the console, or the issue's saved error.
    ``api_key_env=None`` (no key configured) changes nothing.
    """
    for command in commands:
        env: dict[str, str] | None = None
        if api_key_env is not None and not command.keep_api_key_env:
            env = {key: value for key, value in os.environ.items() if key != api_key_env}
        try:
            completed = subprocess.run(
                command.cmd,
                shell=True,
                cwd=project_root,
                capture_output=True,
                text=True,
                timeout=command.timeout,
                env=env,
            )
        except subprocess.TimeoutExpired as exc:
            partial = _redact_key(_combine(exc.stdout, exc.stderr), api_key)
            note = f"command timed out after {command.timeout:g}s"
            tail = output_tail(f"{partial}\n{note}" if partial else note)
            return VerifyResult(
                passed=False,
                failures=(
                    Failure(cmd=command.cmd, exit_code=None, output_tail=tail, timed_out=True),
                ),
            )
        except OSError as exc:
            note = f"command could not be started: {exc}"
            return VerifyResult(
                passed=False,
                failures=(Failure(cmd=command.cmd, exit_code=None, output_tail=note),),
            )

        if completed.returncode != 0:
            combined = _redact_key(_combine(completed.stdout, completed.stderr), api_key)
            tail = output_tail(combined)
            return VerifyResult(
                passed=False,
                failures=(
                    Failure(
                        cmd=command.cmd,
                        exit_code=completed.returncode,
                        output_tail=tail,
                    ),
                ),
            )
    return VerifyResult(passed=True)


def _redact_key(text: str, api_key: str | None) -> str:
    """Remove the resolved API key from command output before it is tailed.

    Output may be a JSON error log where escaping changes the key's
    representation, so the redaction decodes JSON string values too.
    """
    return redact_json_text(text, api_key)


def _combine(stdout: str | bytes | None, stderr: str | bytes | None) -> str:
    parts: list[str] = []
    for stream in (stdout, stderr):
        if stream is None:
            continue
        if isinstance(stream, bytes):
            parts.append(stream.decode("utf-8", errors="replace"))
        else:
            parts.append(stream)
    return "".join(parts)


__all__ = [
    "FAILURE_OUTPUT_TAIL_CHARS",
    "Failure",
    "VerifyResult",
    "output_tail",
    "run_commands",
]
