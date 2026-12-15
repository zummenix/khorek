"""Verification runner: exit codes, first-failure stop, tails, timeouts."""

from __future__ import annotations

import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import pytest

from khorek.config import VerifyCommand
from khorek.verify import FAILURE_OUTPUT_TAIL_CHARS, output_tail, run_commands


def python(code: str) -> str:
    return f"{shlex.quote(sys.executable)} -c {shlex.quote(code)}"


def command(cmd: str, timeout: float = 10.0, *, keep_api_key_env: bool = False) -> VerifyCommand:
    return VerifyCommand(cmd=cmd, timeout=timeout, keep_api_key_env=keep_api_key_env)


def test_all_commands_pass(tmp_path: Path) -> None:
    result = run_commands(tmp_path, [command("true"), command("true")])
    assert result.passed is True
    assert result.failures == ()
    assert result.failure is None


def test_first_failure_stops_the_run(tmp_path: Path) -> None:
    marker = tmp_path / "second-ran"
    second = python(f"from pathlib import Path; Path({str(marker)!r}).write_text('ran')")
    result = run_commands(tmp_path, [command("false"), command(second)])

    assert result.passed is False
    assert len(result.failures) == 1
    failure = result.failures[0]
    assert failure.cmd == "false"
    assert failure.exit_code == 1
    assert failure.timed_out is False
    assert not marker.exists()


def test_output_tail_keeps_the_last_characters(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('a' * 6000); sys.stderr.write('END-MARK'); sys.exit(3)"
    result = run_commands(tmp_path, [command(python(code))])

    assert result.passed is False
    failure = result.failures[0]
    assert failure.exit_code == 3
    assert failure.output_tail.endswith("END-MARK")
    assert len(failure.output_tail) <= FAILURE_OUTPUT_TAIL_CHARS


def test_timeout_is_a_failure_without_an_exit_code(tmp_path: Path) -> None:
    result = run_commands(tmp_path, [command(python("import time; time.sleep(5)"), timeout=0.05)])

    assert result.passed is False
    failure = result.failures[0]
    assert failure.exit_code is None
    assert failure.timed_out is True
    assert "timed out" in failure.output_tail


def _endless_writer(marker: Path) -> str:
    return (
        "import time\n"
        "from pathlib import Path\n"
        f"target = Path({str(marker)!r})\n"
        "while True:\n"
        "    with target.open('a') as handle:\n"
        "        handle.write('tick\\n')\n"
        "    time.sleep(0.05)\n"
    )


def _timed_out_writer(tmp_path: Path, background: bool) -> None:
    """Run a timed-out command whose grandchild writer keeps the pipes open.

    ``background`` puts the launcher itself in the background, so the shell
    exits immediately (and is a zombie by the timeout) while the writer
    stays alive and still holds the pipes.
    """
    marker = tmp_path / "writer.log"
    writer = _endless_writer(marker)
    launcher = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {writer!r}])\n"
        "time.sleep(60)\n"
    )
    cmd = python(launcher)
    if background:
        cmd += " &"
    result = run_commands(tmp_path, [command(cmd, timeout=1.5)])

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert failure.timed_out is True

    # The writer was alive and writing before the kill; once the timeout
    # returns it must be gone for good — its marker stops growing.
    assert marker.exists()
    size_at_return = marker.stat().st_size
    time.sleep(0.5)
    assert marker.stat().st_size == size_at_return


def test_timeout_kills_the_whole_process_group(tmp_path: Path) -> None:
    """A timed-out command must not leave its child processes running.

    ``shell=True`` runs the command through a shell, so the real work runs
    as a grandchild.  Killing only the shell would leave a mutating fixup
    running after the run returned, able to overwrite restored files or race
    the next fixer round.
    """
    _timed_out_writer(tmp_path, background=False)


def test_timeout_kills_the_group_after_the_shell_exits(tmp_path: Path) -> None:
    """The shell may exit before the timeout while its children hold the pipes.

    The shell is then a zombie: looking up its process group with ``getpgid``
    fails on some platforms, so the group id must come from the pid directly.
    """
    _timed_out_writer(tmp_path, background=True)


def test_keyboard_interrupt_kills_the_whole_process_group_and_reraises(
    tmp_path: Path, monkeypatch
) -> None:
    """Ctrl-C must stop the command's whole group before propagating.

    The command runs in its own session, so the terminal's SIGINT does not
    reach it.  If ``KeyboardInterrupt`` escaped without killing the group, a
    mutating fixup could keep writing after khorek exits.
    """
    marker = tmp_path / "writer.log"
    writer = _endless_writer(marker)
    launcher = (
        "import subprocess, sys, time\n"
        f"subprocess.Popen([sys.executable, '-c', {writer!r}])\n"
        "time.sleep(60)\n"
    )
    real_popen = subprocess.Popen
    started: list[subprocess.Popen[Any]] = []
    interrupted = False

    class InterruptingPopen:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            self.process = real_popen(*args, **kwargs)
            self.pid = self.process.pid
            started.append(self.process)

        def communicate(self, timeout: float | None = None) -> tuple[Any, Any]:
            nonlocal interrupted
            if not interrupted:
                interrupted = True
                deadline = time.monotonic() + 5
                while not marker.exists() and time.monotonic() < deadline:
                    time.sleep(0.02)
                assert marker.exists()
                raise KeyboardInterrupt
            return self.process.communicate(timeout=timeout)

        def kill(self) -> None:
            self.process.kill()

    monkeypatch.setattr(subprocess, "Popen", InterruptingPopen)
    try:
        with pytest.raises(KeyboardInterrupt):
            run_commands(tmp_path, [command(python(launcher), timeout=30)])

        size_at_return = marker.stat().st_size
        time.sleep(0.5)
        assert marker.stat().st_size == size_at_return
    finally:
        # Never leak the writer if the assertion or the interrupt path fails.
        for process in started:
            if process.poll() is None:
                try:
                    os.killpg(process.pid, signal.SIGKILL)
                except OSError:
                    pass
                process.wait()


def test_unstartable_command_is_reported_cleanly(tmp_path: Path) -> None:
    missing = tmp_path / "missing"
    result = run_commands(missing, [command("true")])

    assert result.passed is False
    failure = result.failures[0]
    assert failure.exit_code is None
    assert "could not be started" in failure.output_tail


def test_output_tail_short_text_is_stripped_and_long_text_is_cut() -> None:
    assert output_tail("  hello  ") == "hello"
    long_text = "x" * (FAILURE_OUTPUT_TAIL_CHARS + 100)
    tail = output_tail(long_text)
    assert len(tail) == FAILURE_OUTPUT_TAIL_CHARS
    assert tail == long_text[-FAILURE_OUTPUT_TAIL_CHARS:]


# -- credential environment stripping -------------------------------------


def _env_probe(tmp_path: Path, marker: Path, var: str) -> str:
    """A command that writes the value of *var* (or '') to *marker*."""
    return python(
        "import os; from pathlib import Path; "
        f"Path({str(marker)!r}).write_text(os.environ.get({var!r}, ''))"
    )


def test_api_key_env_is_stripped_from_command_environment(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_VERIFY_KEY", "sk-secret")
    marker = tmp_path / "seen.txt"
    result = run_commands(
        tmp_path,
        [command(_env_probe(tmp_path, marker, "KHOREK_TEST_VERIFY_KEY"))],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
    )

    assert result.passed is True
    assert marker.read_text() == ""


def test_keep_api_key_env_opt_in_keeps_the_credential(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_VERIFY_KEY", "sk-secret")
    marker = tmp_path / "seen.txt"
    result = run_commands(
        tmp_path,
        [
            command(
                _env_probe(tmp_path, marker, "KHOREK_TEST_VERIFY_KEY"),
                keep_api_key_env=True,
            )
        ],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
        api_key="sk-secret",
    )

    assert result.passed is True
    assert marker.read_text() == "sk-secret"


def test_stripping_is_per_command(tmp_path: Path, monkeypatch) -> None:
    """Only the command that opts in keeps the key; the default stays stripped."""
    monkeypatch.setenv("KHOREK_TEST_VERIFY_KEY", "sk-secret")
    stripped_marker = tmp_path / "stripped.txt"
    kept_marker = tmp_path / "kept.txt"
    result = run_commands(
        tmp_path,
        [
            command(_env_probe(tmp_path, stripped_marker, "KHOREK_TEST_VERIFY_KEY")),
            command(
                _env_probe(tmp_path, kept_marker, "KHOREK_TEST_VERIFY_KEY"),
                keep_api_key_env=True,
            ),
        ],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
        api_key="sk-secret",
    )

    assert result.passed is True
    assert stripped_marker.read_text() == ""
    assert kept_marker.read_text() == "sk-secret"


def test_no_api_key_env_configured_changes_nothing(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("KHOREK_TEST_VERIFY_KEY", "sk-secret")
    marker = tmp_path / "seen.txt"
    result = run_commands(
        tmp_path,
        [command(_env_probe(tmp_path, marker, "KHOREK_TEST_VERIFY_KEY"))],
        api_key_env=None,
    )

    assert result.passed is True
    assert marker.read_text() == "sk-secret"


# -- credential redaction from command output -------------------------------


def test_failure_output_is_redacted_before_the_tail(tmp_path: Path) -> None:
    """A command that echoes the key and fails must not leak it into the tail."""
    code = "import sys; sys.stdout.write('echo: sk-secret\\n'); sys.exit(1)"
    result = run_commands(
        tmp_path,
        [command(python(code))],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
        api_key="sk-secret",
    )

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert "[REDACTED]" in failure.output_tail
    assert "sk-secret" not in failure.output_tail


def test_timeout_output_is_redacted_before_the_tail(tmp_path: Path, monkeypatch) -> None:
    """A command that echoes the key and times out must not leak it either.

    The subprocess is stubbed: a real short-timeout run is flaky on a loaded
    runner (the child may not start and flush its output before the
    deadline).  The real-subprocess timeout path stays covered by
    ``test_timeout_is_a_failure_without_an_exit_code`` and
    ``test_timeout_kills_the_whole_process_group``.
    """
    monkeypatch.setenv("KHOREK_TEST_VERIFY_KEY", "sk-secret")

    class StubPopen:
        """A process that only ever times out, echoing the key first."""

        # Beyond any real pid on a supported platform, so the post-timeout
        # process-group kill finds nothing to signal.
        pid = 2**31 - 1

        def __init__(self, *_args: object, **_kwargs: object) -> None:
            pass

        def communicate(self, timeout: float | None = None) -> tuple[None, None]:
            raise subprocess.TimeoutExpired(
                cmd="stubbed-command",
                timeout=0.05 if timeout is None else timeout,
                output=b"echo: sk-secret\n",
                stderr=None,
            )

        def kill(self) -> None:
            pass

    monkeypatch.setattr(subprocess, "Popen", StubPopen)
    result = run_commands(
        tmp_path,
        [command(python("import time; time.sleep(5)"), timeout=0.05)],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
        api_key="sk-secret",
    )

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert failure.timed_out is True
    assert "[REDACTED]" in failure.output_tail
    assert "sk-secret" not in failure.output_tail


def test_undecodable_output_with_a_nonzero_exit_is_a_normal_failure(tmp_path: Path) -> None:
    """Invalid bytes must not escape as ``UnicodeDecodeError`` on the failure path.

    A command that emits undecodable output and exits nonzero has to produce
    the regular command failure (exit code plus output tail), so the workflow
    records the failed attempt and rolls it back instead of crashing with the
    command's mutations left on disk.  The runner decodes with replacement, so
    the invalid byte becomes a replacement character in the tail.
    """
    payload = b"bad: \xff\n"
    code = (
        f"import sys; sys.stdout.buffer.write({payload!r}); sys.stdout.buffer.flush(); sys.exit(3)"
    )
    result = run_commands(tmp_path, [command(python(code))])

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert failure.exit_code == 3
    assert failure.timed_out is False
    assert "bad:" in failure.output_tail


def test_timeout_with_undecodable_output_still_returns_the_timeout_failure(
    tmp_path: Path,
) -> None:
    """Invalid bytes during a timed-out run must not escape the cleanup drain.

    The command writes undecodable output, then hangs; the timeout kills its
    process group and drains the pipes.  Decoding uses replacement, so the
    run returns the timeout failure instead of raising ``UnicodeDecodeError``
    from the cleanup.
    """
    payload = b"bad: \xff\n"
    code = (
        f"import sys, time; sys.stdout.buffer.write({payload!r}); "
        "sys.stdout.buffer.flush(); time.sleep(30)"
    )
    result = run_commands(tmp_path, [command(python(code), timeout=0.5)])

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert failure.timed_out is True
    assert failure.exit_code is None
    assert "timed out" in failure.output_tail


def test_json_escaped_key_is_redacted_from_failure_output(tmp_path: Path) -> None:
    """A key carried in JSON-escaped form in command output is still redacted.

    Verification output may be a JSON error log; a literal-only replacement
    misses the escaped form and leaks it into the fixer prompt.
    """
    key = 'sk-"quoted"-secret'
    body = json.dumps({"error": f"leaked: {key}"})
    code = f"import sys; sys.stdout.write({body!r}); sys.exit(1)"
    result = run_commands(
        tmp_path,
        [command(python(code))],
        api_key_env="KHOREK_TEST_VERIFY_KEY",
        api_key=key,
    )

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert "[REDACTED]" in failure.output_tail
    assert key not in failure.output_tail
    assert "quoted" not in failure.output_tail  # no fragment of the key survives


def test_output_without_a_resolved_key_is_unchanged(tmp_path: Path) -> None:
    code = "import sys; sys.stdout.write('echo: sk-secret\\n'); sys.exit(1)"
    result = run_commands(tmp_path, [command(python(code))], api_key_env=None, api_key=None)

    assert result.passed is False
    failure = result.failure
    assert failure is not None
    assert "echo: sk-secret" in failure.output_tail
