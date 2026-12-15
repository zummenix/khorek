"""Fix workflow: dequeue open issues, fix, fixup, verify, review, and roll back on failure.

Implemented as a LangGraph ``StateGraph`` with plain function nodes and
conditional edges (``select -> fix -> fixup -> verify -> review -> success|fail
-> select``; ``fixup`` is skipped when no ``[[fixup]]`` commands are
configured).  No checkpointer: the SQLite database is the source of truth.

Queues and round semantics are fixed as follows:

* the queue is ordered by ``retry_count ASC, severity DESC, created_at ASC``
  and computed once per run;
* a ``fixed: false`` report or a Fixer agent error ends the issue's attempts
  immediately; a *fixup* failure (a configured ``[[fixup]]`` command failing
  after the fixer reported a fix) consumes one of the remaining rounds and
  feeds the raw failing-command output into the next round, a *verification*
  failure consumes one of the remaining rounds and feeds the raw
  failing-command output into the next round, and a *review* rejection (the
  model gate that runs only after the checks pass) consumes one round and one
  hand-off and feeds the Reviewer's reason into the next round;
* a ``fixed: true`` report that leaves every snapshotted file byte-identical is
  treated as a failed fix — and so is a fix whose ``[[fixup]]`` commands undo
  every change, or whose fixup or verification commands delete a captured
  file, leaving nothing to verify or review;
* success deletes the issue, advances the stored hash of sibling open issues on
  the same path (so a second issue in the file is fixable), and marks the pair
  clean only when no open issue remains for (aspect, path);
* failure restores every snapshot, bumps ``retry_count``, records
  ``last_error``, keeps the issue open, and continues with the next issue.
"""

from __future__ import annotations

from collections.abc import Collection, Sequence
from dataclasses import dataclass, field, replace
from typing import Any, cast

from langgraph.graph import END, StateGraph

from khorek.agents.fixer import FixerAgent
from khorek.agents.reviewer import ReviewerAgent
from khorek.config import ConfigError, resolve_api_key
from khorek.context import AppContext
from khorek.db import Database, Issue
from khorek.diff import format_changes
from khorek.files import PathEscapeError, read_text_file, sha256_file
from khorek.llm import AgentError
from khorek.report import FixStats
from khorek.snapshots import Snapshotter
from khorek.verify import Failure, run_commands
from khorek.workflows.revalidation import RevalidationResult, Revalidator

MAX_LAST_ERROR_CHARS = 2000


@dataclass
class FixState:
    """State flowing through the fix graph (one issue at a time)."""

    queue: list[Issue] = field(default_factory=list)
    index: int = 0
    stats: FixStats = field(default_factory=FixStats)
    stop: bool = False
    current: Issue | None = None
    snapshotter: Snapshotter | None = None
    pre_fix_sha: str = ""
    content: str = ""
    new_sha: str = ""
    rounds: int = 0
    previous_failure: str | None = None
    previous_source: str | None = None
    fixup_passed: bool | None = None
    verified: bool = False
    fix_fixed: bool = False
    fix_summary: str = ""
    fix_error: str | None = None
    last_error: str | None = None
    handoffs: int = 0
    review_approved: bool = False
    review_summary: str = ""
    review_error: str | None = None


def run_fix(
    app: AppContext,
    limit: int = 0,
    *,
    exclude_ids: Collection[int] = (),
    attempted_ids: set[int] | None = None,
    summarize: bool = True,
    aspect_ids: Collection[str] | None = None,
    issue_ids: Collection[int] | None = None,
) -> FixStats:
    """Run the fix workflow and return its counters.

    ``exclude_ids`` / ``attempted_ids`` let the combined workflow keep a
    per-run "already attempted" set across multiple drain calls.
    ``aspect_ids``/``issue_ids`` restrict the queue and the reported
    ``remaining`` count to the matching issues.  ``summarize=False`` suppresses
    the per-call fix summary so the combined workflow can print one unified
    end-of-run line instead.
    """
    workflow = _FixWorkflow(
        app,
        limit,
        exclude_ids=exclude_ids,
        attempted_ids=attempted_ids,
        aspect_ids=aspect_ids,
        issue_ids=issue_ids,
    )
    compiled = workflow.build_graph().compile()
    final = cast(
        dict[str, Any],
        compiled.invoke(FixState(), {"recursion_limit": workflow.recursion_limit}),
    )
    stats = cast(FixStats, final["stats"])
    if summarize:
        remaining = app.database.count_issues(aspect_ids=aspect_ids, issue_ids=issue_ids)
        app.reporter.fix_summary(stats, remaining=remaining)
    return stats


def build_queue(
    database: Database,
    *,
    exclude_ids: Collection[int] = (),
    aspect_ids: Collection[str] | None = None,
    issue_ids: Collection[int] | None = None,
) -> list[Issue]:
    """Return open issues in fix order (computed once per run).

    ``exclude_ids`` is used by the combined explore-and-fix workflow: issues
    already attempted in this run must never be dequeued a second time, even
    though they stay open after a failure.  ``aspect_ids``/``issue_ids``
    restrict the queue to the matching issues (OR within a filter, AND across
    the two); an empty or ``None`` filter is no constraint.
    """
    excluded = set(exclude_ids)
    return sorted(
        (
            issue
            for issue in database.list_issues(aspect_ids=aspect_ids, issue_ids=issue_ids)
            if issue.id not in excluded
        ),
        key=lambda issue: (
            issue.retry_count,
            _SEVERITY_RANK.get(issue.severity, _UNKNOWN_SEVERITY_RANK),
            issue.created_at,
            issue.id,
        ),
    )


def trim_error(text: str, limit: int = MAX_LAST_ERROR_CHARS) -> str:
    """Trim whitespace and bound an error/summary string."""
    stripped = text.strip()
    if len(stripped) <= limit:
        return stripped
    return "..." + stripped[-limit:]


def format_failure_feedback(failures: Sequence[Failure], *, source: str = "verification") -> str:
    """Harness-templated failure feedback for the fixer's next round.

    The failure explanation is never model-written: a header names the failed
    command and its status, then the raw (redacted, capped) output tail
    follows verbatim.  *source* names the kind of command that failed
    (``"verification"`` or ``"fixup"``) so the fixer can tell them apart.
    Returned untrimmed; callers bound it as needed.
    """
    if not failures:
        return f"{source} failed"
    first = failures[0]
    if first.timed_out:
        status = "timed out"
    elif first.exit_code is None:
        status = "could not be started"
    else:
        status = f"exited with code {first.exit_code}"
    detail = f"{source} command failed: {first.cmd} ({status})"
    if first.output_tail:
        detail = f"{detail}\n{first.output_tail}"
    return detail


class _FixWorkflow:
    """Per-run agents, queue, and graph construction."""

    def __init__(
        self,
        app: AppContext,
        limit: int,
        *,
        exclude_ids: Collection[int] = (),
        attempted_ids: set[int] | None = None,
        aspect_ids: Collection[str] | None = None,
        issue_ids: Collection[int] | None = None,
    ) -> None:
        self.app = app
        self.limit = limit
        self.aspect_ids = aspect_ids or None
        self.issue_ids = issue_ids or None
        self.queue = build_queue(
            app.database,
            exclude_ids=exclude_ids,
            aspect_ids=self.aspect_ids,
            issue_ids=self.issue_ids,
        )
        self.attempted_ids = attempted_ids if attempted_ids is not None else set()
        # Current sha256 per path, hashed at most once per run.  A fixed or
        # restored file invalidates its entry so a later same-path issue sees
        # the on-disk content.
        self._sha_cache: dict[str, str] = {}
        self.max_attempts = app.config.agents.fixer.max_attempts
        self.max_handoffs = app.config.agents.reviewer.max_handoffs
        self.reviewer = ReviewerAgent(
            app.llm,
            project_root=app.project_root,
            config=app.config.agents.reviewer,
            defaults=app.config.defaults,
        )
        self._revalidator = Revalidator(app, {aspect.id: aspect for aspect in app.config.aspects})
        # The fixup node adds one more step per round when [[fixup]] commands
        # are configured; the multiplier covers the widest graph.
        self.recursion_limit = 100 + len(self.queue) * (4 * self.max_attempts + 6)

    # -- helpers -------------------------------------------------------

    @property
    def _database(self) -> Database:
        return self.app.database

    def _under_limit(self, state: FixState) -> bool:
        return self.limit <= 0 or state.stats.attempted < self.limit

    def _current_sha(self, path: str) -> str | None:
        """Hash ``project_root / path`` once per run, caching by relative path.

        Returns ``None`` when the file cannot be read (missing or unreadable).
        Only successful hashes are cached so a later read retries a failed one.
        """
        cached = self._sha_cache.get(path)
        if cached is not None:
            return cached
        try:
            sha = sha256_file(self.app.project_root / path)
        except OSError:
            return None
        self._sha_cache[path] = sha
        return sha

    def _reset_issue_fields(self, **updates: Any) -> dict[str, Any]:
        reset: dict[str, Any] = {
            "current": None,
            "snapshotter": None,
            "pre_fix_sha": "",
            "content": "",
            "new_sha": "",
            "rounds": 0,
            "previous_failure": None,
            "previous_source": None,
            "fixup_passed": None,
            "verified": False,
            "fix_fixed": False,
            "fix_summary": "",
            "fix_error": None,
            "last_error": None,
            "handoffs": 0,
            "review_approved": False,
            "review_summary": "",
            "review_error": None,
        }
        reset.update(updates)
        return reset

    @staticmethod
    def _label(issue: Issue) -> str:
        return f"fix #{issue.id} {issue.aspect_id} {issue.path}"

    def _restore_snapshot_before_abort(self, state: FixState) -> None:
        """Restore the captured file before a fatal auth error propagates.

        The fail route restores snapshots and invalidates the sha cache, but an
        auth error re-raised by the fix/verify/review handlers bypasses it.  A
        partial fix left on disk would be unverified, so restore (best effort)
        and drop the cached hash before the fatal error escapes.
        """
        issue = state.current
        snapshotter = state.snapshotter
        if snapshotter is not None:
            try:
                snapshotter.restore()
            except OSError as exc:
                if issue is not None:
                    self.app.reporter.message(f"{self._label(issue)}: restore failed: {exc}")
        if issue is not None:
            self._sha_cache.pop(issue.path, None)

    # -- nodes ---------------------------------------------------------

    def _prepare(self, state: FixState) -> dict[str, Any]:
        del state
        return {
            "queue": self.queue,
            "index": 0,
            "stats": FixStats(),
            "stop": False,
            **self._reset_issue_fields(),
        }

    def _select(self, state: FixState) -> dict[str, Any]:
        if state.stop or not self._under_limit(state) or state.index >= len(state.queue):
            return {"stop": True}

        queued = state.queue[state.index]
        next_index = state.index + 1
        self.attempted_ids.add(queued.id)
        issue = self._database.get_issue(queued.id)
        if issue is None:
            return {"index": next_index}

        current_sha = self._current_sha(issue.path)
        pair_state = self._database.get_state(issue.aspect_id, issue.path)

        # Fix staleness (§4.1): the pair's version token — its state row — no
        # longer matches the file, or the file vanished.  An absent state row
        # means the pair is fixable (e.g. an ``issues delete`` survivor).  A
        # drifted pair drops every open issue on the path at once, counted as a
        # single stale skip (amendment G7), so a drifted multi-issue pair can no
        # longer exhaust the attempt budget.
        if current_sha is None or (pair_state is not None and pair_state.sha256 != current_sha):
            self._database.delete_issues_for(issue.aspect_id, issue.path)
            self.app.reporter.fix_skipped_stale(issue.id, issue.aspect_id, issue.path)
            return {
                "index": next_index,
                "stats": replace(
                    state.stats,
                    attempted=state.stats.attempted + 1,
                    skipped_stale=state.stats.skipped_stale + 1,
                ),
            }

        absolute = self.app.project_root / issue.path
        snapshotter = Snapshotter(self.app.project_root)
        stats = replace(state.stats, attempted=state.stats.attempted + 1)
        try:
            snapshotter.capture(absolute)
            content = read_text_file(absolute)
        except (OSError, PathEscapeError) as exc:
            self.app.reporter.fix_attempted(issue.id, issue.aspect_id, issue.path, issue.severity)
            return {
                "index": next_index,
                "stats": stats,
                "current": issue,
                "snapshotter": snapshotter,
                "last_error": f"cannot prepare {issue.path}: {exc}",
            }

        self.app.reporter.fix_attempted(issue.id, issue.aspect_id, issue.path, issue.severity)
        return {
            **self._reset_issue_fields(),
            "index": next_index,
            "stats": stats,
            "current": issue,
            "snapshotter": snapshotter,
            "pre_fix_sha": current_sha,
            "content": content,
        }

    def _fix(self, state: FixState) -> dict[str, Any]:
        issue = state.current
        snapshotter = state.snapshotter
        assert issue is not None and snapshotter is not None

        absolute = self.app.project_root / issue.path
        try:
            content = read_text_file(absolute)
        except OSError:
            content = state.content

        fixer = FixerAgent(
            self.app.llm,
            project_root=self.app.project_root,
            config=self.app.config.agents.fixer,
            defaults=self.app.config.defaults,
            snapshotter=snapshotter,
        )
        try:
            outcome = fixer.fix(
                issue,
                issue.path,
                content,
                previous_failure=state.previous_failure,
                previous_source=state.previous_source,
            )
        except AgentError as exc:
            if exc.code == "auth":
                self._restore_snapshot_before_abort(state)
                raise
            return {
                "fix_fixed": False,
                "fix_error": f"fixer [{exc.code}]: {exc}",
            }

        if not outcome.fixed:
            return {
                "fix_fixed": False,
                "fix_summary": outcome.summary or "fixer reported no fix",
            }
        if not snapshotter.has_changes():
            return {
                "fix_fixed": False,
                "fix_summary": outcome.summary,
                "fix_error": "fixer reported success but made no file changes",
            }
        return {
            "fix_fixed": True,
            "fix_summary": outcome.summary,
            "content": content,
        }

    def _fixup(self, state: FixState) -> dict[str, Any]:
        """Run the configured ``[[fixup]]`` commands after a reported fix.

        Deterministic and mutating (formatters, lint autofixers, ...): they run
        through the same runner as verification and stop at the first failure.
        The snapshot baseline is untouched, so a failed fixup still lets the
        final restore revert every mutation the commands made.

        When the commands pass but undo every edit the fixer made, the attempt
        fails like the pre-fixup no-change guard: verification would see the
        original bytes, and a reviewer approval (or a fail-open reviewer error)
        would delete an issue the file never actually changed.

        A command that deletes a captured file fails the attempt the same way:
        the reviewer diff is built from every changed captured file, and an
        unreadable one would crash the review node outside the restore path.
        """
        issue = state.current
        snapshotter = state.snapshotter
        assert issue is not None and snapshotter is not None
        try:
            api_key = resolve_api_key(self.app.config.llm)
        except ConfigError:
            # Same guard as the verify path: only reachable when the variable
            # disappears or is emptied mid-run.
            api_key = None
        result = run_commands(
            self.app.project_root,
            self.app.config.fixup,
            api_key_env=self.app.config.llm.api_key_env,
            api_key=api_key,
        )
        if result.passed:
            if not snapshotter.has_changes():
                # The fixup commands undid every change the fixer made.  Force
                # the exhaustion route (like the unreadable-fixed-file case in
                # ``_verify``): restore, keep the issue open, record the error.
                return {
                    "fixup_passed": False,
                    "fix_error": "fixup commands removed every change the fixer made",
                    "rounds": self.max_attempts,
                }
            broken = _unreadable_changes(snapshotter)
            if broken:
                # A fixup command deleted (or made unreadable) a file the
                # snapshot captured: the reviewer diff could not be built, and
                # the crash would bypass the fail node's restore.  Force the
                # exhaustion route, same as the no-change guard above.
                return {
                    "fixup_passed": False,
                    "fix_error": f"fixup commands removed a captured file: {', '.join(broken)}",
                    "rounds": self.max_attempts,
                }
            return {"fixup_passed": True}

        # No LLM call in the fixup path: the raw failing-command output is the
        # feedback, bounded and labeled like a verification failure.
        failures = result.failures
        feedback = format_failure_feedback(failures, source="fixup")
        rounds = state.rounds + 1
        status = "timeout" if failures and failures[0].timed_out else "failed"
        self.app.reporter.message(
            f"{self._label(issue)}: fixup {status} (round {rounds}/{self.max_attempts})"
        )
        return {
            "fixup_passed": False,
            "rounds": rounds,
            "previous_failure": feedback,
            "previous_source": "fixup",
            "last_error": trim_error(feedback),
        }

    def _verify(self, state: FixState) -> dict[str, Any]:
        issue = state.current
        snapshotter = state.snapshotter
        assert issue is not None and snapshotter is not None
        try:
            api_key = resolve_api_key(self.app.config.llm)
        except ConfigError:
            # The config loader already rejected an unusable key value; this
            # only guards the variable disappearing or being emptied mid-run.
            # Without the value there is nothing to strip by name and nothing
            # to redact.
            api_key = None
        result = run_commands(
            self.app.project_root,
            self.app.config.verify,
            api_key_env=self.app.config.llm.api_key_env,
            api_key=api_key,
        )
        if result.passed:
            absolute = self.app.project_root / issue.path
            try:
                new_sha = sha256_file(absolute)
            except OSError as exc:
                return {
                    "verified": False,
                    "last_error": f"cannot read fixed file {issue.path}: {exc}",
                    "rounds": self.max_attempts,
                }
            broken = _unreadable_changes(snapshotter)
            if broken:
                # A verification command deleted (or made unreadable) a file
                # the snapshot captured: the reviewer diff could not be built.
                # Same exhaustion route as the unreadable-fixed-file case.
                return {
                    "verified": False,
                    "last_error": f"verification removed a captured file: {', '.join(broken)}",
                    "rounds": self.max_attempts,
                }
            return {
                "verified": True,
                "new_sha": new_sha,
                "last_error": None,
            }

        # No LLM call in the verify path: the raw failing-command output is
        # the feedback.  ``previous_failure`` stays untrimmed (bounded at
        # ~4.1 KB by the output-tail cap, well inside the fixer's 400 KB
        # prompt budget); ``last_error`` keeps the DB's 2000-char cap.
        failures = result.failures
        feedback = format_failure_feedback(failures)
        rounds = state.rounds + 1
        status = "timeout" if failures and failures[0].timed_out else "failed"
        self.app.reporter.message(
            f"{self._label(issue)}: verification {status} (round {rounds}/{self.max_attempts})"
        )
        return {
            "verified": False,
            "rounds": rounds,
            "previous_failure": feedback,
            "previous_source": "verification",
            "last_error": trim_error(feedback),
        }

    def _review(self, state: FixState) -> dict[str, Any]:
        issue = state.current
        snapshotter = state.snapshotter
        assert issue is not None and snapshotter is not None

        diff = format_changes(self.app.project_root, snapshotter)
        verify_status = [command.cmd for command in self.app.config.verify]

        try:
            outcome = self.reviewer.review(issue, diff, verify_status)
        except AgentError as exc:
            if exc.code == "auth":
                self._restore_snapshot_before_abort(state)
                raise
            self.app.reporter.message(
                f"{self._label(issue)}: reviewer error [{exc.code}]: {exc}; treating as approved"
            )
            return {
                "review_approved": True,
                "review_summary": "",
                "review_error": str(exc),
            }

        if outcome.approved:
            return {
                "review_approved": True,
                "review_summary": outcome.summary,
            }

        handoffs = state.handoffs + 1
        self.app.reporter.message(
            f"{self._label(issue)}: review rejected (handoff {handoffs}/{self.max_handoffs})"
        )
        summary = trim_error(outcome.summary)
        return {
            "review_approved": False,
            "rounds": state.rounds + 1,
            "handoffs": handoffs,
            "previous_failure": summary,
            "previous_source": "review",
            "last_error": summary,
            "stats": replace(state.stats, rejected=state.stats.rejected + 1),
        }

    def _success(self, state: FixState) -> dict[str, Any]:
        issue = state.current
        assert issue is not None
        database = self._database
        path = issue.path

        self._database.delete_issue(issue.id)
        # The pair's state row is the version token.  Advancing every aspect's
        # row on this path to the post-fix hash re-keys all sibling issues at
        # once — the per-issue sha rewrite is gone.  The fixed aspect is always
        # advanced (its fix was just validated against the new contents); a
        # sibling aspect is advanced only while it still has an open issue here.
        # Only a row explored at the exact content the fix started from
        # (``pre_fix_sha``) is advanced; a row at different content was never
        # validated against this fix and stays stale (amendment G2, cross-aspect).
        advanced: set[str] = set()
        for aspect_id in {
            issue.aspect_id,
            *{sibling.aspect_id for sibling in database.open_issues_for_path(path)},
        }:
            row = database.get_state(aspect_id, path)
            if row is None or row.sha256 != state.pre_fix_sha:
                continue
            database.upsert_state(aspect_id, path, state.new_sha, row.outcome)
            advanced.add(aspect_id)

        # Self-healing revalidation: re-judge every advanced aspect that still
        # has open issues on this path against the post-fix contents, refreshing
        # or closing their rows in place.  These calls are free of the
        # ``--limit`` attempt budget; they degrade gracefully on any error
        # except an auth failure, which aborts the run after the cleanup below.
        revalidation = RevalidationResult()
        revalidation_error: Exception | None = None
        try:
            revalidation = self._revalidator.revalidate(path, advanced)
        except Exception as exc:  # e.g. an auth error during sibling revalidation
            revalidation_error = exc

        # The pair drained -> mark clean / delete-if-truncated, per aspect that
        # drained, not just the aspect that was fixed.  A revalidation may have
        # emptied a sibling aspect, so the drain is keyed on the post-revalidation
        # issue set, not only on the fixed aspect.  This cleanup runs even when
        # revalidation raised, so a half-cleaned pair can never strand its
        # remaining issues behind a matching file hash.
        for aspect_id in advanced:
            if database.open_issues_for(aspect_id, path):
                continue
            row = database.get_state(aspect_id, path)
            if row is None:
                continue
            if row.outcome == "truncated":
                database.delete_state(aspect_id, path)
            else:
                database.upsert_state(aspect_id, path, state.new_sha, "clean")

        # The file changed; a later same-path issue must re-hash it.
        self._sha_cache.pop(path, None)

        # Report the completed fix first: when sibling revalidation fails
        # (e.g. an auth error) the run aborts, but the verified fix was kept
        # on disk — the user must not see a fatal error without being told
        # that the fix was kept.
        self.app.reporter.fix_finished(issue.id, issue.aspect_id, path)
        self.app.reporter.fix_report(issue, state.fix_summary, review_summary=state.review_summary)

        if revalidation_error is not None:
            # The drained-pair cleanup above still ran, so the database is
            # consistent; now let the failure (e.g. an auth error) abort the run.
            raise revalidation_error

        return {
            "stats": replace(
                state.stats,
                fixed=state.stats.fixed + 1,
                revalidated=state.stats.revalidated + revalidation.refreshed,
                resolved=state.stats.resolved + revalidation.resolved,
            ),
            **self._reset_issue_fields(),
        }

    def _fail(self, state: FixState) -> dict[str, Any]:
        issue = state.current
        assert issue is not None
        error = trim_error(state.fix_error or state.last_error or state.fix_summary or "fix failed")
        if state.snapshotter is not None:
            try:
                state.snapshotter.restore()
            except OSError as exc:
                self.app.reporter.message(f"{self._label(issue)}: restore failed: {exc}")
                error = trim_error(f"{error}\nrestore failed: {exc}")

        # The file was restored (or a failed restore may have changed it); a
        # later same-path issue must re-hash it.
        self._sha_cache.pop(issue.path, None)
        self._database.update_issue(
            issue.id,
            retry_count=issue.retry_count + 1,
            last_error=error,
        )
        self.app.reporter.fix_failed(issue.id, issue.aspect_id, issue.path, error)
        return {
            "stats": replace(state.stats, failed=state.stats.failed + 1),
            **self._reset_issue_fields(),
        }

    # -- routing -------------------------------------------------------

    def _route_select(self, state: FixState) -> str:
        if state.stop:
            return END
        if state.current is not None:
            return "fix" if state.snapshotter is not None else "fail"
        return "select"

    def _route_fix(self, state: FixState) -> str:
        if not state.fix_fixed:
            return "fail"
        # No [[fixup]] commands configured -> no fixup step.
        if not self.app.config.fixup:
            return "verify"
        return "fixup"

    def _route_fixup(self, state: FixState) -> str:
        if state.fixup_passed:
            return "verify"
        if state.rounds >= self.max_attempts:
            return "fail"
        return "fix"

    def _route_verify(self, state: FixState) -> str:
        if state.verified:
            return "review"
        if state.rounds >= self.max_attempts:
            return "fail"
        return "fix"

    def _route_review(self, state: FixState) -> str:
        if state.review_approved:
            return "success"
        if state.rounds >= self.max_attempts or state.handoffs >= self.max_handoffs:
            return "fail"
        return "fix"

    # -- graph ---------------------------------------------------------

    def build_graph(self) -> StateGraph[FixState]:
        graph: StateGraph[FixState] = StateGraph(FixState)
        graph.add_node("prepare", self._prepare)
        graph.add_node("select", self._select)
        graph.add_node("fix", self._fix)
        graph.add_node("fixup", self._fixup)
        graph.add_node("verify", self._verify)
        graph.add_node("review", self._review)
        graph.add_node("success", self._success)
        graph.add_node("fail", self._fail)
        graph.set_entry_point("prepare")
        graph.add_edge("prepare", "select")
        graph.add_conditional_edges(
            "select",
            self._route_select,
            {"select": "select", "fix": "fix", "fail": "fail", END: END},
        )
        graph.add_conditional_edges(
            "fix",
            self._route_fix,
            {"fixup": "fixup", "verify": "verify", "fail": "fail"},
        )
        graph.add_conditional_edges(
            "fixup",
            self._route_fixup,
            {"verify": "verify", "fix": "fix", "fail": "fail"},
        )
        graph.add_conditional_edges(
            "verify",
            self._route_verify,
            {"review": "review", "fix": "fix", "fail": "fail"},
        )
        graph.add_conditional_edges(
            "review",
            self._route_review,
            {"success": "success", "fix": "fix", "fail": "fail"},
        )
        graph.add_edge("success", "select")
        graph.add_edge("fail", "select")
        return graph


_SEVERITY_RANK = {"high": 0, "medium": 1, "low": 2}
_UNKNOWN_SEVERITY_RANK = len(_SEVERITY_RANK)


def _unreadable_changes(snapshotter: Snapshotter) -> list[str]:
    """Return the project-relative paths of changed captured files that
    cannot be read.

    A fixup or verification command can delete (or make unreadable) a file
    the snapshot captured before the fixer ran.  ``format_changes`` reads
    every changed captured file to build the reviewer diff, so an unreadable
    one would raise ``OSError`` inside the ``review`` node — bypassing the
    ``fail`` node's restore and leaving the edits and the deletion on disk.
    Callers check before accepting a fixup or a verification and fail the
    attempt through the normal route instead.  A file the fixer *created*
    that a command then deletes is not reported: it matches its captured
    original (absence) and is not part of the diff.
    """
    broken: list[str] = []
    for change in snapshotter.changes():
        try:
            read_text_file(change.path)
        except OSError:
            broken.append(change.path.relative_to(snapshotter.project_root).as_posix())
    return broken


__all__ = [
    "MAX_LAST_ERROR_CHARS",
    "FixState",
    "build_queue",
    "format_failure_feedback",
    "run_fix",
    "trim_error",
]
