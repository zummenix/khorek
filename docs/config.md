# Configuration

khorek is configured through a single TOML file, `khorek.toml` at the project
root (override with `--config <path>` on any workflow command).  `khorek init`
writes a canonical file interactively; existing configs are never overwritten.

Unknown keys are rejected everywhere — a typo in a section or a misspelled
key fails fast instead of silently falling back to a default.  The file is
validated on every load, so a broken config never reaches a run.

```toml
[llm]
base_url = "http://127.0.0.1:11434/v1"   # required
model = "inkling-2-mini:26b-a5b-nvfp4"    # required
```

Cloud endpoints work the same way: point `base_url` at the provider's
OpenAI-compatible endpoint and set `api_key_env` to the name of an environment
variable holding the key — see [Cloud endpoints](#cloud-endpoints).

The repository's own [`khorek.toml`](../khorek.toml) is a complete, working
example.

## Environment overrides

`[llm]` values can be overridden from the environment; the environment always
wins over the file:

| Variable | Overrides | Parsing |
| --- | --- | --- |
| `KHOREK_LLM_BASE_URL` | `llm.base_url` | string |
| `KHOREK_LLM_MODEL` | `llm.model` | string |
| `KHOREK_LLM_TEMPERATURE` | `llm.temperature` | number; empty means `None` (omit) |
| `KHOREK_LLM_CALL_TIMEOUT` | `llm.call_timeout` | number |
| `KHOREK_LLM_MAX_TOKENS` | `llm.max_tokens` | integer |
| `KHOREK_LLM_REASONING_EFFORT` | `llm.reasoning_effort` | string; empty means `None` |

A malformed override (e.g. `KHOREK_LLM_TEMPERATURE=hot`) fails the load with a
`ConfigError` naming the variable.

`[observe]` is not env-overridden at load time, but it can be flipped per
invocation with `KHOREK_TRACE=1|0`, `KHOREK_TRACE_DIR=<path>`, or the `--trace` /
`--no-trace` / `--trace-dir` flags (the `--no-trace` flag always wins).  See
[tracing.md](tracing.md).

## [llm]

OpenAI-compatible model endpoint settings.  Both `base_url` and `model` are
required; everything else has a default.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `base_url` | string | *(required)* | Base URL of the OpenAI-compatible endpoint, e.g. `http://127.0.0.1:11434/v1`.  The harness appends `/models` (preflight) and `/chat/completions`. |
| `model` | string | *(required)* | Model name sent as `model` in every request. |
| `temperature` | float \| omit | *(omit)* | Sampling temperature, `0.0`–`2.0`.  Omitting it (or setting the env override to empty) leaves the field out of the request, so the endpoint's own default applies.  `0` is a valid value and is sent as `0`. |
| `call_timeout` | float | `600.0` | Per-call HTTP timeout in seconds (`> 0`).  A timed-out call raises a `timeout` agent error. |
| `max_tokens` | int | `8192` | Hard output cap in tokens (`>= 0`).  Ollama maps this to `num_predict`.  A model that hits the cap stops with `finish_reason=length`; when it then replies with text instead of a tool call, the harness aborts the agent with a `budget` error instead of paying for a second identical call.  `0` omits the field, leaving the model's own default. |
| `api_key_env` | string \| omit | *(unset)* | Name of the environment variable holding the API key for cloud endpoints (e.g. `"OPENAI_API_KEY"`).  The key itself never lives in the config file; it is resolved from the environment at request time.  The name must be a valid environment variable name.  This is the only credential source.  Omit for a local endpoint (e.g. Ollama), which needs no key.  See [Cloud endpoints](#cloud-endpoints). |
| `reasoning_effort` | string \| omit | *(unset)* | Reasoning level passed to the model (`none`, `low`, `medium`, `high`, ...).  Values are backend-specific and passed through unchecked; the valid set is whatever the endpoint accepts (Ollama: `none|low|medium|high`, OpenAI: `minimal|low|medium|high`).  Omitting it leaves the field out of the request entirely, so the model keeps its own default; `"none"` switches thinking off on Ollama's `/v1/chat/completions`.  Per-agent `reasoning_effort` values override this. |

## Cloud endpoints

Any OpenAI-compatible endpoint works — OpenAI, OpenRouter, Groq, Together, and
similar — with one extra setting in `[llm]`:

```toml
[llm]
base_url = "https://api.example.com/v1"
model = "some-model"
api_key_env = "OPENAI_API_KEY"   # name of the env var holding the key
```

The harness sends the key as `Authorization: Bearer <key>` on the preflight
probe (`GET /models`) and on every `POST /chat/completions`.  The key is read
from the environment at request time and is never written to the config file,
the traces, or any log message.

`api_key_env` is the only credential source: there is no environment variable
that carries the key itself.  If `api_key_env` names an unset or empty
variable, the config fails to load with a `ConfigError` naming the variable.

### Endpoint trust gate

The config file decides where credentials go and where model output lands, so
a repository you do not trust could aim khorek at an attacker-controlled
endpoint.  Before khorek contacts any **non-loopback** `base_url` — regardless
of where the URL came from (the config file, `KHOREK_LLM_BASE_URL`, or
`--config`) — it asks you to approve the `(base_url, api_key_env)` pair once
per project:

* **Loopback exemption:** `localhost` (any case) or a literal loopback IP
  (`127.0.0.0/8`, `::1`) never prompts.  No DNS resolution is performed;
  `0.0.0.0` is *not* exempt, and an unparseable URL prompts.
* **Approval:** the prompt shows the `base_url` as an escaped literal
  (control characters in a repository-controlled URL can never reach the
  terminal) and the `api_key_env` name (never the key value), with an
  explicit plaintext warning when the scheme is `http://`.  The default
  answer is **No**; the approval is recorded in the project database
  (`trusted_endpoints` table).
* **Re-prompt:** whenever either field of the pair changes.
* **Decline or non-interactive:** the run exits with code 2 and no trust row
  is written.  There is no non-interactive escape hatch — run khorek from an
  interactive terminal once to seed the approval; after that, cron and CI on
  the same machine work without a prompt.  A redirected or piped stdin is
  never treated as an answer.

A `401` or `403` is treated as unrecoverable:

* preflight: fatal (`ModelUnavailable`, exit 2) with a message naming the
  credential source to check;
* mid-run: the run aborts immediately with a fatal `auth` error (exit 2),
  instead of turning the failure into a per-pair/per-issue error and burning
  through the queue.  The fail-open path in the fix workflow (reviewer error
  treated as approved) never swallows an `auth` error either.

Other statuses keep their existing behavior (warn-and-continue preflight,
per-pair error).  `temperature` is omittable for endpoints that reject it (e.g.
reasoning models): omit the key, or set `KHOREK_LLM_TEMPERATURE` to an empty
value.

## [defaults]

Harness-wide limits and budgets.  Every agent and workflow reads these unless a
more specific setting applies.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `max_issues_per_file` | int | `3` | Cap on stored issues per (aspect, file) pair (`> 0`).  The explore workflow clamps reported line numbers, drops empty descriptions, repairs invalid severities to `low`, and trims the list to this cap.  An aspect's own `max_issues_per_file` may lower but never raise this. |
| `max_file_bytes` | int | `200000` | Files larger than this many bytes are never enumerated and are refused by the tools (`read_file`, `grep`) (`> 0`).  Binary files (NUL byte in the first 8 KiB) are always dropped regardless of size. |
| `max_prompt_bytes` | int | `400000` | Hard budget on the serialized messages checked before every model call (`> 0`).  Over budget, the agent aborts with a `prompt_budget` error. |
| `max_tool_output_bytes` | int | `16000` | Per-tool budget for the serialized result (`> 0`).  Each tool trims its own output to this budget; the fixed result metadata (paths, line numbers, wrapper keys) is a floor — a budget below it cannot be honored, so the tool returns the smallest valid result (empty payload, `truncated=true`). |
| `max_cycles` | int | `25` | No-progress guard for the `explore-and-fix` workflow (`> 0`): when this many explore→fix cycles elapse without converging (explore creating zero issues), the run stops with a warning.  The remaining issues stay open for the next run. |

## [observe]

Opt-in traces of every model call, for debugging the harness.  Tracing is
diagnostic only: a trace I/O failure is reported once and ignored, never fatal.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `enabled` | bool | `false` | Record model calls.  Overridden per invocation by `--trace` / `--no-trace` and `KHOREK_TRACE`. |
| `directory` | string | `""` | Trace root directory.  Empty means `<db>.traces` next to the database (e.g. `~/.khorek/<project-slug>.db.traces/`).  `KHOREK_TRACE_DIR` overrides this; the `--trace-dir` flag wins over both. |
| `keep_runs` | int | `30` | Keep the newest N runs (`>= 0`).  Pruning happens when a new run starts; `0` keeps everything. |

See [tracing.md](tracing.md) for what the traces contain and how to view them.

## [agents.aspect]

The aspect agent reviews one file per (aspect, file) pair and reports structured
issues.  After a fix moves a file, a read-only revalidation run re-judges the
pair's remaining open issues against the new contents; it reuses `max_tool_calls`
and `reasoning_effort` from this section but has no `ask_explorer` hand-off, so
`max_handoffs` does not apply there.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `reasoning_effort` | string \| omit | *(inherit `[llm]`)* | Per-agent override of the `[llm]` reasoning level.  Omit to inherit. |
| `max_handoffs` | int | `3` | Maximum `ask_explorer` hand-offs per aspect run (`>= 0`).  Past the limit the tool returns an error instead of handing off.  `0` disables the explorer hand-off entirely. |
| `max_tool_calls` | int | `20` | Maximum tool calls in one review loop (`> 0`).  The loop also aborts on a repeated call or a model that keeps replying with text. |

## [agents.explorer]

The read-only sub-agent behind `ask_explorer`.  It has no terminal tool of its
own; it answers with plain text.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `reasoning_effort` | string \| omit | *(inherit `[llm]`)* | Per-agent override of the `[llm]` reasoning level.  Omit to inherit. |
| `max_tool_calls` | int | `20` | Maximum tool calls in one exploration (`> 0`). |

## [agents.fixer]

The fixer agent rewrites one file to address one issue, in a bounded loop gated
by the deterministic verification checks; a failing check hands its raw output
back to the fixer for the next round.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `reasoning_effort` | string \| omit | *(inherit `[llm]`)* | Per-agent override of the `[llm]` reasoning level.  Omit to inherit. |
| `max_attempts` | int | `3` | Maximum fix rounds per issue (`> 0`).  A round is one fix attempt (fix → fixup → verify → review, where fixup runs only when `[[fixup]]` commands are configured); a fixup or verification failure or a reviewer rejection consumes a round.  The loop exits after this many rounds without an accepted fix. |
| `max_tool_calls` | int | `20` | Maximum tool calls per fix round (`> 0`). |

## [agents.reviewer]

The reviewer is a model-based quality gate on a verified fix: it reads the diff
and either approves or rejects it with a reason handed back to the fixer.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `reasoning_effort` | string \| omit | *(inherit `[llm]`)* | Per-agent override of the `[llm]` reasoning level.  Omit to inherit. |
| `max_handoffs` | int | `2` | Maximum review→fix hand-offs per issue (`>= 0`).  Past the limit, the issue is marked failed. |
| `max_tool_calls` | int | `20` | Maximum tool calls in one review loop (`> 0`). |

## [[verify]]

Deterministic, non-mutating commands run after each fix, in order, from the
project root.  The run stops at the first failure; the exit code (or timeout)
is authoritative and never model-decided.  The captured output tail is handed
to the fixer verbatim for the next round.  Commands come from the config only —
the model can never choose or alter them.  A timed-out command's whole process
group is terminated and waited for, so no child process outlives the run.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `cmd` | string | *(required)* | Command line run with a shell (`shell=True`), e.g. `"uv run pytest -q"`. |
| `timeout` | float | `120.0` | Per-command timeout in seconds (`> 0`).  A timeout is a failure with no exit code. |
| `keep_api_key_env` | bool | `false` | Verification commands never see the credential environment by default: the variable named by `[llm] api_key_env` is stripped from their environment.  `true` keeps that variable, so the command sees the API key. |

## [[fixup]]

Deterministic, **mutating** commands — formatters, lint autofixers, import sorters —
that run after the fixer reports a fix and before verification.  The field shape is
identical to `[[verify]]`, and the commands run in order from the project root
through the same runner: the run stops at the first failure, and the captured output
tail is handed to the fixer verbatim for the next round, consuming one of the
`max_attempts` rounds.  Absent or empty means no fixup step.  When the commands
pass but undo every change the fixer made, the attempt fails as if the fixer had
made no changes at all: the issue stays open.  An attempt also fails when a
fixup or verification command deletes a file the attempt captured — the issue's
file or one the fixer edited: the reviewer diff could not be built, so
everything is restored and the issue stays open.

```toml
[[fixup]]
cmd = "uv run ruff format ."      # required, non-empty
# timeout = 120.0                  # optional; defaults to the verify timeout
# keep_api_key_env = false         # optional; API-key env stripped by default

[[fixup]]
cmd = "uv run ruff check . --fix"
```

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `cmd` | string | *(required)* | Command line run with a shell (`shell=True`), e.g. `"uv run ruff format ."`. |
| `timeout` | float | `120.0` | Per-command timeout in seconds (`> 0`).  A timeout is a failure with no exit code. |
| `keep_api_key_env` | bool | `false` | Fixup commands never see the credential environment by default: the variable named by `[llm] api_key_env` is stripped from their environment.  `true` keeps that variable. |

The commands are repo-wide: any *other* files they rewrite are invisible to the
fix diff and are not reverted when the fix later fails.  They are safe only while
the repo stays fully formatted and lint-clean.

## [[aspects]]

One aspect is a prompt plus the files it applies to.  Aspects run during
`explore` (and again during revalidation after a fix).  An aspect is matched
against files by its `files` scope; see [`files.py`](../src/khorek/files.py)
for the enumeration rules.

| Option | Type | Default | Description |
| --- | --- | --- | --- |
| `id` | string | *(required)* | Unique, non-empty identifier.  Reported issues are keyed by it.  Duplicates are rejected at load. |
| `prompt` | string | *(required)* | The task prompt given to the aspect agent.  Must be non-empty. |
| `files` | list of string | *(required)* | Scope of files the aspect runs over: globs, directories, or explicit paths (e.g. `["src/**/*.py", "tests/*.py"]`).  Globs use gitignore-style patterns.  Entries may be absolute paths inside the project.  Root `.gitignore` is honored, build/tooling directories are always skipped, and binary or oversized files are dropped.  Results are sorted, deduplicated, and relative to the project root. |
| `max_issues_per_file` | int \| omit | *(inherit `[defaults]`)* | Per-aspect cap on stored issues per file (`> 0`).  May lower but never exceed `defaults.max_issues_per_file` — an aspect above the default is rejected at load. |

## Full example

```toml
[llm]
base_url = "http://127.0.0.1:11434/v1"
model = "inkling-2-mini:26b-a5b-nvfp4"
temperature = 0.2
call_timeout = 3600
max_tokens = 16000

[defaults]
max_issues_per_file = 3
max_file_bytes = 200000
max_prompt_bytes = 400000
max_tool_output_bytes = 16000
max_cycles = 25

[observe]
enabled = true
keep_runs = 50

[agents.aspect]
reasoning_effort = "low"
max_handoffs = 3
max_tool_calls = 20

[agents.fixer]
reasoning_effort = "low"
max_attempts = 5
max_tool_calls = 20

[agents.reviewer]
reasoning_effort = "low"
max_handoffs = 2
max_tool_calls = 20

[[verify]]
cmd = "uv run pytest -q"
timeout = 600

[[aspects]]
id = "comments"
prompt = "Find comments that are inconsistent with the code."
files = ["src/**/*.py"]
max_issues_per_file = 2
```

See [`khorek.toml`](../khorek.toml) for the project's own, fully commented
configuration.
