"""Configuration models and TOML loading for khorek.

The configuration file is ``<project>/khorek.toml`` unless ``--config`` points
somewhere else.  Unknown keys are errors so typos never silently fall back to
defaults.  ``KHOREK_LLM_*`` environment variables override the ``[llm]``
section and win over the file.
"""

from __future__ import annotations

import os
import re
import tomllib
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator, model_validator

DEFAULT_MAX_ISSUES_PER_FILE = 3
DEFAULT_MAX_FILE_BYTES = 200_000
DEFAULT_MAX_PROMPT_BYTES = 400_000
DEFAULT_MAX_TOOL_OUTPUT_BYTES = 16_000
DEFAULT_MAX_CYCLES = 25
DEFAULT_MAX_HANDOFFS = 3
DEFAULT_REVIEW_MAX_HANDOFFS = 2
DEFAULT_MAX_TOOL_CALLS = 20
DEFAULT_MAX_ATTEMPTS = 3
DEFAULT_CALL_TIMEOUT = 600.0
DEFAULT_MAX_TOKENS = 8192
DEFAULT_KEEP_TRACES = 30
DEFAULT_VERIFY_TIMEOUT = 120.0

# Environment overrides for the [llm] section; the environment wins.
ENV_BASE_URL = "KHOREK_LLM_BASE_URL"
ENV_MODEL = "KHOREK_LLM_MODEL"
ENV_TEMPERATURE = "KHOREK_LLM_TEMPERATURE"
ENV_CALL_TIMEOUT = "KHOREK_LLM_CALL_TIMEOUT"
ENV_MAX_TOKENS = "KHOREK_LLM_MAX_TOKENS"
ENV_REASONING_EFFORT = "KHOREK_LLM_REASONING_EFFORT"

_PARSED_OVERRIDES = (
    (ENV_CALL_TIMEOUT, "call_timeout", float, "a number"),
    (ENV_MAX_TOKENS, "max_tokens", int, "an integer"),
)


class ConfigError(Exception):
    """Raised when the configuration is missing, malformed, or invalid."""


class _StrictModel(BaseModel):
    """Base model that rejects unknown keys everywhere."""

    model_config = ConfigDict(extra="forbid")


class LLMConfig(_StrictModel):
    """OpenAI-compatible model endpoint settings."""

    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    call_timeout: float = Field(default=DEFAULT_CALL_TIMEOUT, gt=0.0)
    max_tokens: int = Field(default=DEFAULT_MAX_TOKENS, ge=0)
    # Reasoning level passed to the model ("none", "low", "medium", "high", ...).
    # Values are backend-specific (Ollama and OpenAI differ slightly); we pass
    # them through unchecked so any value the endpoint accepts works.
    # ``None`` omits the field entirely, leaving the model's own default.
    reasoning_effort: str | None = None
    # Name of the environment variable holding the API key for cloud endpoints
    # (e.g. "OPENAI_API_KEY").  The key itself never lives in the config file;
    # it is resolved at request time (see :func:`resolve_api_key`).  ``None``
    # means no key is sent at all (a local endpoint, e.g. Ollama).
    api_key_env: str | None = None

    @field_validator("api_key_env", mode="before")
    @classmethod
    def _normalize_api_key_env(cls, value: object) -> object:
        if value is None:
            return None
        if not isinstance(value, str):
            return value  # let the type error surface
        stripped = value.strip()
        if not stripped:
            return None
        if not re.fullmatch(r"[A-Za-z_][A-Za-z0-9_]*", stripped):
            # Never echo the rejected value: a user who pastes a real API key
            # here must not have it printed back to stderr.
            raise ValueError(
                "api_key_env must be an environment variable name "
                "(letters, digits, and underscores; must not start with a digit)"
            )
        return stripped


class ObserveConfig(_StrictModel):
    """Opt-in traces of every model call, for debugging the harness."""

    enabled: bool = False
    directory: str = ""
    keep_runs: int = Field(default=DEFAULT_KEEP_TRACES, ge=0)


class DefaultsConfig(_StrictModel):
    """Harness-wide limits and budgets."""

    max_issues_per_file: int = Field(default=DEFAULT_MAX_ISSUES_PER_FILE, gt=0)
    max_file_bytes: int = Field(default=DEFAULT_MAX_FILE_BYTES, gt=0)
    max_prompt_bytes: int = Field(default=DEFAULT_MAX_PROMPT_BYTES, gt=0)
    # Each tool trims its own serialized result to this budget.  The fixed
    # result metadata (paths, line numbers, wrapper keys) is a floor: a budget
    # below it cannot be honored, so the tool returns the smallest valid result
    # (empty payload, truncated=true) instead.
    max_tool_output_bytes: int = Field(default=DEFAULT_MAX_TOOL_OUTPUT_BYTES, gt=0)
    max_cycles: int = Field(default=DEFAULT_MAX_CYCLES, gt=0)


class AspectAgentConfig(_StrictModel):
    """Aspect agent settings (agent budgets)."""

    reasoning_effort: str | None = None  # None = inherit [llm].reasoning_effort
    max_handoffs: int = Field(default=DEFAULT_MAX_HANDOFFS, ge=0)
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, gt=0)


class ExplorerAgentConfig(_StrictModel):
    """Explorer sub-agent settings."""

    reasoning_effort: str | None = None  # None = inherit [llm].reasoning_effort
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, gt=0)


class FixerAgentConfig(_StrictModel):
    """Fixer settings (max rounds per issue and tool budget per round)."""

    reasoning_effort: str | None = None  # None = inherit [llm].reasoning_effort
    max_attempts: int = Field(default=DEFAULT_MAX_ATTEMPTS, gt=0)
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, gt=0)


class ReviewerAgentConfig(_StrictModel):
    """Reviewer settings (used by the fix workflow)."""

    reasoning_effort: str | None = None  # None = inherit [llm].reasoning_effort
    max_handoffs: int = Field(default=DEFAULT_REVIEW_MAX_HANDOFFS, ge=0)
    max_tool_calls: int = Field(default=DEFAULT_MAX_TOOL_CALLS, gt=0)


class AgentsConfig(_StrictModel):
    """Per-agent configuration sections."""

    aspect: AspectAgentConfig = Field(default_factory=AspectAgentConfig)
    explorer: ExplorerAgentConfig = Field(default_factory=ExplorerAgentConfig)
    fixer: FixerAgentConfig = Field(default_factory=FixerAgentConfig)
    reviewer: ReviewerAgentConfig = Field(default_factory=ReviewerAgentConfig)


class CommandSpec(_StrictModel):
    """One harness-run command: a shell command line with timeout and
    credential-visibility settings.  The base of :class:`VerifyCommand` and
    :class:`FixupCommand`; their field shapes are identical."""

    cmd: str = Field(min_length=1)
    timeout: float = Field(default=DEFAULT_VERIFY_TIMEOUT, gt=0.0)
    # Commands never see the credential environment by default: the variable
    # named by [llm] api_key_env is stripped from their environment.
    # ``keep_api_key_env = true`` keeps the variable (and the key it names)
    # available to this command.
    keep_api_key_env: bool = False


class VerifyCommand(CommandSpec):
    """One non-mutating validation command run after a fix."""


class FixupCommand(CommandSpec):
    """One mutating command (formatter, lint autofixer, ...) run after the
    fixer reports a fix and before verification."""


class AspectConfig(_StrictModel):
    """One aspect: a prompt plus the files it applies to."""

    id: str
    prompt: str
    files: list[str] = Field(min_length=1)
    max_issues_per_file: int | None = Field(default=None, gt=0)


class Config(_StrictModel):
    """The whole ``khorek.toml`` file."""

    llm: LLMConfig
    defaults: DefaultsConfig = Field(default_factory=DefaultsConfig)
    observe: ObserveConfig = Field(default_factory=ObserveConfig)
    agents: AgentsConfig = Field(default_factory=AgentsConfig)
    verify: list[VerifyCommand] = Field(default_factory=list)
    fixup: list[FixupCommand] = Field(default_factory=list)
    aspects: list[AspectConfig] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_aspects(self) -> Config:
        seen: set[str] = set()
        for aspect in self.aspects:
            if not aspect.id.strip():
                raise ValueError("aspect id must not be empty")
            if aspect.id in seen:
                raise ValueError(f"duplicate aspect id: {aspect.id!r}")
            seen.add(aspect.id)
            if not aspect.prompt.strip():
                raise ValueError(f"aspect {aspect.id!r} must have a non-empty prompt")
            if (
                aspect.max_issues_per_file is not None
                and aspect.max_issues_per_file > self.defaults.max_issues_per_file
            ):
                raise ValueError(
                    f"aspect {aspect.id!r}: max_issues_per_file "
                    f"({aspect.max_issues_per_file}) may not exceed the default "
                    f"({self.defaults.max_issues_per_file})"
                )
        return self


def resolve_config_path(project_root: Path, config_path: Path | None = None) -> Path:
    """Return the config file to load (``<project>/khorek.toml`` by default)."""
    if config_path is None:
        return project_root / "khorek.toml"
    return config_path


def load_config(
    project_root: Path,
    config_path: Path | None = None,
    *,
    require_credentials: bool = True,
) -> Config:
    """Load, validate, and env-override the project configuration.

    ``require_credentials`` adds the fail-fast check that ``api_key_env``
    names an available variable.  Offline commands (e.g. ``khorek traces``)
    pass ``False`` so a missing cloud key never hides their own settings.
    """
    path = resolve_config_path(project_root, config_path)
    try:
        raw = path.read_bytes()
    except FileNotFoundError as exc:
        raise ConfigError(f"config file not found: {path}") from exc
    except OSError as exc:
        raise ConfigError(f"cannot read config file {path}: {exc}") from exc

    try:
        data = tomllib.loads(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ConfigError(f"config file {path} is not valid UTF-8: {exc}") from exc
    except tomllib.TOMLDecodeError as exc:
        raise ConfigError(f"cannot parse config file {path}: {exc}") from exc

    try:
        config = Config.model_validate(data)
    except ValidationError as exc:
        raise ConfigError(_format_validation_error(path, exc)) from exc

    return _apply_env_overrides(config, path, require_credentials=require_credentials)


def _env_overrides() -> dict[str, object]:
    """Collect and parse ``KHOREK_LLM_*`` overrides from the environment."""
    overrides: dict[str, object] = {}

    base_url = os.environ.get(ENV_BASE_URL)
    if base_url is not None:
        overrides["base_url"] = base_url
    model = os.environ.get(ENV_MODEL)
    if model is not None:
        overrides["model"] = model
    raw_temperature = os.environ.get(ENV_TEMPERATURE)
    if raw_temperature is not None:
        raw_temperature = raw_temperature.strip()
        if not raw_temperature:
            overrides["temperature"] = None
        else:
            try:
                overrides["temperature"] = float(raw_temperature)
            except ValueError as exc:
                raise ConfigError(
                    f"{ENV_TEMPERATURE} must be a number, got {raw_temperature!r}"
                ) from exc
    for env, field, parse, expected in _PARSED_OVERRIDES:
        raw = os.environ.get(env)
        if raw is None:
            continue
        try:
            overrides[field] = parse(raw)
        except ValueError as exc:
            raise ConfigError(f"{env} must be {expected}, got {raw!r}") from exc
    reasoning_effort = os.environ.get(ENV_REASONING_EFFORT)
    if reasoning_effort is not None:
        overrides["reasoning_effort"] = reasoning_effort.strip() or None
    return overrides


def _format_validation_error(path: Path, exc: ValidationError) -> str:
    details = []
    for error in exc.errors():
        location = ".".join(str(part) for part in error["loc"])
        message = error["msg"]
        details.append(f"{location}: {message}" if location else message)
    return f"invalid config {path}: " + "; ".join(details)


def _check_api_key_value(env_name: str, value: str) -> None:
    """Fail fast when the key cannot be sent as an HTTP header.

    HTTPX encodes string headers as ASCII, so a non-ASCII value raises an
    uncaught ``UnicodeEncodeError`` deep inside the request.  The error names
    the variable only — never the value, which is a credential.
    """
    try:
        value.encode("ascii")
    except UnicodeEncodeError:
        raise ConfigError(
            f"[llm] api_key_env names {env_name!r}, but its value cannot be sent "
            "as an HTTP header (ASCII only); set the variable to an ASCII key"
        ) from None


def _check_api_key_env(llm: LLMConfig) -> None:
    """Fail fast when the named env var is missing or unusable."""
    env_name = llm.api_key_env
    if env_name is None:
        return
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise ConfigError(
            f"[llm] api_key_env names {env_name!r}, but it is not set or is empty; "
            f"set it or remove api_key_env"
        )
    _check_api_key_value(env_name, value)


def _apply_env_overrides(config: Config, path: Path, *, require_credentials: bool = True) -> Config:
    overrides = _env_overrides()
    llm = config.llm
    if overrides:
        merged = {**llm.model_dump(), **overrides}
        try:
            llm = LLMConfig.model_validate(merged)
        except ValidationError as exc:
            raise ConfigError(_format_validation_error(path, exc)) from exc
    if require_credentials:
        _check_api_key_env(llm)
    return config.model_copy(update={"llm": llm})


def resolve_api_key(config: LLMConfig) -> str | None:
    """Resolve the API key for a client, or ``None`` when none is configured.

    ``api_key_env`` is the only credential source.  Raises :class:`ConfigError`
    when it names an unset variable or a value that cannot be sent as an HTTP
    header.
    """
    env_name = config.api_key_env
    if env_name is None:
        return None
    value = os.environ.get(env_name, "").strip()
    if not value:
        raise ConfigError(f"[llm] api_key_env names {env_name!r}, but it is not set or is empty")
    _check_api_key_value(env_name, value)
    return value


__all__ = [
    "AspectAgentConfig",
    "AspectConfig",
    "AgentsConfig",
    "CommandSpec",
    "Config",
    "ConfigError",
    "DEFAULT_MAX_TOKENS",
    "DEFAULT_REVIEW_MAX_HANDOFFS",
    "DefaultsConfig",
    "ExplorerAgentConfig",
    "FixerAgentConfig",
    "FixupCommand",
    "LLMConfig",
    "ObserveConfig",
    "ReviewerAgentConfig",
    "VerifyCommand",
    "load_config",
    "resolve_api_key",
    "resolve_config_path",
]
