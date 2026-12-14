"""Runtime configuration.

There is one process-wide default configuration (set from ``DATAWARDEN_*``
environment variables at import time, changed with :func:`set`) and an optional
per-context override installed by :class:`Overrides`. Overrides are stored in a
:class:`~contextvars.ContextVar`, so they are thread- and asyncio-safe, while the
defaults are visible from every thread.
"""

from __future__ import annotations

from contextlib import ContextDecorator
from contextvars import ContextVar
import dataclasses
import importlib.util
import os
from typing import TYPE_CHECKING, TypedDict, Unpack, override

if TYPE_CHECKING:
  from collections.abc import Callable
  from contextvars import Token
  from types import TracebackType


# Numba is an optional dependency (``pip install 'datawarden[numba]'``).
NUMBA_AVAILABLE: bool = importlib.util.find_spec("numba") is not None


class ConfigParams(TypedDict, total=False):
  chunk_size_rows: int | None
  enforce_cow: bool
  fail_fast: bool
  max_workers: int
  numba_threshold: int
  parallel_threshold_rows: int
  skip_validation: bool
  use_numba: bool
  warn_only: bool


@dataclasses.dataclass(frozen=True, slots=True)
class Config:
  """Immutable validation settings. Obtain the active one with :func:`get_config`.

  Attributes:
    skip_validation: Do not validate at all. Functions decorated while this is
      set are returned unwrapped (zero overhead).
    warn_only: Emit a :class:`~datawarden.ValidationWarning` instead of raising.
    fail_fast: Stop at the first failing check and skip computing per-row
      failure counts.
    chunk_size_rows: Validate inputs longer than this in chunks of this many rows.
    use_numba: Allow Numba JIT kernels. Always ``False`` when Numba is not
      installed.
    numba_threshold: Minimum number of rows before Numba kernels are used.
    parallel_threshold_rows: Minimum number of rows before independent checks on
      one argument run in a thread pool.
    max_workers: Thread pool size for parallel checks.
    enforce_cow: Run validation with pandas Copy-on-Write enabled.
  """

  skip_validation: bool = False
  warn_only: bool = False
  fail_fast: bool = False
  chunk_size_rows: int | None = None
  use_numba: bool = True
  numba_threshold: int = 5_000
  parallel_threshold_rows: int = 100_000
  max_workers: int = 4
  enforce_cow: bool = False

  def __post_init__(self) -> None:
    if self.use_numba and not NUMBA_AVAILABLE:
      object.__setattr__(self, "use_numba", False)
    if self.chunk_size_rows is not None and self.chunk_size_rows <= 0:
      raise ValueError(
        f"chunk_size_rows must be a positive integer or None, got {self.chunk_size_rows}"
      )
    if self.max_workers <= 0:
      raise ValueError(f"max_workers must be positive, got {self.max_workers}")
    if self.numba_threshold < 0:
      raise ValueError(f"numba_threshold must be >= 0, got {self.numba_threshold}")
    if self.parallel_threshold_rows < 0:
      raise ValueError(
        f"parallel_threshold_rows must be >= 0, got {self.parallel_threshold_rows}"
      )

  @classmethod
  def from_env(cls) -> Config:
    """Build a configuration from ``DATAWARDEN_*`` environment variables."""
    chunk_size = os.environ.get("DATAWARDEN_CHUNK_SIZE")
    return cls(
      skip_validation=_get_bool("DATAWARDEN_SKIP_VALIDATION", False),
      warn_only=_get_bool("DATAWARDEN_WARN_ONLY", False),
      fail_fast=_get_bool("DATAWARDEN_FAIL_FAST", False),
      chunk_size_rows=int(chunk_size) if chunk_size else None,
      use_numba=_get_bool("DATAWARDEN_USE_NUMBA", True),
      numba_threshold=_get_int("DATAWARDEN_NUMBA_THRESHOLD", 5_000),
      parallel_threshold_rows=_get_int("DATAWARDEN_PARALLEL_THRESHOLD", 100_000),
      max_workers=_get_int("DATAWARDEN_MAX_WORKERS", 4),
      enforce_cow=_get_bool("DATAWARDEN_ENFORCE_COW", False),
    )

  def replace(self, **changes: Unpack[ConfigParams]) -> Config:
    """Return a copy with the given fields changed (results are cached)."""
    if not changes:
      return self
    key = (self, tuple(sorted(changes.items())))
    if (cached := _REPLACE_CACHE.get(key)) is not None:
      return cached
    new = dataclasses.replace(self, **changes)
    if len(_REPLACE_CACHE) >= _MAX_REPLACE_CACHE:
      _REPLACE_CACHE.clear()
    _REPLACE_CACHE[key] = new
    return new


def _getenv[T: (int, bool)](key: str, default: T, cast_func: Callable[[str], T]) -> T:
  if (val := os.environ.get(key)) is not None:
    return cast_func(val)
  return default


def _get_bool(key: str, default: bool) -> bool:
  return _getenv(
    key, default, lambda x: x.strip().lower() in {"1", "true", "yes", "on"}
  )


def _get_int(key: str, default: int) -> int:
  return _getenv(key, default, int)


_MAX_REPLACE_CACHE = 1024
_REPLACE_CACHE: dict[tuple[Config, tuple[tuple[str, object], ...]], Config] = {}

# Process-wide defaults, visible from every thread.
_global_config: Config = Config.from_env()

# Per-context override installed by `Overrides`; None means "use the defaults".
_config_var: ContextVar[Config | None] = ContextVar("datawarden_config", default=None)

# Kept in sync with the effective `skip_validation` of the current context for
# code that reads it directly. Prefer `get_config().skip_validation`.
skip_validation_var: ContextVar[bool] = ContextVar(
  "skip_validation", default=_global_config.skip_validation
)


def get_config() -> Config:
  """Return the configuration in effect for the current thread / task."""
  cfg = _config_var.get()
  return _global_config if cfg is None else cfg


def set(**changes: Unpack[ConfigParams]) -> None:
  """Change the process-wide defaults, e.g. ``datawarden.config.set(warn_only=True)``.

  An active :class:`Overrides` block still takes precedence in its own context.
  """
  global _global_config
  _global_config = _global_config.replace(**changes)
  if _config_var.get() is None:
    _ = skip_validation_var.set(_global_config.skip_validation)


def reset() -> None:
  """Restore defaults from the environment and drop overrides in this context."""
  global _global_config
  _global_config = Config.from_env()
  _ = _config_var.set(None)
  _ = skip_validation_var.set(_global_config.skip_validation)


class Overrides(ContextDecorator):
  """Temporarily change settings for the current thread / task.

  Use as a context manager or as a decorator::

      with Overrides(warn_only=True) as cfg:
          ...

      @Overrides(chunk_size_rows=100_000)
      def load(): ...

  Settings are computed from the configuration in effect when the block is
  entered, so overrides nest naturally.
  """

  __slots__ = ("_changes", "_tokens")

  def __init__(self, **changes: Unpack[ConfigParams]) -> None:
    super().__init__()
    unknown = changes.keys() - ConfigParams.__annotations__.keys()
    if unknown:
      raise TypeError(f"Unknown setting(s): {', '.join(sorted(unknown))}")
    self._changes: ConfigParams = changes
    self._tokens: list[tuple[Token[Config | None], Token[bool]]] = []

  @override
  def _recreate_cm(self) -> Overrides:
    # A fresh instance per decorated call keeps token stacks per thread.
    return Overrides(**self._changes)

  def __enter__(self) -> Config:
    new = get_config().replace(**self._changes)
    self._tokens.append((
      _config_var.set(new),
      skip_validation_var.set(new.skip_validation),
    ))
    return new

  def __exit__(
    self,
    exc_type: type[BaseException] | None,
    exc_val: BaseException | None,
    exc_tb: TracebackType | None,
  ) -> None:
    cfg_token, skip_token = self._tokens.pop()
    skip_validation_var.reset(skip_token)
    _config_var.reset(cfg_token)
