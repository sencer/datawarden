from __future__ import annotations

from typing import TYPE_CHECKING, override

if TYPE_CHECKING:
  from collections.abc import Mapping, Sequence

  from .validators.base import ValidationResult


RETURN_KEY = "return"


class ValidationError(ValueError):
  """Raised when data passed to (or returned from) a validated function is invalid.

  Attributes:
    function: Qualified name of the validated function, if known.
    results: Failed checks keyed by argument name (``"return"`` for the return
      value). Each :class:`~datawarden.ValidationResult` carries a message and,
      when available, a boolean ``mask`` (``False`` marks offending rows/cells).
    details: One human-readable line per failed check.
  """

  __slots__ = ("details", "function", "results")

  def __init__(
    self,
    message: str,
    details: list[str] | None = None,
    results: dict[str, list[ValidationResult]] | None = None,
    *,
    function: str | None = None,
  ) -> None:
    super().__init__(message)
    self.details: list[str] = details or []
    self.results: dict[str, list[ValidationResult]] = results or {}
    self.function = function

  @classmethod
  def from_results(
    cls,
    function: str,
    results: Mapping[str, Sequence[ValidationResult]],
    *,
    with_counts: bool = True,
  ) -> ValidationError:
    details: list[str] = []
    for name, failures in results.items():
      label = "return value" if name == RETURN_KEY else f"argument '{name}'"
      details.extend(
        f" - {label}: {r.get_summary(with_counts=with_counts)}" for r in failures
      )
    return cls(
      f"Validation failed in '{function}'",
      details,
      {name: list(failures) for name, failures in results.items()},
      function=function,
    )

  @property
  def arguments(self) -> list[str]:
    """Names of the arguments that failed (``"return"`` for the return value)."""
    return list(self.results)

  @override
  def __str__(self) -> str:
    msg = super().__str__()
    if self.details:
      return f"{msg}:\n" + "\n".join(self.details)
    return msg

  @override
  def __reduce__(self) -> tuple[object, ...]:
    return (
      _rebuild_validation_error,
      (self.args[0] if self.args else "", self.details, self.results, self.function),
    )


def _rebuild_validation_error(
  message: str,
  details: list[str],
  results: dict[str, list[ValidationResult]],
  function: str | None,
) -> ValidationError:
  return ValidationError(message, details, results, function=function)


class ValidationWarning(UserWarning):
  """Emitted instead of :class:`ValidationError` when ``warn_only`` is enabled."""


class LogicError(ValueError):
  """Raised at decoration time when validators contradict each other."""

  __slots__ = ()
