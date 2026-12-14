"""Declarative, JIT-accelerated validation for pandas using type annotations."""

from . import config
from .config import Config, Overrides, get_config
from .context import ValidationContext
from .core import Validated, check, validate
from .exceptions import LogicError, ValidationError, ValidationWarning
from .validators import (
  And,
  BaseValidator,
  Between,
  Column,
  Columns,
  Datetime,
  Dtype,
  Empty,
  Eq,
  Fail,
  Finite,
  Ge,
  Gt,
  Index,
  Infinite,
  Is,
  IsNaN,
  Le,
  Lt,
  MaxDiff,
  MaxGap,
  MinDiff,
  MonoDown,
  MonoUp,
  Ne,
  Negative,
  NonNegative,
  NonPositive,
  Not,
  NotEmpty,
  NoTimeGaps,
  NotNaN,
  NotOneOf,
  OneOf,
  Or,
  Outside,
  Pass,
  Positive,
  Rows,
  Shape,
  Unique,
  ValidationResult,
)

__version__ = "0.2.1"

__all__ = [
  "And",
  "BaseValidator",
  "Between",
  "Column",
  "Columns",
  "Config",
  "Datetime",
  "Dtype",
  "Empty",
  "Eq",
  "Fail",
  "Finite",
  "Ge",
  "Gt",
  "Index",
  "Infinite",
  "Is",
  "IsNaN",
  "Le",
  "LogicError",
  "Lt",
  "MaxDiff",
  "MaxGap",
  "MinDiff",
  "MonoDown",
  "MonoUp",
  "Ne",
  "Negative",
  "NoTimeGaps",
  "NonNegative",
  "NonPositive",
  "Not",
  "NotEmpty",
  "NotNaN",
  "NotOneOf",
  "OneOf",
  "Or",
  "Outside",
  "Overrides",
  "Pass",
  "Positive",
  "Rows",
  "Shape",
  "Unique",
  "Validated",
  "ValidationContext",
  "ValidationError",
  "ValidationResult",
  "ValidationWarning",
  "__version__",
  "check",
  "config",
  "get_config",
  "validate",
]


def __getattr__(name: str) -> object:
  if name == "NotIsNaN":
    import warnings  # noqa: PLC0415

    warnings.warn(
      "NotIsNaN is deprecated; use NotNaN", DeprecationWarning, stacklevel=2
    )
    return NotNaN
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
