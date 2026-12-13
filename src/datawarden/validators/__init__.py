import warnings

from ..common import PandasLike
from .base import (
  SUCCESS,
  And,
  BaseValidator,
  Fail,
  Not,
  Or,
  Pass,
  Priority,
  ValidationResult,
)
from .numeric import (
  Eq,
  Finite,
  Ge,
  Gt,
  Infinite,
  IsNaN,
  Le,
  Lt,
  Ne,
  Negative,
  NonNegative,
  NonPositive,
  NotNaN,
  NumericValidator,
  Positive,
)
from .sequence import MaxDiff, MaxGap, MinDiff, MonoDown, MonoUp, NoTimeGaps, Unique
from .structural import (
  Column,
  Columns,
  Datetime,
  Dtype,
  Empty,
  Index,
  IsInstance,
  NotEmpty,
  Shape,
)
from .value import Between, Is, NotOneOf, OneOf, Outside, Rows

__all__ = [
  "SUCCESS",
  "And",
  "BaseValidator",
  "Between",
  "Column",
  "Columns",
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
  "IsInstance",
  "IsNaN",
  "Le",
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
  "NumericValidator",
  "OneOf",
  "Or",
  "Outside",
  "PandasLike",
  "Pass",
  "Positive",
  "Priority",
  "Rows",
  "Shape",
  "Unique",
  "ValidationResult",
]


def __getattr__(name: str) -> object:
  if name == "NotIsNaN":
    warnings.warn(
      "NotIsNaN is deprecated; use NotNaN", DeprecationWarning, stacklevel=2
    )
    return NotNaN
  raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
