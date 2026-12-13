from __future__ import annotations

from abc import ABC
import math
from typing import TYPE_CHECKING, Any, ClassVar, Literal, cast, override

import numpy as np
import pandas as pd

from ..common import PandasLike
from .base import SUCCESS, BaseValidator, Priority, ValidationResult, mask_to_pandas
from .numeric import (
  NumericValidator,
  as_temporal,
  format_number,
  is_real_number,
  is_temporal,
)

if TYPE_CHECKING:
  from collections.abc import Callable, Iterable

  import numpy.typing as npt

  from ..context import ValidationContext

type PredicateResult = (
  bool
  | np.ndarray[tuple[int, ...], np.dtype[np.bool_]]
  | pd.Series[bool]
  | pd.DataFrame
)


def _all_true_no_na(mask: PredicateResult) -> bool:
  if isinstance(mask, (pd.Series, pd.DataFrame)):
    valid_mask = mask.notna() & mask
    return bool(valid_mask.to_numpy(dtype=bool).all())

  arr = np.asarray(mask)
  if arr.shape == ():
    value = arr.item()
    return not bool(pd.isna(value)) and bool(value)

  if np.asarray(pd.isna(arr)).any():
    return False
  return bool(arr.all())


class Is[T: PandasLike](BaseValidator[T]):
  __slots__ = ("predicate",)
  priority = Priority.DEFAULT

  def __init__(
    self,
    predicate: Callable[[T], PredicateResult],
    /,
    name: str | None = None,
  ) -> None:
    super().__init__(name or getattr(predicate, "__name__", str(predicate)))
    self.predicate = predicate

  @property
  @override
  def numba_supported(self) -> bool:
    return False

  @property
  @override
  def chunkable(self) -> bool:
    return False

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    try:
      res = self.predicate(data)
    except Exception as e:  # noqa: BLE001 (User predicate can raise anything)
      return ValidationResult(
        success=False, message=f"{self}: raised {type(e).__name__}: {e}"
      )

    # Handle numpy array / pandas object
    if hasattr(res, "all"):
      if _all_true_no_na(res):
        return SUCCESS
      # res should be a mask here
      if isinstance(res, (pd.Series, pd.DataFrame)):
        return ValidationResult(success=False, message=str(self), mask=res)
      return ValidationResult(success=False, message=str(self))

    if res is True or res is np.True_:
      return SUCCESS

    return ValidationResult(success=False, message=str(self))

  @override
  def __str__(self) -> str:
    return f"Is({self.name})"


class Rows(BaseValidator[pd.DataFrame]):
  __slots__ = ("predicate",)
  priority = Priority.SLOW

  def __init__(
    self, predicate: Callable[[pd.Series[float]], bool], /, name: str | None = None
  ) -> None:
    super().__init__(name or getattr(predicate, "__name__", str(predicate)))
    self.predicate = predicate

  @property
  @override
  def numba_supported(self) -> bool:
    return False

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @override
  def validate(
    self, data: pd.DataFrame, context: ValidationContext
  ) -> ValidationResult:
    del context  # Unused
    try:
      # Result of apply along axis 1 is a Series of results (usually bools)
      mask: pd.Series[bool] = data.apply(self.predicate, axis=1)
    except Exception as e:  # noqa: BLE001 (User predicate can raise anything)
      return ValidationResult(
        success=False, message=f"{self}: raised {type(e).__name__}: {e}"
      )

    if _all_true_no_na(mask):
      return SUCCESS
    return ValidationResult(success=False, message=str(self), mask=mask)

  @override
  def __str__(self) -> str:
    return f"Rows({self.name})"


type Inclusive = Literal["both", "neither", "left", "right"]
_INCLUSIVE_MODES: dict[str, tuple[bool, bool]] = {
  # mode: (lower bound included, upper bound included)
  "both": (True, True),
  "neither": (False, False),
  "left": (True, False),
  "right": (False, True),
}


class _IntervalValidator[T: (pd.Series[float], pd.DataFrame, pd.Index)](
  NumericValidator[T], ABC
):
  """Shared logic for :class:`Between` and :class:`Outside`.

  ``inclusive`` describes the interval ``lower .. upper`` exactly like pandas'
  ``Series.between``: ``"both"`` means ``[lower, upper]``, ``"left"`` means
  ``[lower, upper)``, and so on. Bounds are numbers, or both datetime-like
  (``pd.Timestamp`` / ``pd.Timedelta`` and their standard-library equivalents).
  """

  __slots__ = ("inclusive", "lower", "upper")
  inside: ClassVar[bool]

  def __init__(
    self,
    lower: float | pd.Timestamp | pd.Timedelta,
    upper: float | pd.Timestamp | pd.Timedelta,
    /,
    inclusive: Inclusive = "both",
  ) -> None:
    super().__init__()
    name = type(self).__name__
    if inclusive not in _INCLUSIVE_MODES:
      raise ValueError(
        f"{name}: inclusive must be one of {sorted(_INCLUSIVE_MODES)}, got {inclusive!r}"
      )
    lo_t, hi_t = as_temporal(lower, name), as_temporal(upper, name)
    if lo_t is not None or hi_t is not None:
      if lo_t is None or hi_t is None or type(lo_t) is not type(hi_t):
        raise TypeError(
          f"{name}() bounds must both be numbers, both timestamps or both "
          + f"timedeltas, got {type(lower).__name__} and {type(upper).__name__}"
        )
      lower, upper = lo_t, hi_t
    elif not is_real_number(lower) or not is_real_number(upper):
      raise TypeError(
        f"{name}() expects real numbers (or timestamps) for lower and upper, "
        + f"got {type(lower).__name__} and {type(upper).__name__}"
      )
    elif math.isnan(cast("float", lower)) or math.isnan(cast("float", upper)):
      raise ValueError(f"{name}() bounds must not be NaN")
    if lower > upper:  # pyright: ignore[reportOperatorIssue]
      raise ValueError(
        f"{name}: lower ({format_number(lower)}) must not exceed upper "
        + f"({format_number(upper)})"
      )
    self.lower: float | pd.Timestamp | pd.Timedelta = lower
    self.upper: float | pd.Timestamp | pd.Timedelta = upper
    self.inclusive: Inclusive = inclusive
    self._pandas_ops = is_temporal(lower)

  @property
  @override
  def numba_supported(self) -> bool:
    return not self._pandas_ops

  @override
  def _get_mask_pandas(self, data: T) -> npt.NDArray[np.bool_]:
    inside = np.asarray(self._in_interval(data), dtype=np.bool_)
    if self.inside:
      return inside
    return ~inside & ~np.asarray(pd.isna(data), dtype=np.bool_)

  def _ops(self) -> tuple[str, str]:
    """Operators for ``value <op> lower`` and ``value <op> upper`` inside the interval."""
    left, right = _INCLUSIVE_MODES[self.inclusive]
    return (">=" if left else ">"), ("<=" if right else "<")

  def _in_interval(self, data: Any) -> Any:  # noqa: ANN401
    lo_op, hi_op = self._ops()
    lo = data >= self.lower if lo_op == ">=" else data > self.lower
    hi = data <= self.upper if hi_op == "<=" else data < self.upper
    return lo & hi

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if self._pandas_ops:
      raise NotImplementedError("datetime bounds use pandas")
    inside = self._in_interval(data)
    if self.inside:
      return inside
    return ~inside & ~np.isnan(data)

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length == 0:
      return True
    last = start + (length - 1) * step
    if self.inside:
      return bool(self._in_interval(start)) and bool(self._in_interval(last))
    # Every value must be outside: the whole range lies on one side.
    lo, hi = min(start, last), max(start, last)
    lo_op, hi_op = self._ops()
    lower, upper = cast("float", self.lower), cast("float", self.upper)
    below = hi < lower if lo_op == ">=" else hi <= lower
    above = lo > upper if hi_op == "<=" else lo >= upper
    return below or above

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    lo_op, hi_op = self._ops()
    inside = (
      f"(({target} {lo_op} {self.lower!r}) and ({target} {hi_op} {self.upper!r}))"
    )
    if self.inside:
      parts.append(inside)
    else:
      parts.append(f"((not {inside}) and (not np.isnan({target})))")

  @override
  def __str__(self) -> str:
    args = f"{format_number(self.lower)}, {format_number(self.upper)}"
    if self.inclusive != "both":
      args += f", inclusive={self.inclusive!r}"
    return f"{type(self).__name__}({args})"


class Between[T: (pd.Series[float], pd.DataFrame, pd.Index)](_IntervalValidator[T]):
  """All values within ``lower .. upper`` (``inclusive`` as in ``Series.between``)."""

  __slots__ = ()
  inside = True

  @override
  def negate(self) -> Outside[T]:
    return Outside(self.lower, self.upper, inclusive=self.inclusive)


class Outside[T: (pd.Series[float], pd.DataFrame, pd.Index)](_IntervalValidator[T]):
  """All values outside the interval ``lower .. upper``; the exact opposite of
  ``Between(lower, upper, inclusive=...)`` (NaN still fails)."""

  __slots__ = ()
  inside = False

  @override
  def negate(self) -> Between[T]:
    return Between(self.lower, self.upper, inclusive=self.inclusive)


class _MembershipValidator[T: PandasLike](BaseValidator[T], ABC):
  __slots__ = ("values",)
  members_allowed: ClassVar[bool]

  def __init__(self, *values: object) -> None:
    super().__init__()
    # Accept both OneOf("a", "b") and OneOf(["a", "b"]).
    if len(values) == 1 and isinstance(values[0], (list, tuple, set, frozenset)):
      values = tuple(cast("Iterable[object]", values[0]))
    if not values:
      raise TypeError(f"{type(self).__name__}() needs at least one value")
    self.values: tuple[object, ...] = values

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    isin = data.isin(self.values)
    mask: npt.NDArray[np.bool_] = np.asarray(isin, dtype=np.bool_)
    if not self.members_allowed:
      notna = np.asarray(data.notna(), dtype=np.bool_)
      mask = ~mask & notna

    if mask.all():
      return SUCCESS

    return ValidationResult(
      success=False, message=str(self), mask=mask_to_pandas(data, mask)
    )

  @override
  def __str__(self) -> str:
    return f"{type(self).__name__}({', '.join(map(repr, self.values))})"


class OneOf[T: PandasLike](_MembershipValidator[T]):
  """All values are one of ``values``: ``OneOf("buy", "sell")``."""

  __slots__ = ()
  members_allowed = True

  @override
  def negate(self) -> NotOneOf[T]:
    return NotOneOf(*self.values)


class NotOneOf[T: PandasLike](_MembershipValidator[T]):
  """No value is one of ``values``."""

  __slots__ = ()
  members_allowed = False

  @override
  def negate(self) -> OneOf[T]:
    return OneOf(*self.values)
