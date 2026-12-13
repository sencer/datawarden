from __future__ import annotations

from abc import ABC, abstractmethod
import datetime
import math
import operator
from typing import TYPE_CHECKING, Any, ClassVar, cast, overload, override

import numpy as np
import pandas as pd

from ..backends.numba import run_numba_validation, run_numba_validation_column_mode
from ..config import get_config
from .base import (
  SUCCESS,
  BaseValidator,
  Priority,
  ValidationResult,
  mask_to_pandas,
)

if TYPE_CHECKING:
  from collections.abc import Callable, Sequence

  import numpy.typing as npt

  from ..common import NumbaContext
  from ..context import ValidationContext

  type NumericType = int | float | npt.NDArray[np.floating[Any]] | pd.Series[float]
  type BooleanResult = bool | npt.NDArray[np.bool_] | pd.Series[bool]


class NumericValidator[T: (pd.Series[float], pd.DataFrame, pd.Index)](
  BaseValidator[T], ABC
):
  __slots__ = ("_pandas_ops", "targets")
  priority = Priority.VECTORIZED

  def __init__(
    self, name: str | None = None, targets: Sequence[str] | None = None
  ) -> None:
    super().__init__(name)
    self.targets = targets
    # Whether masks are computed with pandas operators (datetime-like bounds)
    # instead of NumPy / Numba. Fixed at construction: read on the hot path.
    self._pandas_ops = False

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @abstractmethod
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    """Validate a RangeIndex without materializing it."""

  @override
  @abstractmethod
  def _get_mask_numpy(
    self, data: npt.NDArray[np.floating[Any]]
  ) -> npt.NDArray[np.bool_]:
    """Get boolean mask using NumPy."""

  @staticmethod
  def _check_mask_success(mask: npt.NDArray[np.bool_]) -> bool:
    # High-performance branching: type() is faster than isinstance() for exact matches
    mask_type = type(mask)
    if mask_type is np.ndarray:
      return bool(mask.all())

    if hasattr(mask, "all"):
      # Pandas ExtensionArrays (like BooleanArray) default to skipna=True.
      # We force skipna=False to ensure nulls are treated as failures.
      try:
        res = mask.all(skipna=False)
        # In pandas, True is Success, False or <NA> is Failure.
        return res is True or res is np.True_
      except (TypeError, ValueError):
        # Fallback for types that don't support skipna
        return bool(mask.all())

    return bool(mask)

  @staticmethod
  def _build_error_mask[T: (pd.Series[float], pd.DataFrame, pd.Index)](
    data: T, mask: npt.NDArray[np.bool_]
  ) -> pd.Series[bool] | pd.DataFrame | None:
    if isinstance(data, (pd.Series, pd.DataFrame, pd.Index)):
      return mask_to_pandas(data, mask)
    return None

  def _validate_range_index(self, data: pd.RangeIndex) -> ValidationResult | None:
    try:
      if self._validate_range(data.start, data.stop, data.step, len(data)):
        return SUCCESS
      return ValidationResult(success=False, message=str(self))
    except NotImplementedError:
      return None

  def _validate_numba(self, data: T) -> ValidationResult | None:
    cfg = get_config()
    if not cfg.use_numba or len(data) < cfg.numba_threshold or not self.numba_supported:
      return None

    try:
      if isinstance(data, pd.DataFrame):
        if len(data.columns) > 1:
          raise ValueError("Direct DataFrame validation requires explicit targets")
        col_map = {data.columns[0]: 0}
        success, mask = run_numba_validation_column_mode(
          data, [self], col_map, len(data), cache_obj=self
        )
      else:
        success, mask = run_numba_validation(data, [self], cache_obj=self)

      if success:
        return SUCCESS
      if mask is not None:
        return ValidationResult(
          success=False, message=str(self), mask=self._build_error_mask(data, mask)
        )
    except (RuntimeError, ValueError, TypeError, ImportError, AttributeError):
      pass
    return None

  def _validate_standard(self, data: T) -> ValidationResult:
    try:
      vals = data.values
      if hasattr(vals, "to_numpy"):
        vals = vals.to_numpy()
      mask = self._get_mask_numpy(vals)

      if self._check_mask_success(mask):
        return SUCCESS

      return ValidationResult(
        success=False, message=str(self), mask=self._build_error_mask(data, mask)
      )
    except (AttributeError, NotImplementedError, TypeError, ValueError) as e:
      return self._dtype_failure(data, e)

  def _dtype_failure(self, data: T, error: Exception) -> ValidationResult:
    dtype = getattr(data, "dtype", None) or getattr(data, "dtypes", "?")
    if isinstance(dtype, pd.Series):
      dtype = ", ".join(sorted({str(d) for d in dtype}))
    return ValidationResult(
      success=False,
      message=f"{self}: cannot be applied to data of dtype {dtype} ({error})",
    )

  def _get_mask_pandas(self, data: T) -> npt.NDArray[np.bool_]:
    """Boolean mask computed on the pandas object itself (see ``_pandas_ops``)."""
    raise NotImplementedError

  def _validate_pandas(self, data: T) -> ValidationResult:
    try:
      mask = self._get_mask_pandas(data)
    except (TypeError, ValueError) as e:
      return self._dtype_failure(data, e)
    if mask.all():
      return SUCCESS
    return ValidationResult(
      success=False, message=str(self), mask=mask_to_pandas(data, mask)
    )

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del context
    if self._pandas_ops:
      return self._validate_pandas(data)
    if isinstance(data, pd.RangeIndex):
      res = self._validate_range_index(data)
      if res is not None:
        return res

    res = self._validate_numba(data)
    if res is not None:
      return res

    return self._validate_standard(data)


def format_number(value: object) -> str:
  """Format values as code for messages: 0.0 -> '0', 0.5 -> '0.5', 'a' -> "'a'"."""
  if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:  # noqa: PLR2004
    return str(int(value))
  if isinstance(value, (str, pd.Timestamp, pd.Timedelta)):
    return repr(value)
  return str(value)


def as_temporal(value: object, owner: str) -> pd.Timestamp | pd.Timedelta | None:
  """Normalize a datetime-like value to ``pd.Timestamp`` / ``pd.Timedelta``.

  Returns ``None`` when ``value`` is not datetime-like.
  """
  result: pd.Timestamp | pd.Timedelta
  if isinstance(value, (datetime.timedelta, np.timedelta64)):
    result = pd.Timedelta(value)
  elif isinstance(value, (datetime.date, np.datetime64)):
    result = pd.Timestamp(value)
  else:
    return None
  if pd.isna(result):
    raise ValueError(f"{owner}() value must not be NaT")
  return result


def is_temporal(value: object) -> bool:
  return isinstance(value, (pd.Timestamp, pd.Timedelta))


def is_real_number(value: object) -> bool:
  return isinstance(value, (int, float, np.integer, np.floating)) and not isinstance(
    value, (bool, np.bool_)
  )


def _isna_mask(data: npt.NDArray[Any]) -> npt.NDArray[np.bool_]:
  """Boolean array of missing values across float, int, datetime, object, etc."""
  kind = data.dtype.kind
  if kind == "f":
    return np.isnan(data)
  if kind in "iu":
    return np.zeros(data.shape, dtype=np.bool_)
  return np.asarray(pd.isna(data), dtype=np.bool_)


# Max targets for smart negation of N-ary comparisons
MAX_SMART_NEGATION_TARGETS = 2


class ComparisonValidator[T: (pd.Series[float], pd.DataFrame, pd.Index)](
  NumericValidator[T], ABC
):
  """Compare values against a scalar, or chain-compare DataFrame columns.

  ``Gt(0)`` checks every value is ``> 0``. ``Gt("a", "b", "c")`` checks
  ``a > b`` and ``b > c`` row by row. The value may also be datetime-like:
  ``Ge(pd.Timestamp("2020-01-01"))``, ``Le(pd.Timedelta("1h"))``.
  """

  __slots__ = ("value",)
  value: float | pd.Timestamp | pd.Timedelta | None
  op_str: ClassVar[str]
  numeric_only: ClassVar[bool] = True

  @overload
  def __init__(self, value: float, /) -> None: ...

  @overload
  def __init__(self, column: str, other: str, /, *more_columns: str) -> None: ...

  def __init__(self, *args: object) -> None:
    super().__init__()
    name = type(self).__name__
    if not args:
      raise TypeError(f"{name}() needs a value, or two or more column names")
    if len(args) > 1:
      if not all(isinstance(a, str) for a in args):
        raise TypeError(
          f"{name}({', '.join(map(repr, args))}): the multi-argument form "
          + "compares columns and takes column names only"
        )
      self.targets = cast("tuple[str, ...]", args)
      self.value = None
      return

    (value,) = args
    self.targets = None
    real = is_real_number(value)
    if not real and (temporal := as_temporal(value, name)) is not None:
      self.value = temporal
      self._pandas_ops = True
      return
    if self.numeric_only:
      if isinstance(value, str):
        raise TypeError(
          f"{name}({value!r}): to compare columns pass two or more column "
          + f"names, e.g. {name}({value!r}, 'other')"
        )
      if not real:
        raise TypeError(
          f"{name}() expects a real number, Timestamp or Timedelta, "
          + f"got {type(value).__name__}"
        )
      value = float(cast("float", value))
    if isinstance(value, (float, np.floating)) and math.isnan(float(value)):
      raise ValueError(f"{name}() value must not be NaN; use IsNaN or NotNaN")
    self.value = cast("float", value)  # any value for Eq / Ne

  @property
  @override
  def numba_supported(self) -> bool:
    return self.targets is not None or is_real_number(self.value)

  def _compare(self, a: NumericType, b: NumericType) -> BooleanResult:
    return cast("BooleanResult", _OPERATORS[self.op_str](a, b))

  @override
  def _get_mask_pandas(self, data: T) -> npt.NDArray[np.bool_]:
    mask = np.asarray(self._compare(data, self.value), dtype=np.bool_)  # pyright: ignore[reportArgumentType]
    if self.op_str == "!=":  # NaT != x is True in pandas; missing values fail
      mask &= ~np.asarray(pd.isna(data), dtype=np.bool_)
    return mask

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length == 0:
      return True
    last = start + (length - 1) * step
    return bool(self._compare(start, self.value)) and bool(  # pyright: ignore[reportArgumentType]
      self._compare(last, self.value)  # pyright: ignore[reportArgumentType]
    )

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    if not is_real_number(self.value):
      raise TypeError(f"Numba acceleration needs a numeric value, got {self.value!r}")
    parts.append(f"({target} {self.op_str} {self.value!r})")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if self.targets is None and not self._pandas_ops:
      return cast("npt.NDArray[np.bool_]", self._compare(data, self.value))  # pyright: ignore[reportArgumentType]
    raise NotImplementedError("column and datetime comparisons use pandas")

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    """Build column-mode Numba expression for multi-column comparison.

    For Ge('a', 'b'), generates: (arr[i] >= arr[i + n_rows * 1])
    """
    if self.targets is None:
      parts.append(f"({arr_name}[{idx_name}] {self.op_str} {self.value!r})")
      return

    parts.append("(")
    for i in range(1, len(self.targets)):
      if i > 1:
        parts.append(" and ")
      offset_a = ctx.col_offset(self.targets[i - 1])
      offset_b = ctx.col_offset(self.targets[i])
      parts.append(
        f"({arr_name}[{idx_name}{offset_a}] {self.op_str} {arr_name}[{idx_name}{offset_b}])"
      )
    parts.append(")")

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    if self.targets is None:
      return super().validate(data, context)

    if not isinstance(data, pd.DataFrame):
      return ValidationResult(
        success=False, message=f"{self}: compares columns and requires a DataFrame"
      )

    missing = [t for t in self.targets if t not in data.columns]
    if missing:
      return ValidationResult(
        success=False, message=f"{self}: missing columns {missing}"
      )

    cfg = get_config()
    n_rows = len(data)
    if cfg.use_numba and n_rows >= cfg.numba_threshold:
      res = self._validate_columns_numba(data, n_rows)
      if res is not None:
        return res

    # Ge("a", "b", "c") validates a >= b AND b >= c
    mask_result = self._compare_columns(data)

    if bool(mask_result.all()):
      return SUCCESS
    return ValidationResult(success=False, message=str(self), mask=mask_result)

  def _compare_columns(self, data: pd.DataFrame) -> pd.Series[bool]:
    assert self.targets is not None  # noqa: S101
    mask_result: pd.Series[bool] = pd.Series(True, index=data.index)
    for i in range(1, len(self.targets)):
      mask_result &= self._compare(data[self.targets[i - 1]], data[self.targets[i]])  # pyright: ignore[reportArgumentType]
    return mask_result

  def _validate_columns_numba(
    self, data: pd.DataFrame, n_rows: int
  ) -> ValidationResult | None:
    assert self.targets is not None  # noqa: S101
    try:
      cols_list = list(data.columns)
      col_map = {col: cols_list.index(col) for col in self.targets}
      success, mask = run_numba_validation_column_mode(
        data, [self], col_map, n_rows, cache_obj=self
      )
    except (
      RuntimeError,
      ValueError,
      TypeError,
      ImportError,
      AttributeError,
      NotImplementedError,
    ):
      return None
    if success:
      return SUCCESS
    if mask is None:
      return ValidationResult(success=False, message=str(self))
    pd_mask: pd.Series[bool] = pd.Series(mask, index=data.index, copy=False)
    return ValidationResult(success=False, message=str(self), mask=pd_mask)

  def _negated[V: ComparisonValidator[Any]](self, cls: type[V]) -> V | BaseValidator[T]:
    if self.targets is None:
      return cls(self.value)
    if len(self.targets) == MAX_SMART_NEGATION_TARGETS:
      return cls(*self.targets)
    return super().negate()

  @override
  def __str__(self) -> str:
    name = type(self).__name__
    if self.targets is None:
      return f"{name}({format_number(self.value)})"
    return f"{name}({', '.join(map(repr, self.targets))})"


class Gt[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``> value`` (or ``col1 > col2 > ...``)."""

  __slots__ = ()
  op_str = ">"

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Le)


class Ge[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``>= value`` (or ``col1 >= col2 >= ...``)."""

  __slots__ = ()
  op_str = ">="

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Lt)


class Lt[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``< value`` (or ``col1 < col2 < ...``)."""

  __slots__ = ()
  op_str = "<"

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Ge)


class Le[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``<= value`` (or ``col1 <= col2 <= ...``)."""

  __slots__ = ()
  op_str = "<="

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Gt)


class Eq[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``== value`` (any type), or ``col1 == col2 == ...``."""

  __slots__ = ()
  op_str = "=="
  numeric_only = False

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length == 0:
      return True
    if not is_real_number(self.value):
      return False
    return (length == 1 or step == 0) and start == self.value

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Ne)


class Ne[T: (pd.Series[float], pd.DataFrame, pd.Index)](ComparisonValidator[T]):
  """All values ``!= value`` (any type), or ``col1 != col2 != ...`` (NaN fails)."""

  __slots__ = ()
  op_str = "!="
  numeric_only = False

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    if not is_real_number(self.value):
      raise TypeError(f"Numba acceleration needs a numeric value, got {self.value!r}")
    parts.append(f"(({target} != {self.value!r}) and (not np.isnan({target})))")

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    if self.targets is None:
      elem = f"{arr_name}[{idx_name}]"
      parts.append(f"(({elem} != {self.value!r}) and (not np.isnan({elem})))")
      return
    parts.append("(")
    for i in range(1, len(self.targets)):
      if i > 1:
        parts.append(" and ")
      a = f"{arr_name}[{idx_name}{ctx.col_offset(self.targets[i - 1])}]"
      b = f"{arr_name}[{idx_name}{ctx.col_offset(self.targets[i])}]"
      parts.append(f"(({a} != {b}) and (not np.isnan({a})) and (not np.isnan({b})))")
    parts.append(")")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if self.targets is None and not self._pandas_ops:
      return cast("npt.NDArray[np.bool_]", (data != self.value) & ~_isna_mask(data))
    raise NotImplementedError("column and datetime comparisons use pandas")

  @override
  def _compare_columns(self, data: pd.DataFrame) -> pd.Series[bool]:
    assert self.targets is not None  # noqa: S101
    mask_result = super()._compare_columns(data)
    for col in self.targets:
      mask_result &= data[col].notna()
    return mask_result

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length == 0 or not is_real_number(self.value):
      return True
    value = cast("float", self.value)
    last = start + (length - 1) * step
    lo, hi = min(start, last), max(start, last)
    if not lo <= value <= hi:
      return True
    return step == 0 or (value - start) % step != 0

  @override
  def negate(self) -> BaseValidator[T]:
    return self._negated(Eq)


_OPERATORS: dict[str, Callable[[object, object], object]] = {
  ">": operator.gt,
  ">=": operator.ge,
  "<": operator.lt,
  "<=": operator.le,
  "==": operator.eq,
  "!=": operator.ne,
}


class IsNaN[T: (pd.Series[float], pd.DataFrame, pd.Index)](NumericValidator[T]):
  __slots__ = ()

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    return False

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    parts.append(f"np.isnan({target})")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    return _isna_mask(data)

  @override
  def __str__(self) -> str:
    return "IsNaN"

  @override
  def negate(self) -> NumericValidator[T]:
    return NotNaN()


class NotNaN[T: (pd.Series[float], pd.DataFrame, pd.Index)](NumericValidator[T]):
  __slots__ = ()

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    return True

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    parts.append(f"not np.isnan({target})")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    return ~_isna_mask(data)

  @override
  def negate(self) -> NumericValidator[T]:
    return IsNaN()

  @override
  def __str__(self) -> str:
    return "NotNaN"


class Positive[T: (pd.Series[float], pd.DataFrame, pd.Index)](Gt[T]):
  __slots__ = ()

  def __init__(self) -> None:
    super().__init__(0)

  @override
  def negate(self) -> NonPositive[T]:
    return NonPositive()

  @override
  def __str__(self) -> str:
    return "Positive"


class NonPositive[T: (pd.Series[float], pd.DataFrame, pd.Index)](Le[T]):
  __slots__ = ()

  def __init__(self) -> None:
    super().__init__(0)

  @override
  def negate(self) -> Positive[T]:
    return Positive()

  @override
  def __str__(self) -> str:
    return "NonPositive"


class Negative[T: (pd.Series[float], pd.DataFrame, pd.Index)](Lt[T]):
  __slots__ = ()

  def __init__(self) -> None:
    super().__init__(0)

  @override
  def negate(self) -> NonNegative[T]:
    return NonNegative()

  @override
  def __str__(self) -> str:
    return "Negative"


class NonNegative[T: (pd.Series[float], pd.DataFrame, pd.Index)](Ge[T]):
  __slots__ = ()

  def __init__(self) -> None:
    super().__init__(0)

  @override
  def negate(self) -> Negative[T]:
    return Negative()

  @override
  def __str__(self) -> str:
    return "NonNegative"


class Finite[T: (pd.Series[float], pd.DataFrame, pd.Index)](NumericValidator[T]):
  __slots__ = ()

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    return True

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    parts.append(f"np.isfinite({target})")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    return np.isfinite(data)

  @override
  def __str__(self) -> str:
    return "Finite"

  @override
  def negate(self) -> Infinite[T]:
    # Natural negations keep rejecting NaN; `Not(Finite)` also accepts it.
    return Infinite()


class Infinite[T: (pd.Series[float], pd.DataFrame, pd.Index)](NumericValidator[T]):
  __slots__ = ()

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    return False

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    parts.append(f"np.isinf({target})")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    return np.isinf(data)

  @override
  def __str__(self) -> str:
    return "Infinite"

  @override
  def negate(self) -> Finite[T]:
    return Finite()
