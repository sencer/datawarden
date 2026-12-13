from __future__ import annotations

from types import UnionType
from typing import TYPE_CHECKING, Any, Union, cast, get_args, get_origin, override

import numpy as np
import pandas as pd

from ..common import PandasLike
from .base import (
  SUCCESS,
  And,
  BaseValidator,
  Pass,
  Priority,
  ValidationResult,
  describe_validators,
  ensure_instance,
  wrap_message,
)

if TYPE_CHECKING:
  from collections.abc import Iterable

  import numpy.typing as npt

  from ..common import NumbaContext
  from ..context import ValidationContext

DIM_2D = 2


def _flatten_types(tp: object) -> tuple[type, ...]:
  """Flatten a type hint into classes usable with isinstance().

  ``pd.Series[float]`` -> ``pd.Series``; ``A | B`` -> ``(A, B)``; ``Any`` and
  other hints that cannot be checked at runtime -> ``(object,)``.
  """
  if tp is None:
    return (type(None),)
  origin = get_origin(tp)
  if origin is Union or origin is UnionType:
    return tuple(t for arg in get_args(tp) for t in _flatten_types(arg))
  if origin is not None:
    return _flatten_types(origin)
  if isinstance(tp, type):
    return (tp,)
  return (object,)


def _type_name(tp: object) -> str:
  if not isinstance(tp, type):
    return str(tp)
  module = tp.__module__.split(".")[0]
  return tp.__qualname__ if module == "builtins" else f"{module}.{tp.__qualname__}"


class IsInstance[T](BaseValidator[PandasLike]):
  """The value is an instance of ``type_`` (a class, union or generic alias).

  Following the numeric tower of PEP 484, ``float`` also accepts integers
  (but not ``bool``).
  """

  __slots__ = ("_accepted", "_reject_bool", "type_")
  priority = Priority.STRUCTURAL
  precondition = True

  def __init__(self, type_: type[T], /) -> None:
    super().__init__()
    self.type_ = type_
    explicit = _flatten_types(type_)
    accepted = explicit
    if float in explicit:
      accepted = (*explicit, int, np.integer)
    self._accepted = accepted
    self._reject_bool = float in explicit and not ({bool, int} & set(explicit))

  def accepts(self, data: object) -> bool:
    return isinstance(data, self._accepted) and not (
      self._reject_bool and isinstance(data, (bool, np.bool_))
    )

  @override
  def validate(self, data: PandasLike, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    if self.accepts(data):
      return SUCCESS
    return ValidationResult(
      success=False,
      message=f"Expected {self._describe()}, got {_type_name(type(data))}",
    )

  def _describe(self) -> str:
    origin = get_origin(self.type_)
    if origin is Union or origin is UnionType:
      return " | ".join(_type_name(a) for a in get_args(self.type_))
    return _type_name(self.type_)

  @override
  def __str__(self) -> str:
    return f"IsInstance({self._describe()})"


class Columns(And[pd.DataFrame]):
  """Apply the same validators to each of several columns."""

  __slots__ = ()

  def __init__(
    self,
    names: Iterable[str],
    /,
    *validators: BaseValidator[pd.Series[float]]
    | type[BaseValidator[pd.Series[float]]],
  ) -> None:
    if isinstance(names, str):
      raise TypeError(
        f"Columns() takes a list of column names, got the string {names!r}; "
        + f"use Column({names!r}, ...) for a single column"
      )
    cols: list[Column[pd.DataFrame]] = [
      Column[pd.DataFrame](name, *validators) for name in names
    ]
    if not cols:
      raise TypeError("Columns() requires at least one column name")
    super().__init__(*cols)


type DtypeSupported = pd.Series | pd.DataFrame | pd.Index


class Dtype(BaseValidator[DtypeSupported]):
  """The data (every column, for a DataFrame) has the given dtype."""

  __slots__ = ("dtype",)
  priority = Priority.STRUCTURAL
  precondition = True

  def __init__(self, dtype: object, /) -> None:
    super().__init__()
    # pandas_dtype also understands extension dtypes ("category", "Int64", ...).
    self.dtype: np.dtype[Any] | pd.api.extensions.ExtensionDtype = (
      pd.api.types.pandas_dtype(cast("npt.DTypeLike", dtype))
    )

  @property
  @override
  def numba_supported(self) -> bool:
    return False

  @property
  @override
  def numba_fusable(self) -> bool:
    return False

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Dtype is usually checked upfront, inside Numba loop it's a no-op
    parts.append("True")

  def matches(self, dtype: object) -> bool:
    # The name comparison makes Dtype("category") match any categorical dtype.
    return pd.api.types.is_dtype_equal(dtype, self.dtype) or str(dtype) == str(
      self.dtype
    )

  @override
  def validate(
    self, data: DtypeSupported, context: ValidationContext
  ) -> ValidationResult:
    del context  # Unused
    if not isinstance(data, pd.DataFrame):
      if self.matches(data.dtype):
        return SUCCESS
      return ValidationResult(success=False, message=f"{self}: got {data.dtype}")

    failed = {str(c): str(t) for c, t in data.dtypes.items() if not self.matches(t)}
    if failed:
      return ValidationResult(
        success=False, message=f"{self}: columns with other dtypes {failed}"
      )
    return SUCCESS

  @override
  def __str__(self) -> str:
    return f"Dtype({self.dtype})"


class Datetime(Dtype):
  """Datetime data of any resolution (ns, us, ms, s), timezone-aware or naive."""

  __slots__ = ()

  def __init__(self) -> None:
    super().__init__("datetime64[ns]")

  @override
  def matches(self, dtype: object) -> bool:
    return pd.api.types.is_datetime64_any_dtype(dtype)

  @override
  def __str__(self) -> str:
    return "Datetime"


class Shape(BaseValidator["pd.Series[float] | pd.DataFrame"]):
  """Exact number of rows and/or columns (``None`` means any)."""

  __slots__ = ("cols", "rows")
  priority = Priority.STRUCTURAL
  precondition = True

  def __init__(self, rows: int | None = None, cols: int | None = None) -> None:
    super().__init__()
    if rows is not None and rows < 0:
      raise ValueError(f"Shape: rows must be >= 0, got {rows}")
    if cols is not None and cols < 0:
      raise ValueError(f"Shape: cols must be >= 0, got {cols}")
    self.rows = rows
    self.cols = cols

  @override
  def validate(
    self, data: pd.Series[float] | pd.DataFrame, context: ValidationContext
  ) -> ValidationResult:
    del context  # Unused
    shape = data.shape
    current_rows = shape[0]
    if self.rows is not None and current_rows != self.rows:
      return ValidationResult(success=False, message=f"{self}: got {current_rows} rows")

    if self.cols is not None:
      if len(shape) < DIM_2D:
        return ValidationResult(
          success=False, message=f"{self}: data is one-dimensional"
        )
      current_cols = shape[1]
      if current_cols != self.cols:
        return ValidationResult(
          success=False, message=f"{self}: got {current_cols} columns"
        )

    return SUCCESS

  @property
  @override
  def chunkable(self) -> bool:
    return self.rows is None

  @override
  def __str__(self) -> str:
    args = [
      f"{k}={v}" for k, v in (("rows", self.rows), ("cols", self.cols)) if v is not None
    ]
    return f"Shape({', '.join(args)})"


class NotEmpty(BaseValidator[PandasLike]):
  __slots__ = ()
  priority = Priority.STRUCTURAL

  @property
  @override
  def chunkable(self) -> bool:
    return False

  @override
  def validate(self, data: PandasLike, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    if len(data) > 0:
      return SUCCESS
    return ValidationResult(success=False, message=f"{self}: data is empty")

  @override
  def negate(self) -> Empty:
    return Empty()

  @override
  def __str__(self) -> str:
    return "NotEmpty"


class Empty(BaseValidator[PandasLike]):
  __slots__ = ()
  priority = Priority.STRUCTURAL

  @property
  @override
  def chunkable(self) -> bool:
    return False

  @override
  def validate(self, data: PandasLike, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    if len(data) == 0:
      return SUCCESS
    return ValidationResult(success=False, message=f"{self}: got {len(data)} rows")

  @override
  def negate(self) -> NotEmpty:
    return NotEmpty()

  @override
  def __str__(self) -> str:
    return "Empty"


class Index(BaseValidator["pd.Series[float] | pd.DataFrame"]):
  __slots__ = ("validator",)
  priority = Priority.STRUCTURAL

  def __init__(
    self,
    *validators: BaseValidator[Any] | type[BaseValidator[Any]],
  ) -> None:
    super().__init__()
    # Clone validators to ensure state isolation (Prototype Pattern)
    cloned: list[BaseValidator[pd.Index]] = [
      ensure_instance(v).clone() for v in validators
    ]
    if not cloned:
      self.validator: BaseValidator[pd.Index] = Pass()
    elif len(cloned) == 1:
      self.validator = cloned[0]
    else:
      self.validator = And(*cloned)
    self.complexity = self.validator.complexity

  @property
  @override
  def numba_supported(self) -> bool:
    return False

  @property
  @override
  def numba_fusable(self) -> bool:
    return False

  @property
  @override
  def uses_index(self) -> bool:
    return True

  @property
  @override
  def chunkable(self) -> bool:
    return self.validator.chunkable

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return self.validator.requires_chunk_state

  @property
  @override
  def row_wise(self) -> bool:
    return self.validator.row_wise

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # We use idx_val which is provided by the JIT template.
    # We pass arr_name='index_arr' so that inner validators (like MonoUp)
    # reference the correct array.
    self.validator.build_numba_expr(
      "idx_val", parts, arr_name="index_arr", is_range_index=is_range_index
    )

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    # Column mode also provides idx_val in the loop
    self.validator.build_numba_expr(
      "idx_val", parts, arr_name="index_arr", is_range_index=is_range_index
    )

  @override
  def validate(
    self, data: pd.Series[float] | pd.DataFrame, context: ValidationContext
  ) -> ValidationResult:
    res = self.validator.validate(data.index, context)
    if not res.success:
      return ValidationResult(
        success=False,
        message=wrap_message(str(self), self.validator, res.message),
        mask=res.mask,
      )
    return SUCCESS

  @override
  def decompose(self) -> list[BaseValidator[pd.Series[float] | pd.DataFrame]]:
    inner_atoms = self.validator.decompose()
    return [Index(atom) for atom in inner_atoms]

  @override
  def __str__(self) -> str:
    return f"Index({describe_validators(self.validator)})"


class Column[T: (pd.Series[float], pd.DataFrame)](BaseValidator[T]):
  __slots__ = ("column", "validator")
  priority = Priority.STRUCTURAL

  def __init__(
    self,
    column: str,
    *validators: BaseValidator[pd.Series] | type[BaseValidator[pd.Series]],
  ) -> None:
    super().__init__(column)
    self.column = column
    cloned: list[BaseValidator[pd.Series]] = [
      ensure_instance(v).clone() for v in validators
    ]
    if not cloned:
      self.validator: BaseValidator[pd.Series] = Pass()
    elif len(cloned) == 1:
      self.validator = cloned[0]
    else:
      self.validator = And(*cloned)
    self.complexity = self.validator.complexity

  @property
  @override
  def numba_supported(self) -> bool:
    return False

  @property
  @override
  def numba_fusable(self) -> bool:
    return False

  @property
  @override
  def chunkable(self) -> bool:
    return self.validator.chunkable

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return self.validator.requires_chunk_state

  @property
  @override
  def row_wise(self) -> bool:
    return self.validator.row_wise

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Column validator is only used in column mode, where the column is already selected.
    # So we just pass through to the inner validator.
    self.validator.build_numba_expr(target, parts, arr_name, is_range_index)

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    # Column validator is only used in column mode, where the column is already selected.
    # So we just pass through to the inner validator.
    self.validator.build_numba_expr_column_mode(
      arr_name, idx_name, ctx, parts, is_range_index
    )

  @override
  def validate(
    self, data: pd.Series[float] | pd.DataFrame, context: ValidationContext
  ) -> ValidationResult:
    try:
      target_data = data[self.column] if isinstance(data, pd.DataFrame) else data
    except KeyError:
      # Same message for every check on the column, so it is reported once.
      return ValidationResult(
        success=False, message=f"Column({self.column!r}): column not found"
      )

    res = self.validator.validate(target_data, context)
    if res.success:
      return SUCCESS
    return ValidationResult(
      success=False,
      message=wrap_message(str(self), self.validator, res.message),
      mask=res.mask,
    )

  @override
  def decompose(self) -> list[BaseValidator[T]]:
    inner_atoms = self.validator.decompose()
    return [Column[T](self.column, atom) for atom in inner_atoms]

  @override
  def __str__(self) -> str:
    checks = describe_validators(self.validator)
    return f"Column({self.column!r}{', ' if checks else ''}{checks})"
