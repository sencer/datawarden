from __future__ import annotations

from abc import ABC, abstractmethod
import math
from typing import TYPE_CHECKING, Any, ClassVar, cast, override

import numpy as np
import pandas as pd

from ..context import CHUNKED_EXECUTION_KEY, FULL_DATA_EXECUTION_KEY
from .base import SUCCESS, BaseValidator, Priority, ValidationResult, mask_to_pandas
from .numeric import NumericValidator, format_number

if TYPE_CHECKING:
  import numpy.typing as npt

  from ..context import ValidationContext

MIN_LEN_FOR_DIFF = 2
_NAT_I64 = np.iinfo(np.int64).min

type DiffState = float | npt.NDArray[np.floating]


def _forward_filled_values(
  data: npt.NDArray[np.floating],
) -> tuple[npt.NDArray[np.floating], bool]:
  has_nans = np.isnan(data).any()
  if not has_nans:
    return data, False

  if data.ndim == 1:
    return pd.Series(data, copy=False).ffill().to_numpy(), True
  return pd.DataFrame(data, copy=False).ffill().to_numpy(), True


def _last_filled_value(filled: npt.NDArray[np.floating]) -> DiffState:
  value = filled[-1]
  if isinstance(value, np.ndarray):
    return value.copy()
  return float(value)


def _prepend_diff_state(
  data: npt.NDArray[np.floating],
  previous: DiffState,
) -> npt.NDArray[np.floating]:
  if data.ndim == 1:
    return np.concatenate(([previous], data))

  previous_row = np.asarray(previous).reshape(1, -1)
  return np.vstack((previous_row, data))


def _compare_diffs(
  diffs: npt.NDArray[np.floating],
  value: float,
  *,
  at_most: bool,
) -> npt.NDArray[np.bool_]:
  if at_most:
    return diffs <= value
  return diffs >= value


def _diff_mask_with_state(
  data: npt.NDArray[np.floating],
  previous: DiffState | None,
  value: float,
  *,
  at_most: bool,
) -> tuple[npt.NDArray[np.bool_], DiffState]:
  has_nans = np.isnan(data).any()
  if previous is None:
    filled, _ = _forward_filled_values(data)
    if data.ndim == 1:
      mask = np.empty(len(data), dtype=np.bool_)
      mask[0] = True
      mask[1:] = _compare_diffs(np.abs(np.diff(filled)), value, at_most=at_most)
    else:
      mask = np.empty(data.shape, dtype=np.bool_)
      mask[0, :] = True
      mask[1:, :] = _compare_diffs(
        np.abs(np.diff(filled, axis=0)), value, at_most=at_most
      )
  else:
    seeded = _prepend_diff_state(data, previous)
    filled, _ = _forward_filled_values(seeded)
    if data.ndim == 1:
      diffs = np.abs(np.diff(filled))
    else:
      diffs = np.abs(np.diff(filled, axis=0))
    mask = _compare_diffs(diffs, value, at_most=at_most)

  if has_nans:
    mask &= ~np.isnan(data)
  return mask, _last_filled_value(filled)


def _diff_result(
  data: pd.Series[float] | pd.DataFrame | pd.Index[float],
  mask_arr: npt.NDArray[np.bool_],
  message: str,
) -> ValidationResult:
  if mask_arr.all():
    return SUCCESS

  return ValidationResult(
    success=False, message=message, mask=mask_to_pandas(data, mask_arr)
  )


class _DiffBound[T: (pd.Series[float], pd.DataFrame)](NumericValidator[T], ABC):
  """Bound on ``|x[i] - x[i-1]|`` (NaNs are skipped for the diff but still fail)."""

  __slots__ = ("value",)
  priority = Priority.VECTORIZED
  at_most: ClassVar[bool]
  op_str: ClassVar[str]

  def __init__(self, value: float, /) -> None:
    super().__init__()
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
      raise TypeError(f"{type(self).__name__}() expects a number, got {value!r}")
    if math.isnan(float(value)):
      raise ValueError(f"{type(self).__name__}() value must not be NaN")
    if value < 0:
      raise ValueError(
        f"{type(self).__name__}() expects a non-negative number, got {value}"
      )
    self.value = value

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length < MIN_LEN_FOR_DIFF:
      return True
    return abs(step) <= self.value if self.at_most else abs(step) >= self.value

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @property
  @override
  def _state_key(self) -> str:
    return f"{type(self).__name__.lower()}_{id(self)}_last"

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # First element passes if not NaN; the rest check |arr[i] - arr[i-1]| against the bound.
    if is_range_index and arr_name == "index_arr":
      parts.append(f"((i == 0) or (abs(r_step) {self.op_str} {self.value!r}))")
    else:
      parts.append(
        f"(((i == 0) and (not np.isnan({target}))) or "
        + f"((i > 0) and (abs({target} - {arr_name}[i-1]) {self.op_str} {self.value!r})))"
      )

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if len(data) == 0:
      return np.ones(data.shape, dtype=np.bool_)  # same shape as other masks
    mask, _ = _diff_mask_with_state(data, None, self.value, at_most=self.at_most)
    return mask

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    previous = cast("DiffState | None", context.extra.get(self._state_key))
    if previous is None and not context.extra.get(CHUNKED_EXECUTION_KEY):
      if not context.extra.get(FULL_DATA_EXECUTION_KEY):
        filled, _ = _forward_filled_values(vals)
        context.extra[self._state_key] = _last_filled_value(filled)
      return super().validate(data, context)

    mask_arr, last_value = _diff_mask_with_state(
      vals, previous, self.value, at_most=self.at_most
    )
    context.extra[self._state_key] = last_value
    return _diff_result(data, mask_arr, str(self))

  @override
  def __str__(self) -> str:
    return f"{type(self).__name__}({format_number(self.value)})"


class MaxDiff[T: (pd.Series[float], pd.DataFrame)](_DiffBound[T]):
  """Consecutive values differ by at most ``value`` (absolute difference)."""

  __slots__ = ()
  at_most = True
  op_str = "<="


class MinDiff[T: (pd.Series[float], pd.DataFrame)](_DiffBound[T]):
  """Consecutive values differ by at least ``value`` (absolute difference)."""

  __slots__ = ()
  at_most = False
  op_str = ">="


def _to_nanoseconds(duration: object, owner: str) -> int:
  """Convert a duration (``"1min"``, ``pd.Timedelta``, ``timedelta``, int ns) to ns."""
  if isinstance(duration, (int, np.integer)) and not isinstance(duration, bool):
    return int(duration)
  try:
    td = pd.Timedelta(cast("str", duration))
  except (TypeError, ValueError) as e:
    raise TypeError(
      f"{owner}() expects a duration such as '1min' or pd.Timedelta, got {duration!r}"
    ) from e
  if pd.isna(td):
    raise ValueError(f"{owner}() got a missing duration")
  return int(td.value)


def _datetime_ns(
  data: pd.Series[float] | pd.Index[float], owner: str
) -> npt.NDArray[np.int64] | ValidationResult:
  if not pd.api.types.is_datetime64_any_dtype(data.dtype):
    return ValidationResult(
      success=False, message=f"{owner}: requires datetime data, got {data.dtype}"
    )
  values = data if isinstance(data, pd.Index) else pd.DatetimeIndex(data)
  if getattr(values, "tz", None) is not None:
    values = values.tz_convert(None)  # pyright: ignore[reportAttributeAccessIssue]
  return values.to_numpy(dtype="datetime64[ns]").view(np.int64)


class _GapValidator(BaseValidator["pd.Series[float] | pd.Index[float]"], ABC):
  """Checks the time step between consecutive datetime values (state carries across chunks)."""

  __slots__ = ("_label", "_ns", "duration")
  priority = Priority.COMPLEX

  def __init__(self, duration: object, /) -> None:
    super().__init__()
    self._ns = _to_nanoseconds(duration, type(self).__name__)
    if self._ns < 0:
      raise ValueError(
        f"{type(self).__name__}() expects a non-negative duration, got {duration!r}"
      )
    self.duration = pd.Timedelta(self._ns, unit="ns")
    # Printed as written: NoTimeGaps('1min'), NoTimeGaps(Timedelta('0 days 00:01:00')).
    self._label = repr(duration if isinstance(duration, str) else self.duration)

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @property
  @override
  def _state_key(self) -> str:
    return f"{type(self).__name__.lower()}_{id(self)}_last_ts"

  @abstractmethod
  def _gap_ok(self, diffs: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]: ...

  def _compute_gap_mask(
    self, ts: npt.NDArray[np.int64], is_nat: npt.NDArray[np.bool_]
  ) -> npt.NDArray[np.bool_]:
    full_mask = np.empty(len(ts), dtype=np.bool_)
    full_mask[0] = not bool(is_nat[0])
    if len(ts) < MIN_LEN_FOR_DIFF:
      return full_mask
    if bool(is_nat.any()):
      pair_valid = ~is_nat[:-1] & ~is_nat[1:]
      step_ok = np.zeros(len(ts) - 1, dtype=np.bool_)
      if pair_valid.any():
        step_ok[pair_valid] = self._gap_ok(ts[1:][pair_valid] - ts[:-1][pair_valid])
      full_mask[1:] = step_ok & ~is_nat[1:]
    else:
      full_mask[1:] = self._gap_ok(np.diff(ts))
    return full_mask

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if isinstance(data, pd.DataFrame):
      return ValidationResult(
        success=False, message=f"{self}: requires a Series or Index, got DataFrame"
      )
    ts = _datetime_ns(data, str(self))
    if isinstance(ts, ValidationResult):
      return ts
    if len(ts) == 0:
      return SUCCESS

    is_nat = ts == _NAT_I64
    last_ts = cast("int | None", context.extra.get(self._state_key))
    context.extra[self._state_key] = int(ts[-1])
    if last_ts is not None and (
      last_ts == _NAT_I64
      or bool(is_nat[0])
      or not self._gap_ok(np.array([ts[0] - last_ts], dtype=np.int64))[0]
    ):
      return ValidationResult(success=False, message=f"{self}: broken between chunks")

    full_mask = self._compute_gap_mask(ts, is_nat)
    if full_mask.all():
      return SUCCESS

    index = data if isinstance(data, pd.Index) else data.index
    pd_mask: pd.Series[bool] = pd.Series(full_mask, index=index, copy=False)
    return ValidationResult(success=False, message=str(self), mask=pd_mask)

  @override
  def __str__(self) -> str:
    return f"{type(self).__name__}({self._label})"


class NoTimeGaps(_GapValidator):
  """Consecutive timestamps are exactly ``freq`` apart: ``NoTimeGaps("1min")``."""

  __slots__ = ()

  @property
  def freq(self) -> pd.Timedelta:
    return self.duration

  @override
  def _gap_ok(self, diffs: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    return diffs == self._ns


class MaxGap(_GapValidator):
  """Consecutive timestamps are at most ``duration`` apart: ``MaxGap("5min")``."""

  __slots__ = ()

  @override
  def _gap_ok(self, diffs: npt.NDArray[np.int64]) -> npt.NDArray[np.bool_]:
    return diffs <= self._ns


class Unique[T: (pd.Series[float], pd.Index[float])](BaseValidator[T]):
  """No duplicate values."""

  __slots__ = ()
  priority = Priority.COMPLEX

  @property
  @override
  def chunkable(self) -> bool:
    return False

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    if isinstance(data, pd.DataFrame):
      return ValidationResult(
        success=False, message=f"{self}: requires a Series or Index, got DataFrame"
      )
    if data.is_unique:
      return SUCCESS

    # duplicated() marks duplicates (failures); the mask marks passing rows.
    if isinstance(data, pd.Index):
      duplicated: pd.Series[bool] = pd.Series(
        data.duplicated(keep=False), index=data, copy=False
      )
    else:
      duplicated = data.duplicated(keep=False)

    return ValidationResult(success=False, message=str(self), mask=~duplicated)


class _Monotonic(BaseValidator["pd.Series[float] | pd.Index[float]"], ABC):
  """Monotonic values (NaN fails); state carries across chunks."""

  __slots__ = ("strict",)
  priority = Priority.COMPLEX
  increasing: ClassVar[bool]

  def __init__(self, *, strict: bool = False) -> None:
    super().__init__()
    self.strict = strict

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @property
  @override
  def row_wise(self) -> bool:
    return True

  @property
  @override
  def _state_key(self) -> str:
    return f"{type(self).__name__.lower()}_{id(self)}_last"

  def _op(self) -> str:
    """Operator that must hold for ``previous <op> current``."""
    if self.increasing:
      return "<" if self.strict else "<="
    return ">" if self.strict else ">="

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    op = self._op()
    if is_range_index and arr_name == "index_arr":
      # previous <op> current  <=>  0 <op> step
      parts.append(f"((i == 0) or (0 {op} r_step))")
    else:
      parts.append(
        f"(((i == 0) and (not np.isnan({target}))) or "
        + f"((i > 0) and ({arr_name}[i-1] {op} {target})))"
      )

  def _holds(self, previous: Any, current: Any) -> Any:  # noqa: ANN401
    op = self._op()
    if op == "<":
      return previous < current
    if op == "<=":
      return previous <= current
    if op == ">":
      return previous > current
    return previous >= current

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if isinstance(data, pd.DataFrame):
      return ValidationResult(
        success=False, message=f"{self}: requires a Series or Index, got DataFrame"
      )
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    last_val = context.extra.get(self._state_key)
    context.extra[self._state_key] = vals[-1]
    if last_val is not None and not bool(self._holds(last_val, vals[0])):
      return ValidationResult(success=False, message=f"{self}: broken between chunks")

    if not self.strict:
      fast = pd.Index(vals)
      if (
        fast.is_monotonic_increasing
        if self.increasing
        else fast.is_monotonic_decreasing
      ):
        return SUCCESS

    # Per-element mask; NaNs are forward-filled for the comparison but still fail.
    has_nans = bool(pd.isna(vals).any())
    filled = pd.Series(vals, copy=False).ffill().to_numpy() if has_nans else vals
    mask = np.empty(len(vals), dtype=np.bool_)
    mask[0] = True
    mask[1:] = self._holds(filled[:-1], filled[1:])
    if has_nans:
      mask &= pd.notna(vals)

    if mask.all():
      return SUCCESS

    index = data if isinstance(data, pd.Index) else data.index
    return ValidationResult(
      success=False, message=str(self), mask=pd.Series(mask, index=index, copy=False)
    )

  @override
  def __str__(self) -> str:
    name = type(self).__name__
    return f"{name}(strict=True)" if self.strict else name


class MonoUp(_Monotonic):
  """Values never decrease (``strict=True``: strictly increase)."""

  __slots__ = ()
  increasing = True


class MonoDown(_Monotonic):
  """Values never increase (``strict=True``: strictly decrease)."""

  __slots__ = ()
  increasing = False
