from __future__ import annotations

from typing import TYPE_CHECKING, cast, override

import numpy as np
import pandas as pd

from ..context import CHUNKED_EXECUTION_KEY, FULL_DATA_EXECUTION_KEY
from .base import SUCCESS, BaseValidator, Priority, ValidationResult
from .numeric import NumericValidator

if TYPE_CHECKING:
  import numpy.typing as npt

  from ..context import ValidationContext

MIN_LEN_FOR_DIFF = 2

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
  data: pd.Series[float] | pd.DataFrame,
  mask_arr: npt.NDArray[np.bool_],
  message: str,
) -> ValidationResult:
  if mask_arr.all():
    return SUCCESS

  if isinstance(data, pd.Series):
    mask: pd.Series[bool] | pd.DataFrame = pd.Series(
      mask_arr, index=data.index, copy=False
    )
  else:
    mask = pd.DataFrame(mask_arr, index=data.index, columns=data.columns, copy=False)

  return ValidationResult(success=False, message=message, mask=mask)


class MaxDiff[T: (pd.Series[float], pd.DataFrame)](NumericValidator[T]):
  __slots__ = ("value",)
  priority = Priority.VECTORIZED

  def __init__(self, value: float, /) -> None:
    super().__init__()
    self.value = value

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length < MIN_LEN_FOR_DIFF:
      return True
    return abs(step) <= self.value

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def numba_fusable(self) -> bool:
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @property
  @override
  def _state_key(self) -> str:
    return f"maxdiff_{id(self)}_last"

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Per-element diff check: first element passes, rest check |arr[i] - arr[i-1]| <= value
    if is_range_index and arr_name == "index_arr":
      parts.append(f"((i == 0) or (abs(r_step) <= {self.value}))")
    else:
      parts.append(f"((i == 0) or (abs({target} - {arr_name}[i-1]) <= {self.value}))")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if len(data) == 0:
      return np.array([], dtype=np.bool_)

    mask, _ = _diff_mask_with_state(data, None, self.value, at_most=True)
    return mask

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    previous = cast("DiffState | None", context.extra.get(self._state_key))
    if previous is None and not context.extra.get(CHUNKED_EXECUTION_KEY):
      if context.extra.get(FULL_DATA_EXECUTION_KEY):
        return super().validate(data, context)
      filled, _ = _forward_filled_values(vals)
      context.extra[self._state_key] = _last_filled_value(filled)
      return super().validate(data, context)

    mask_arr, last_value = _diff_mask_with_state(
      vals, previous, self.value, at_most=True
    )
    context.extra[self._state_key] = last_value

    return _diff_result(data, mask_arr, str(self))

  @override
  def __str__(self) -> str:
    return f"MaxDiff({self.value})"


class MinDiff[T: (pd.Series[float], pd.DataFrame)](NumericValidator[T]):
  """Validates that consecutive differences are at least `value`."""

  __slots__ = ("value",)
  priority = Priority.VECTORIZED

  def __init__(self, value: float, /) -> None:
    super().__init__()
    self.value = value

  @override
  def _validate_range(self, start: int, stop: int, step: int, length: int) -> bool:
    if length < MIN_LEN_FOR_DIFF:
      return True
    return abs(step) >= self.value

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def numba_fusable(self) -> bool:
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @property
  @override
  def _state_key(self) -> str:
    return f"mindiff_{id(self)}_last"

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Per-element diff check: first element passes, rest check |arr[i] - arr[i-1]| >= value
    if is_range_index and arr_name == "index_arr":
      parts.append(f"((i == 0) or (abs(r_step) >= {self.value}))")
    else:
      parts.append(f"((i == 0) or (abs({target} - {arr_name}[i-1]) >= {self.value}))")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if len(data) == 0:
      return np.array([], dtype=np.bool_)

    mask, _ = _diff_mask_with_state(data, None, self.value, at_most=False)
    return mask

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    previous = cast("DiffState | None", context.extra.get(self._state_key))
    if previous is None and not context.extra.get(CHUNKED_EXECUTION_KEY):
      if context.extra.get(FULL_DATA_EXECUTION_KEY):
        return super().validate(data, context)
      filled, _ = _forward_filled_values(vals)
      context.extra[self._state_key] = _last_filled_value(filled)
      return super().validate(data, context)

    mask_arr, last_value = _diff_mask_with_state(
      vals, previous, self.value, at_most=False
    )
    context.extra[self._state_key] = last_value

    return _diff_result(data, mask_arr, str(self))

  @override
  def __str__(self) -> str:
    return f"MinDiff({self.value})"


class NoTimeGaps(BaseValidator["pd.Series[float] | pd.Index[float]"]):
  __slots__ = ("freq",)
  priority = Priority.COMPLEX

  def __init__(self, freq: object, /) -> None:
    super().__init__()
    self.freq = pd.to_timedelta(freq) if isinstance(freq, str) else freq

  @property
  @override
  def _state_key(self) -> str:
    return f"notimegaps_{id(self)}_last_ts"

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if not pd.api.types.is_datetime64_any_dtype(data.dtype):
      return ValidationResult(
        success=False, message="NoTimeGaps requires datetime64 data"
      )

    # Normalize to ns for consistent int64 viewing
    if data.dtype == "datetime64[ns]":
      vals = data.to_numpy(copy=False)
    else:
      vals = data.to_numpy(dtype="datetime64[ns]")

    if len(vals) == 0:
      return SUCCESS

    # Convert to nanoseconds int64 for faster diff
    ts = vals.view(np.int64)

    last_ts = cast("int | None", context.extra.get(self._state_key))
    expected_ns = (
      int(cast("pd.Timedelta", self.freq).total_seconds() * 1e9)
      if hasattr(self.freq, "total_seconds")
      else int(cast("int", self.freq))
    )

    if last_ts is not None:
      # Check gap between chunks
      first_gap: int = int(ts[0]) - last_ts
      if first_gap != expected_ns:
        return ValidationResult(
          success=False,
          message=f"Time gap found between chunks (expected {self.freq})",
        )

    if len(vals) < MIN_LEN_FOR_DIFF:
      context.extra[self._state_key] = ts[-1]
      return SUCCESS

    diffs = np.diff(ts)
    mask_diffs = cast("npt.NDArray[np.bool_]", diffs == expected_ns)

    context.extra[self._state_key] = ts[-1]

    if mask_diffs.all():
      return SUCCESS

    # Create a full mask
    full_mask = np.empty(len(vals), dtype=np.bool_)
    full_mask[0] = True
    full_mask[1:] = mask_diffs

    pd_mask: pd.Series[bool] = pd.Series(
      full_mask,
      index=data if isinstance(data, pd.Index) else data.index,
      copy=False,
    )

    return ValidationResult(
      success=False,
      message=f"Time gaps found (expected exactly {self.freq})",
      mask=pd_mask,
    )

  @override
  def __str__(self) -> str:
    return f"NoTimeGaps({self.freq})"


class MaxGap(BaseValidator["pd.Series[float] | pd.Index[float]"]):
  __slots__ = ("duration",)
  priority = Priority.COMPLEX

  def __init__(self, duration: object, /) -> None:
    super().__init__()
    self.duration = pd.to_timedelta(duration) if isinstance(duration, str) else duration

  @property
  @override
  def _state_key(self) -> str:
    return f"maxgap_{id(self)}_last_ts"

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if not pd.api.types.is_datetime64_any_dtype(data.dtype):
      return ValidationResult(success=False, message="MaxGap requires datetime64 data")

    # Normalize to ns for consistent int64 viewing
    if data.dtype == "datetime64[ns]":
      vals = data.to_numpy(copy=False)
    else:
      vals = data.to_numpy(dtype="datetime64[ns]")

    if len(vals) == 0:
      return SUCCESS

    ts = vals.view(np.int64)
    max_ns = (
      int(cast("pd.Timedelta", self.duration).total_seconds() * 1e9)
      if hasattr(self.duration, "total_seconds")
      else int(cast("int", self.duration))
    )

    last_ts = cast("int | None", context.extra.get(self._state_key))
    if last_ts is not None and (ts[0] - last_ts) > max_ns:
      return ValidationResult(
        success=False,
        message=f"Time gap found between chunks (max {self.duration})",
      )

    if len(vals) < MIN_LEN_FOR_DIFF:
      context.extra[self._state_key] = ts[-1]
      return SUCCESS

    diffs = np.diff(ts)
    mask_diffs = diffs <= max_ns

    context.extra[self._state_key] = ts[-1]

    if mask_diffs.all():
      return SUCCESS

    full_mask = np.empty(len(vals), dtype=np.bool_)
    full_mask[0] = True
    full_mask[1:] = mask_diffs

    pd_mask: pd.Series[bool] = pd.Series(
      full_mask,
      index=data if isinstance(data, pd.Index) else data.index,
      copy=False,
    )

    return ValidationResult(
      success=False,
      message=f"Time gap larger than {self.duration} found",
      mask=pd_mask,
    )

  @override
  def __str__(self) -> str:
    return f"MaxGap({self.duration})"


class Unique[T: (pd.Series[float], pd.Index[float])](BaseValidator[T]):
  __slots__ = ()
  priority = Priority.COMPLEX

  @property
  @override
  def chunkable(self) -> bool:
    return False

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del context  # Unused
    if data.is_unique:
      return SUCCESS

    # Finding duplicated rows for the mask
    # duplicated() returns True for duplicates (Fail). We want ~duplicated for Pass.
    if isinstance(data, pd.Index):
      duplicated: pd.Series[bool] = pd.Series(
        data.duplicated(keep=False), index=data, copy=False
      )
    else:
      duplicated = data.duplicated(keep=False)

    return ValidationResult(
      success=False, message="Values are not unique", mask=~duplicated
    )

  @override
  def __str__(self) -> str:
    return "Unique"


class MonoUp(BaseValidator["pd.Series[float] | pd.Index[float]"]):
  __slots__ = ("strict",)
  priority = Priority.COMPLEX

  def __init__(self, strict: bool = False) -> None:
    super().__init__()
    self.strict = strict

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def numba_fusable(self) -> bool:
    # Can participate in Numba fusion when composed with other validators.
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Per-element monotonicity check: first element passes, rest check arr[i-1] <= arr[i]
    # Using 'arr' and 'i' which are the loop variables in the generated kernel
    op = "<" if self.strict else "<="
    if is_range_index and arr_name == "index_arr":
      r_op = ">" if self.strict else ">="
      parts.append(f"((i == 0) or (r_step {r_op} 0))")
    else:
      parts.append(f"((i == 0) or ({arr_name}[i-1] {op} {target}))")

  @property
  @override
  def _state_key(self) -> str:
    return f"monoup_{id(self)}_last"

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    last_val = context.extra.get(self._state_key)
    if last_val is not None:
      res = bool(vals[0] > last_val if self.strict else vals[0] >= last_val)
      # If result is False or NA, it's a failure
      if not res:
        return ValidationResult(
          success=False, message="Monotonicity broken between chunks"
        )

    # Use pandas helper if not chunking and no custom logic needed
    if not self.strict and pd.Series(vals).is_monotonic_increasing:
      context.extra[self._state_key] = vals[-1]
      return SUCCESS

    # Per-element mask for better error reporting and logic combination
    # Use ffill to ignore NaNs for monotonicity check
    has_nans = pd.isna(vals).any()
    filled = pd.Series(vals, copy=False).ffill().values if has_nans else vals
    mask = np.empty(len(vals), dtype=np.bool_)
    mask[0] = True

    s_vals = pd.Series(filled)
    if self.strict:
      mask[1:] = s_vals.iloc[1:].values > s_vals.iloc[:-1].values
    else:
      mask[1:] = s_vals.iloc[1:].values >= s_vals.iloc[:-1].values

    # Reject NaNs by default (allowed if wrapped in Or(..., IsNaN))
    if has_nans:
      mask &= pd.notna(vals)

    context.extra[self._state_key] = vals[-1]
    pd_mask = pd.Series(mask, index=data if isinstance(data, pd.Index) else data.index)

    if mask.all():
      return SUCCESS

    return ValidationResult(
      success=False,
      message=f"Not monotonically increasing{' (strict)' if self.strict else ''}",
      mask=pd_mask,
    )

  @override
  def __str__(self) -> str:
    return f"MonoUp(strict={self.strict})"


class MonoDown(BaseValidator["pd.Series[float] | pd.Index[float]"]):
  __slots__ = ("strict",)
  priority = Priority.COMPLEX

  def __init__(self, strict: bool = False) -> None:
    super().__init__()
    self.strict = strict

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def numba_fusable(self) -> bool:
    # Can participate in Numba fusion when composed with other validators.
    return True

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return True

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    # Per-element monotonicity check: first element passes, rest check arr[i-1] >= arr[i]
    op = ">" if self.strict else ">="
    if is_range_index and arr_name == "index_arr":
      r_op = "<" if self.strict else "<="
      parts.append(f"((i == 0) or (r_step {r_op} 0))")
    else:
      parts.append(f"((i == 0) or ({arr_name}[i-1] {op} {target}))")

  @property
  @override
  def _state_key(self) -> str:
    return f"monodown_{id(self)}_last"

  @override
  def validate(
    self, data: pd.Series[float] | pd.Index[float], context: ValidationContext
  ) -> ValidationResult:
    if len(data) == 0:
      return SUCCESS

    vals = data.to_numpy(copy=False)
    last_val = context.extra.get(self._state_key)
    if last_val is not None:
      res = bool(vals[0] < last_val if self.strict else vals[0] <= last_val)
      # If result is False or NA, it's a failure
      if not res:
        return ValidationResult(
          success=False, message="Monotonicity broken between chunks"
        )

    # Use pandas helper if not chunking and no custom logic needed
    if not self.strict and pd.Series(vals).is_monotonic_decreasing:
      context.extra[self._state_key] = vals[-1]
      return SUCCESS

    # Per-element mask
    # Use ffill to ignore NaNs
    has_nans = pd.isna(vals).any()
    filled = pd.Series(vals, copy=False).ffill().values if has_nans else vals
    mask = np.empty(len(vals), dtype=np.bool_)
    mask[0] = True

    s_vals = pd.Series(filled)
    if self.strict:
      mask[1:] = s_vals.iloc[1:].values < s_vals.iloc[:-1].values
    else:
      mask[1:] = s_vals.iloc[1:].values <= s_vals.iloc[:-1].values

    # Reject NaNs
    if has_nans:
      mask &= pd.notna(vals)

    context.extra[self._state_key] = vals[-1]
    pd_mask = pd.Series(mask, index=data if isinstance(data, pd.Index) else data.index)

    if mask.all():
      return SUCCESS

    return ValidationResult(
      success=False,
      message=f"Not monotonically decreasing{' (strict)' if self.strict else ''}",
      mask=pd_mask,
    )

  @override
  def __str__(self) -> str:
    return f"MonoDown(strict={self.strict})"
