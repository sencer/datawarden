"""The public API behaves the same way everywhere.

* Every failure line names the check as it was written, then optional detail.
* `~check` keeps rejecting NaN; contradictions fail when decorating.
* Annotations are read the way Python defines them.
"""

from __future__ import annotations

import datetime
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

import datawarden
from datawarden import (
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
  LogicError,
  Lt,
  MaxDiff,
  MaxGap,
  MinDiff,
  MonoDown,
  MonoUp,
  Ne,
  Not,
  NotEmpty,
  NoTimeGaps,
  NotNaN,
  OneOf,
  Outside,
  Overrides,
  Positive,
  Rows,
  Shape,
  Unique,
  Validated,
  ValidationError,
  ValidationResult,
  check,
  validate,
)

if TYPE_CHECKING:
  from datawarden import ValidationContext

S = pd.Series([1.0, -1.0, 3.0])
DF = pd.DataFrame({"a": [1.0, -2.0], "b": [3.0, 4.0]})
TS = pd.Series(
  pd.to_datetime(["2024-01-01 00:00", "2024-01-01 00:01", "2024-01-01 00:05"])
)


def _failure_lines(data: object, *validators: object) -> list[str]:
  with pytest.raises(ValidationError) as exc:
    check(data, *validators)
  return [line.removeprefix(" - ") for line in exc.value.details]


# ---------------------------------------------------------------------------
# Messages
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  ("data", "validator", "expected"),
  [
    (S, Gt(0), "Gt(0) (1/3 rows failed)"),
    (S, Between(0, 2), "Between(0, 2) (2/3 rows failed)"),
    (S, ~Gt(0), "Le(0) (2/3 rows failed)"),
    (S, OneOf(1.0, 3.0), "OneOf(1.0, 3.0) (1/3 rows failed)"),
    (pd.Series([], dtype=float), NotEmpty, "NotEmpty: data is empty"),
    (S, Empty, "Empty: got 3 rows"),
    (pd.Series([1, 1, 2]), Unique, "Unique (2/3 rows failed)"),
    (pd.Series([1, 3, 2]), MonoUp, "MonoUp (1/3 rows failed)"),
    (pd.Series([1, 1]), MonoUp(strict=True), "MonoUp(strict=True) (1/2 rows failed)"),
    (pd.Series([1, 5]), MaxDiff(2), "MaxDiff(2) (1/2 rows failed)"),
    (TS, NoTimeGaps("1min"), "NoTimeGaps('1min') (1/3 rows failed)"),
    (TS, MaxGap("2min"), "MaxGap('2min') (1/3 rows failed)"),
    (S, Shape(rows=2), "Shape(rows=2): got 3 rows"),
    (S, Shape(cols=2), "Shape(cols=2): data is one-dimensional"),
    (S, Dtype("int64"), "Dtype(int64): got float64"),
    (
      DF,
      Dtype("int64"),
      "Dtype(int64): columns with other dtypes {'a': 'float64', 'b': 'float64'}",
    ),
    (S, Datetime, "Datetime: got float64"),
    (S, NoTimeGaps("1min"), "NoTimeGaps('1min'): requires datetime data, got float64"),
    (DF, Unique, "Unique: requires a Series or Index, got DataFrame"),
    (DF, Column("a", Positive), "Column('a', Positive) (1/2 rows failed)"),
    (DF, Column("z", Positive), "Column('z'): column not found"),
    (DF, Column("a", Dtype("int64")), "Column('a', Dtype(int64)): got float64"),
    (DF, Ge("b", "a", "z"), "Ge('b', 'a', 'z'): missing columns ['z']"),
    (S, Ge("a", "b"), "Ge('a', 'b'): compares columns and requires a DataFrame"),
    (DF, Index(MonoDown), "Index(MonoDown) (1/2 rows failed)"),
    (S, Is(lambda s: s > 0, name="positive"), "Is(positive) (1/3 rows failed)"),
    (DF, Rows(lambda r: r.a > 0, name="a>0"), "Rows(a>0) (1/2 rows failed)"),
    (S, Fail, "Fail"),
    (pd.Series(["x"]), Gt(0), "Gt(0): cannot be applied to data of dtype "),
  ],
)
def test_failures_start_with_the_check_as_written(
  data: object, validator: BaseValidator[pd.Series], expected: str
) -> None:
  (line,) = _failure_lines(data, validator)
  assert line.startswith(expected), line


def test_predicate_exceptions_name_the_check() -> None:
  def boom(_: object) -> bool:
    raise RuntimeError("kaput")

  (line,) = _failure_lines(S, Is(boom))
  assert line == "Is(boom): raised RuntimeError: kaput"


def test_wrappers_print_their_checks_as_written() -> None:
  assert str(Column("a", Gt(0), Finite)) == "Column('a', Gt(0), Finite)"
  assert str(Column("a")) == "Column('a')"
  assert str(Index(MonoUp, Unique)) == "Index(MonoUp, Unique)"
  assert (
    str(NoTimeGaps(pd.Timedelta("1min"))) == "NoTimeGaps(Timedelta('0 days 00:01:00'))"
  )


def test_frame_wide_check_names_the_excluded_columns() -> None:
  df = pd.DataFrame({"a": [1.0, -1.0], "pnl": [-5.0, 3.0], "q": [-1.0, 1.0]})
  lines = _failure_lines(df, Ge(0), Column("pnl", Finite))
  assert lines == ["Ge(0) [except column 'pnl'] (2/2 rows failed)"]
  lines = _failure_lines(df, Ge(0), Column("pnl", Finite), Column("q", Finite))
  assert lines == ["Ge(0) [except columns 'pnl', 'q'] (1/2 rows failed)"]


def test_identical_failures_are_reported_once() -> None:
  # One missing column, several checks on it: one line.
  assert _failure_lines(DF, Column("z", Gt(0), Finite)) == [
    "Column('z'): column not found"
  ]
  assert _failure_lines(DF, Columns(["y", "z"], Gt(0), Finite)) == [
    "Column('y'): column not found",
    "Column('z'): column not found",
  ]


def test_check_reports_under_its_name() -> None:
  with pytest.raises(ValidationError) as exc:
    check(S, Positive, name="prices")
  assert str(exc.value) == (
    "Validation failed for 'prices':\n - Positive (1/3 rows failed)"
  )
  assert exc.value.arguments == ["prices"]
  assert exc.value.function is None


# ---------------------------------------------------------------------------
# Logic
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  "validator",
  [
    Gt(0),
    Ge(0),
    Lt(0),
    Le(0),
    Eq(1),
    Ne(1),
    Between(0, 1),
    Outside(0, 1),
    Finite,
    Infinite,
    Positive,
    OneOf(1.0),
  ],
)
def test_natural_negation_rejects_nan(validator: BaseValidator[pd.Series]) -> None:
  # `~check` is the natural opposite and still rejects NaN (`~IsNaN` / `~NotNaN`
  # are about NaN itself); `Not(check)` is the literal complement and accepts it.
  with pytest.raises(ValidationError):
    check(pd.Series([np.nan]), ~validator)
  check(pd.Series([np.nan]), Not(validator))


def test_finite_and_infinite_are_opposites() -> None:
  assert ~Finite() == Infinite()
  assert ~Infinite == Finite()
  check(pd.Series([np.inf, -np.inf]), ~Finite)
  check(pd.Series([np.nan, np.inf]), ~Finite | IsNaN)


@pytest.mark.parametrize(
  "validators",
  [(Gt(0), Le(0)), (Gt(0) & Le(0),), (Finite & ~Finite,), (MonoUp & ~MonoUp,)],
)
def test_contradictions_fail_at_decoration(validators: tuple[object, ...]) -> None:
  with pytest.raises(LogicError, match=r"^Contradictory checks: .* can never pass$"):

    @validate
    def f(x: Validated[pd.Series, *validators]) -> None:  # pyright: ignore[reportInvalidTypeForm]
      del x


def test_repeated_stateful_check_is_not_its_own_previous_chunk() -> None:
  v = MonoUp(strict=True)
  check(pd.Series([1.0, 2.0]), v, v)
  check(pd.Series([1.0, 2.0]), MonoUp(strict=True), MonoUp(strict=True))

  @validate
  def f(x: Validated[pd.Series, MaxDiff(1), MaxDiff(1)]) -> None:
    del x

  f(pd.Series([1.0, 2.0, 3.0]))


def test_stateful_check_inside_or_carries_state_across_chunks() -> None:
  data = pd.Series([0.0, 0.0, 10.0])
  for chunk in (None, 1, 2):
    with Overrides(use_numba=False, chunk_size_rows=chunk):
      with pytest.raises(ValidationError):
        check(data, MinDiff(1) | IsNaN)
      with pytest.raises(ValidationError):
        check(data, IsNaN | MinDiff(1))


def test_row_wise_negation_of_empty_data_passes_in_every_mode() -> None:
  empty = pd.Series([], dtype=float)
  empty_dt = pd.Series([], dtype="datetime64[ns]")
  empty_df = pd.DataFrame({"a": empty})
  for numba in (False, True):
    with Overrides(use_numba=numba, numba_threshold=0):
      check(empty, ~MonoUp)
      check(empty, Gt(0), ~MonoUp)
      check(empty, ~NotEmpty)
      check(empty, Not(OneOf(1.0)))
      check(empty, Not(Gt(0) & OneOf(1.0)))
      check(empty_dt, Not(Ge(START)))
      check(empty_dt, Not(Between(START, END)))
      check(empty_dt, Not(NoTimeGaps("1D")))
      check(empty_df, Not(Column("a", Gt(0))))
      check(empty_df, Not(Index(Gt(0))))
      with pytest.raises(ValidationError):
        check(empty, ~Empty)
      with pytest.raises(ValidationError):
        check(empty, Not(Shape(rows=0)))
      with pytest.raises(ValidationError):
        check(empty, Not(Dtype("float64")))
      with pytest.raises(ValidationError):
        check(empty, Not(Is(lambda s: len(s) == 0)))


def test_and_numba_split_and_fail_fast_preserve_masks_for_or_and_not() -> None:
  s = pd.Series([3.0, -1.0])
  for thresh in (10_000, 0):
    for fail_fast in (False, True):
      with Overrides(use_numba=True, numba_threshold=thresh, fail_fast=fail_fast):
        with pytest.raises(ValidationError):
          check(s, (OneOf(1.0, -1.0) & Gt(0)) | Eq(3.0))
        with pytest.raises(ValidationError):
          check(s, (OneOf(1.0, -1.0) & Gt(0) & Lt(10)) | Eq(3.0))
        check(s, Not(OneOf(1.0, -1.0) & Gt(0)))
        check(s, Not(OneOf(1.0, -1.0) & Gt(0) & Lt(10)))
        check(s, (Gt(0) & Lt(10)) | OneOf(1.0, -1.0))

  # Large enough to hit And's Numba kernel directly while fail_fast=True.
  large = pd.Series([3.0, -1.0] * 10_000)
  with Overrides(use_numba=True, fail_fast=True):
    check(large, (Gt(0) & Lt(10)) | OneOf(1.0, -1.0))


def test_sequence_checks_on_empty_multi_column_frames() -> None:
  empty = pd.DataFrame({"a": [], "b": []}, dtype=float)
  for numba in (False, True):
    with Overrides(use_numba=numba, numba_threshold=0):
      check(empty, Gt(0), MaxDiff(2))


# ---------------------------------------------------------------------------
# Annotations
# ---------------------------------------------------------------------------


def test_misordered_validated_fails_at_decoration() -> None:
  with pytest.raises(TypeError, match=r"takes the data type first"):

    @validate
    def f(x: Validated[Gt(0), pd.Series]) -> None:  # pyright: ignore[reportInvalidTypeForm]
      del x

  with pytest.raises(TypeError, match=r"takes the data type first"):
    check(S, Validated[Positive, pd.Series])  # pyright: ignore[reportInvalidTypeForm]


def test_var_args_and_kwargs_are_checked_per_element() -> None:
  @validate
  def f(
    *series: Validated[pd.Series, Gt(0)], **named: Validated[pd.Series, Finite]
  ) -> int:
    return len(series) + len(named)

  assert f(pd.Series([1.0]), pd.Series([2.0]), x=pd.Series([1.0])) == 3
  with pytest.raises(ValidationError) as exc:
    f(pd.Series([1.0]), pd.Series([-1.0]), x=pd.Series([np.inf]))
  assert exc.value.arguments == ["series[1]", 'named["x"]']
  assert "argument 'series[1]': Gt(0)" in str(exc.value)


# ---------------------------------------------------------------------------
# Datetime-like bounds
# ---------------------------------------------------------------------------

START = pd.Timestamp("2024-01-01")
END = pd.Timestamp("2024-12-31")


def test_comparisons_accept_timestamps_and_timedeltas() -> None:
  dates = pd.Series(pd.to_datetime(["2024-03-01", "2023-06-01", None]))
  lines = _failure_lines(dates, Ge(START))
  assert lines == ["Ge(Timestamp('2024-01-01 00:00:00')) (2/3 rows failed)"]
  check(dates.dropna(), Ge(datetime.date(2023, 1, 1)), Lt(np.datetime64("2025-01-01")))

  durations = pd.Series(pd.to_timedelta(["1s", "2h"]))
  check(durations, Gt(pd.Timedelta(0)), Le(datetime.timedelta(hours=2)))
  with pytest.raises(ValidationError, match=r"Lt\(Timedelta"):
    check(durations, Lt(pd.Timedelta("1h")))


def test_datetime_bounds_on_index_and_frames() -> None:
  idx = pd.date_range("2024-01-01", periods=4, freq="D", tz="UTC")
  frame = pd.DataFrame({"x": range(4)}, index=idx)
  check(frame, Index(Datetime, Ge(pd.Timestamp("2024-01-01", tz="UTC"))))
  with pytest.raises(ValidationError, match=r"Index\(Lt\("):
    check(frame, Index(Lt(pd.Timestamp("2024-01-03", tz="UTC"))))
  # tz-naive bound against tz-aware data: a clear failure, not a crash
  (line,) = _failure_lines(frame, Index(Ge(START)))
  assert "cannot be applied" in line


def test_between_and_outside_accept_datetime_bounds() -> None:
  dates = pd.Series(pd.to_datetime(["2024-03-01", "2025-06-01", None]))
  lines = _failure_lines(dates, Between(START, END))
  assert lines[0].startswith("Between(Timestamp('2024-01-01 00:00:00'), ")
  assert lines[0].endswith("(2/3 rows failed)")
  check(dates.iloc[1:2], Outside(START, END))
  check(dates.iloc[1:2], ~Between(START, END))
  with pytest.raises(ValidationError):  # NaT fails Outside too
    check(dates.iloc[2:], Outside(START, END))


def test_datetime_bounds_compose_with_logic_and_numba() -> None:
  dates = pd.Series(pd.date_range("2024-01-01", periods=6000, freq="min"))
  dates.iloc[10] = pd.NaT
  with Overrides(numba_threshold=0):
    check(dates, IsNaN | Ge(START))
    check(dates, Not(Lt(START)))
    with pytest.raises(ValidationError, match=r"1/6000 rows failed"):
      check(dates, Ge(START), Lt(END), Ne(END))
  # Numeric and datetime bounds in one annotation are not merged
  with pytest.raises(ValidationError):
    check(pd.Series([1.0]), Gt(0), Gt(START))


def test_datetime_bounds_are_validated_when_constructed() -> None:
  with pytest.raises(ValueError, match="NaT"):
    Gt(pd.NaT)
  with pytest.raises(TypeError, match="both timestamps"):
    Between(START, pd.Timedelta(1))
  with pytest.raises(TypeError, match="both timestamps"):
    Between(0, END)
  with pytest.raises(ValueError, match="must not exceed"):
    Between(END, START)
  with pytest.raises(TypeError, match="real number, Timestamp or Timedelta"):
    Gt(object())


# ---------------------------------------------------------------------------
# Deprecations
# ---------------------------------------------------------------------------


def test_not_is_nan_is_a_deprecated_alias() -> None:
  assert "NotIsNaN" not in datawarden.__all__
  with pytest.warns(DeprecationWarning, match="use NotNaN"):
    alias = datawarden.NotIsNaN  # pyright: ignore[reportAttributeAccessIssue]
  assert alias is NotNaN
  with pytest.raises(AttributeError):
    _ = datawarden.DoesNotExist  # pyright: ignore[reportAttributeAccessIssue]


# ---------------------------------------------------------------------------
# Equality and hashing
# ---------------------------------------------------------------------------


def test_equality_is_defined_by_the_checks_arguments() -> None:
  assert Gt(0) == Gt(0.0)
  assert hash(Gt(0)) == hash(Gt(0.0))
  assert Gt(0) != Gt(1)
  assert Gt(0) != Ge(0)
  assert Between(0, 1) != Between(0, 1, inclusive="left")
  assert Column("a", Gt(0)) != Column("b", Gt(0))
  # Same duration spelled differently: the same check.
  assert NoTimeGaps("1min") == NoTimeGaps(pd.Timedelta("1min"))
  assert hash(NoTimeGaps("1min")) == hash(NoTimeGaps(pd.Timedelta("1min")))


def test_hash_does_not_change_after_use() -> None:
  # Validators are dict keys in check()'s plan cache; running a Numba kernel
  # records a cache key on the validator, which must not change its hash.
  v = Gt(-1)
  before = hash(v)
  with Overrides(numba_threshold=0):
    check(pd.Series(np.arange(100, dtype=float)), v, Finite)
  assert hash(v) == before


def test_custom_validator_without_slots_has_distinct_identity() -> None:
  class DivisibleBy(BaseValidator[pd.Series]):
    def __init__(self, n: int) -> None:
      super().__init__()
      self.n = n
      self._hits = 0

    def validate(self, data: pd.Series, context: ValidationContext) -> ValidationResult:
      del context
      self._hits += 1
      if bool((data % self.n == 0).all()):
        return ValidationResult(success=True)
      return ValidationResult(success=False, message=f"DivisibleBy({self.n})")

  d2, d3 = DivisibleBy(2), DivisibleBy(3)
  assert d2 == DivisibleBy(2)
  assert d2 != d3
  assert hash(d2) == hash(DivisibleBy(2))

  evens = pd.Series([2, 4, 6])
  before = hash(d2)
  check(evens, d2)
  assert hash(d2) == before  # private `_hits` does not change hash

  # Must not collide in check()'s plan cache or be dropped by deduplication.
  with pytest.raises(ValidationError, match=r"DivisibleBy\(3\)"):
    check(evens, d3)
  with pytest.raises(ValidationError, match=r"DivisibleBy\(3\)"):
    check(evens, DivisibleBy(2), DivisibleBy(3))
