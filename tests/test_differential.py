"""Differential property-based tests across execution modes.

Verifies that Numba, NumPy/Pandas, chunked, parallel, and fail_fast modes all
agree on pass/fail for the same inputs and validator compositions.
"""

from __future__ import annotations

from hypothesis import given, settings, strategies as st
import numpy as np
import pandas as pd

from datawarden import (
  Between,
  Column,
  Datetime,
  Empty,
  Eq,
  Finite,
  Ge,
  Gt,
  Index,
  Infinite,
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
  Negative,
  NonNegative,
  NonPositive,
  Not,
  NotEmpty,
  NoTimeGaps,
  NotNaN,
  NotOneOf,
  OneOf,
  Outside,
  Overrides,
  Positive,
  Unique,
  ValidationError,
  check,
)

# Small fixed pool of floats (including edge values) and thresholds so Numba
# compiles a bounded set of kernels rather than one per random float.
_EDGE_FLOATS = st.one_of(
  st.sampled_from([-5.0, -1.0, -0.5, 0.0, 0.5, 1.0, 2.0, 5.0, np.nan, np.inf, -np.inf]),
  st.floats(min_value=-10.0, max_value=10.0, allow_nan=False, allow_infinity=False),
)

_SERIES_VALUES = st.lists(_EDGE_FLOATS, min_size=0, max_size=20)

_ATOM_VALIDATORS = [
  Gt(0),
  Ge(0),
  Lt(2),
  Le(2),
  Eq(1),
  Ne(0),
  Positive(),
  Negative(),
  NonNegative(),
  NonPositive(),
  Finite(),
  Infinite(),
  IsNaN(),
  NotNaN(),
  Between(-1, 2, inclusive="both"),
  Between(-1, 2, inclusive="neither"),
  Between(-1, 2, inclusive="left"),
  Between(-1, 2, inclusive="right"),
  Outside(-1, 2, inclusive="both"),
  Outside(-1, 2, inclusive="neither"),
  MonoUp(),
  MonoUp(strict=True),
  MonoDown(),
  MonoDown(strict=True),
  MaxDiff(2),
  MinDiff(1),
  Unique(),
  NotEmpty(),
  Empty(),
  OneOf(0.0, 1.0, 2.0),
  NotOneOf(0.0, 1.0),
]


def _passes(data: object, *validators: object, **overrides: object) -> bool | str:
  with Overrides(**overrides):  # pyright: ignore[reportArgumentType]
    try:
      check(data, *validators)
    except LogicError:
      return "logic_error"
    except ValidationError:
      return False
    return True


def _series_validator_strategy() -> st.SearchStrategy[object]:
  atom = st.sampled_from(_ATOM_VALIDATORS)
  return st.one_of(
    atom,
    st.builds(lambda a, b: a | b, atom, atom),
    st.builds(lambda a, b: a & b, atom, atom),
    st.builds(lambda a: ~a, atom),
    st.builds(Not, atom),
    st.builds(lambda a: a | IsNaN, atom),
  )


@settings(max_examples=80, deadline=None)
@given(
  values=_SERIES_VALUES,
  v1=_series_validator_strategy(),
  v2=_series_validator_strategy(),
  chunk_size=st.sampled_from([1, 2, 3, 5]),
)
def test_series_modes_agree(
  values: list[float], v1: object, v2: object, chunk_size: int
) -> None:
  s = pd.Series(values, dtype=float)
  baseline = _passes(s, v1, v2, use_numba=False)

  assert _passes(s, v1, v2, use_numba=True, numba_threshold=0) == baseline
  assert _passes(s, v1, v2, use_numba=False, chunk_size_rows=chunk_size) == baseline
  assert (
    _passes(s, v1, v2, use_numba=True, numba_threshold=0, chunk_size_rows=chunk_size)
    == baseline
  )
  assert _passes(s, v1, v2, use_numba=False, parallel_threshold_rows=1) == baseline
  assert _passes(s, v1, v2, use_numba=False, fail_fast=True) == baseline
  assert (
    _passes(s, v1, v2, use_numba=True, numba_threshold=0, fail_fast=True) == baseline
  )


_DF_VALIDATORS = [
  Gt(0),
  Finite(),
  Ne(0),
  NotNaN(),
  MaxDiff(2),
  Column("a", Gt(0)),
  Column("a", Finite, Gt(0)),
  Column("b", Le(2)),
  Column("a", Gt(0)) | Column("b", Gt(0)),
  Not(Column("a", Gt(0))),
  Ge("a", "b"),
  Ne("a", "b"),
  Eq("a", "b"),
  Index(Gt(0)),
  Index(MonoUp),
  Index(NotEmpty),
  NotEmpty(),
]


@settings(max_examples=60, deadline=None)
@given(
  n_rows=st.integers(min_value=0, max_value=12),
  data=st.data(),
  v1=st.sampled_from(_DF_VALIDATORS),
  v2=st.sampled_from(_DF_VALIDATORS),
  chunk_size=st.sampled_from([1, 2, 4]),
)
def test_dataframe_modes_agree(
  n_rows: int,
  data: st.DataObject,
  v1: object,
  v2: object,
  chunk_size: int,
) -> None:
  col_a = data.draw(st.lists(_EDGE_FLOATS, min_size=n_rows, max_size=n_rows))
  col_b = data.draw(st.lists(_EDGE_FLOATS, min_size=n_rows, max_size=n_rows))
  idx_vals = data.draw(
    st.lists(st.sampled_from([-1, 0, 1, 2, 3, 4]), min_size=n_rows, max_size=n_rows)
  )
  df = pd.DataFrame({"a": col_a, "b": col_b}, index=pd.Index(idx_vals))

  baseline = _passes(df, v1, v2, use_numba=False)
  assert _passes(df, v1, v2, use_numba=True, numba_threshold=0) == baseline
  assert _passes(df, v1, v2, use_numba=False, chunk_size_rows=chunk_size) == baseline
  assert _passes(df, v1, v2, use_numba=False, parallel_threshold_rows=1) == baseline
  assert _passes(df, v1, v2, use_numba=False, fail_fast=True) == baseline


@settings(max_examples=50, deadline=None)
@given(
  offsets=st.lists(
    st.one_of(st.none(), st.integers(min_value=0, max_value=5)),
    min_size=0,
    max_size=12,
  ),
  v=st.sampled_from([
    Datetime(),
    NoTimeGaps("1D"),
    MaxGap("2D"),
    MonoUp(),
    MonoUp(strict=True),
    MonoDown(),
    Unique(),
    NotNaN(),
    IsNaN(),
  ]),
  chunk_size=st.sampled_from([1, 2, 3]),
)
def test_datetime_chunked_agrees_with_unchunked(
  offsets: list[int | None], v: object, chunk_size: int
) -> None:
  base = pd.Timestamp("2024-01-01")
  s = pd.Series(
    [pd.NaT if o is None else base + pd.Timedelta(days=o) for o in offsets],
    dtype="datetime64[ns]",
  )
  baseline = _passes(s, v, use_numba=False)
  assert _passes(s, v, use_numba=False, chunk_size_rows=chunk_size) == baseline


@settings(max_examples=60, deadline=None)
@given(
  values=st.lists(_EDGE_FLOATS, min_size=0, max_size=15),
  a=st.sampled_from([Gt(0), Le(1), Eq(0), Ne(0), Finite(), IsNaN(), OneOf(0.0, 1.0)]),
  b=st.sampled_from([Gt(0), Le(1), Eq(0), Ne(0), Finite(), IsNaN(), OneOf(0.0, 1.0)]),
)
def test_boolean_algebra_laws(values: list[float], a: object, b: object) -> None:
  s = pd.Series(values, dtype=float)
  # Double literal negation
  assert _passes(s, Not(Not(a))) == _passes(s, a)
  # De Morgan's laws
  assert _passes(s, Not(a | b)) == _passes(s, Not(a) & Not(b))
  assert _passes(s, Not(a & b)) == _passes(s, Not(a) | Not(b))
  # Tautology
  assert _passes(s, a | Not(a))
