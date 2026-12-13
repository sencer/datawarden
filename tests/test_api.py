"""Tests for the public API contract: decorator behavior, errors and config."""

from __future__ import annotations

import asyncio
from collections.abc import Iterator
import pickle  # noqa: S403
import threading
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import pytest

from datawarden import (
  And,
  BaseValidator,
  Between,
  Column,
  Columns,
  Config,
  Datetime,
  Dtype,
  Empty,
  Eq,
  Finite,
  Ge,
  Gt,
  Index,
  Is,
  IsNaN,
  Le,
  Lt,
  MaxDiff,
  MaxGap,
  MonoUp,
  Ne,
  NonPositive,
  Not,
  NotEmpty,
  NoTimeGaps,
  NotNaN,
  NotOneOf,
  OneOf,
  Or,
  Outside,
  Overrides,
  Positive,
  Shape,
  Unique,
  Validated,
  ValidationContext,
  ValidationError,
  ValidationWarning,
  check,
  config,
  get_config,
  validate,
)

if TYPE_CHECKING:
  from collections.abc import Generator


@pytest.fixture(autouse=True)
def _reset_config() -> Generator[None, None, None]:
  yield
  config.reset()


# ---------------------------------------------------------------------------
# Decorator basics
# ---------------------------------------------------------------------------


def test_single_notnan_validator() -> None:
  @validate
  def f(x: Validated[pd.Series, NotNaN]) -> int:
    return len(x)

  assert f(pd.Series([1.0, 2.0])) == 2
  with pytest.raises(ValidationError, match="NotNaN"):
    f(pd.Series([1.0, np.nan]))


def test_decorator_with_parentheses() -> None:
  @validate()
  def f(x: Validated[pd.Series, Gt(0)]) -> str:
    del x
    return "ok"

  assert f(pd.Series([1.0])) == "ok"
  with pytest.raises(ValidationError):
    f(pd.Series([-1.0]))


def test_works_from_other_threads() -> None:
  @validate
  def f(x: Validated[pd.Series, Finite]) -> str:
    del x
    return "ok"

  results: list[object] = []

  def worker() -> None:
    try:
      results.append(f(pd.Series([1.0])))
      f(pd.Series([np.inf]))
    except Exception as e:  # noqa: BLE001
      results.append(e)

  t = threading.Thread(target=worker)
  t.start()
  t.join()
  assert results[0] == "ok"
  assert isinstance(results[1], ValidationError)


def test_async_function_arguments_and_return() -> None:
  @validate
  async def f(x: Validated[pd.Series, Finite]) -> Validated[float, Gt(0)]:
    await asyncio.sleep(0)
    return float(x.sum())

  assert asyncio.run(f(pd.Series([1.0]))) == 1.0
  with pytest.raises(ValidationError, match="argument 'x'"):
    asyncio.run(f(pd.Series([np.inf])))
  with pytest.raises(ValidationError, match="return value"):
    asyncio.run(f(pd.Series([-1.0])))


def test_return_value_is_validated() -> None:
  @validate
  def f(x: pd.Series) -> Validated[pd.Series, Positive]:
    return x

  assert f(pd.Series([1.0])).tolist() == [1.0]
  with pytest.raises(ValidationError, match=r"return value: Positive \(1/2 rows"):
    f(pd.Series([1.0, -1.0]))


def test_generators_are_not_return_validated() -> None:
  @validate
  def gen(x: Validated[pd.Series, Finite]) -> Iterator[float]:
    yield from x

  assert list(gen(pd.Series([1.0, 2.0]))) == [1.0, 2.0]


def test_none_default_means_optional() -> None:
  @validate
  def f(x: Validated[pd.Series, Finite] = None) -> str:  # pyright: ignore[reportArgumentType]
    return "none" if x is None else "series"

  assert f() == "none"
  assert f(None) == "none"
  assert f(pd.Series([1.0])) == "series"


def test_pep695_type_alias() -> None:
  type Prices = Validated[pd.Series, Positive]

  @validate
  def f(x: Prices | None) -> str:
    del x
    return "ok"

  assert f(None) == "ok"
  with pytest.raises(ValidationError, match="Positive"):
    f(pd.Series([-1.0]))


# ---------------------------------------------------------------------------
# Non-pandas values
# ---------------------------------------------------------------------------


def test_scalar_validation() -> None:
  @validate
  def f(
    rate: Validated[float, Between(0, 1)],
    side: Validated[str, OneOf("buy", "sell")],
    window: Validated[int, Gt(0)] = 5,
  ) -> str:
    del rate, side, window
    return "ok"

  assert f(0.5, "buy") == "ok"
  assert f(1, "sell", window=3) == "ok"  # int is acceptable where float is expected

  with pytest.raises(ValidationError) as exc:
    f(1.5, "hold", window=0)
  assert exc.value.arguments == ["rate", "side", "window"]
  # Scalars do not get "(1/1 rows failed)" noise
  assert "rows failed" not in str(exc.value)


def test_bool_is_not_a_float() -> None:
  @validate
  def f(x: Validated[float, Ge(0)]) -> str:
    del x
    return "ok"

  with pytest.raises(ValidationError, match="Expected float, got bool"):
    f(True)


def test_is_receives_the_original_scalar() -> None:
  @validate
  def f(name: Validated[str, Is(str.isidentifier)]) -> str:
    return name

  assert f("abc") == "abc"
  with pytest.raises(ValidationError, match="isidentifier"):
    f("not valid")


def test_numpy_arrays() -> None:
  @validate
  def f(a: Validated[np.ndarray, Finite, Gt(0)]) -> float:
    return float(a.sum())

  assert f(np.array([1.0, 2.0])) == 3.0
  with pytest.raises(ValidationError) as exc:
    f(np.array([1.0, -1.0, np.inf]))
  assert "Gt(0) (1/3 rows failed)" in str(exc.value)
  assert "Finite (1/3 rows failed)" in str(exc.value)


# ---------------------------------------------------------------------------
# Error reporting
# ---------------------------------------------------------------------------


def test_all_failures_are_reported_together() -> None:
  @validate
  def f(
    a: Validated[pd.Series, Finite, Gt(0)],
    b: Validated[pd.Series, NotEmpty],
    c: Validated[pd.Series, MonoUp],
  ) -> None:
    pass

  with pytest.raises(ValidationError) as exc:
    f(pd.Series([-1.0]), pd.Series([], dtype=float), pd.Series([1.0, 2.0]))

  err = exc.value
  assert err.function == "f"
  assert err.arguments == ["a", "b"]
  assert str(err) == (
    "Validation failed in 'f':\n"
    " - argument 'a': Gt(0) (1/1 rows failed)\n"
    " - argument 'b': NotEmpty: data is empty"
  )
  assert err.details == str(err).splitlines()[1:]
  mask = err.results["a"][0].mask
  assert mask is not None
  assert not bool(mask.iloc[0])


def test_each_failing_part_of_a_fused_check_is_reported() -> None:
  @validate
  def f(
    df: Validated[
      pd.DataFrame,
      Ge("high", "open", "low"),
      Ge("high", "close", "low"),
      Index(MonoUp, Unique),
    ],
  ) -> None:
    pass

  df = pd.DataFrame(
    {"high": [3.0, 3.0], "open": [2.0, 2.0], "low": [1.0, 5.0], "close": [2.0, 2.0]},
    index=[2, 1],
  )
  with pytest.raises(ValidationError) as exc:
    f(df)
  msg = str(exc.value)
  assert "Ge('high', 'open', 'low') (1/2 rows failed)" in msg
  assert "Ge('high', 'close', 'low') (1/2 rows failed)" in msg
  assert "Index(MonoUp) (1/2 rows failed)" in msg


def test_validation_error_is_value_error_and_picklable() -> None:
  @validate
  def f(x: Validated[pd.Series, Gt(0)]) -> None:
    pass

  with pytest.raises(ValueError, match="Gt") as exc:
    f(pd.Series([-1.0]))

  restored = pickle.loads(pickle.dumps(exc.value))  # noqa: S301
  assert str(restored) == str(exc.value)
  assert restored.function == "f"


def test_fail_fast_stops_at_first_failure() -> None:
  @validate
  def f(a: Validated[pd.Series, Gt(0)], b: Validated[pd.Series, Gt(0)]) -> None:
    pass

  with Overrides(fail_fast=True), pytest.raises(ValidationError) as exc:
    f(pd.Series([-1.0]), pd.Series([-1.0]))
  assert exc.value.arguments == ["a"]
  assert "rows failed" not in str(exc.value)


def test_precondition_failure_skips_remaining_checks() -> None:
  @validate
  def f(x: Validated[pd.Series, Dtype("float64"), Gt(0), MonoUp]) -> None:
    pass

  with pytest.raises(ValidationError) as exc:
    f(pd.Series(["a", "b"]))
  assert len(exc.value.details) == 1
  assert "Dtype(float64): got " in str(exc.value)  # object, or str on pandas 3


def test_parallel_and_chunked_messages_are_well_formed() -> None:
  @validate
  def f(x: Validated[pd.Series, Finite, MonoUp, Gt(0)]) -> None:
    pass

  data = pd.Series(np.r_[np.arange(1.0, 20.0), [np.inf, -3.0]])

  with Overrides(parallel_threshold_rows=10), pytest.raises(ValidationError) as exc:
    f(data)
  assert " -  - " not in str(exc.value)

  with Overrides(chunk_size_rows=5), pytest.raises(ValidationError) as exc:
    f(data)
  assert " -  - " not in str(exc.value)
  assert "/21 rows failed" in str(exc.value)


def test_validator_exceptions_become_failures() -> None:
  def boom(_: object) -> bool:
    raise RuntimeError("kaput")

  @validate
  def f(x: Validated[pd.Series, Is(boom)]) -> None:
    pass

  with pytest.raises(ValidationError, match="kaput"):
    f(pd.Series([1.0]))


def test_warn_only_emits_validation_warning() -> None:
  @validate
  def f(x: Validated[pd.Series, Gt(0)]) -> str:
    del x
    return "ran"

  with Overrides(warn_only=True), pytest.warns(ValidationWarning, match="Gt"):
    assert f(pd.Series([-1.0])) == "ran"


# ---------------------------------------------------------------------------
# Annotation resolution
# ---------------------------------------------------------------------------


def test_unresolvable_annotation_raises_clear_error() -> None:
  def f(x: Validated[pd.Series, UndefinedCheck]) -> None:  # noqa: F821  # pyright: ignore[reportUndefinedVariable]
    pass

  wrapped = validate(f)  # decoration must not fail: names may appear later
  with pytest.raises(TypeError, match=r"cannot evaluate the annotation of 'x'"):
    wrapped(pd.Series([1.0]))


def test_forward_reference_resolved_on_first_call() -> None:
  ns: dict[str, object] = {"validate": validate, "Validated": Validated, "Gt": Gt}
  exec(  # noqa: S102
    "from __future__ import annotations\n"
    "@validate\n"
    "def f(x: Validated[Late, Gt(0)]) -> None: pass\n",
    ns,
  )
  ns["Late"] = pd.Series
  f = ns["f"]
  assert callable(f)
  f(pd.Series([1.0]))
  with pytest.raises(ValidationError):
    f(pd.Series([-1.0]))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_config_set_is_visible_from_other_threads() -> None:
  config.set(warn_only=True)
  seen: list[bool] = []
  t = threading.Thread(target=lambda: seen.append(get_config().warn_only))
  t.start()
  t.join()
  assert seen == [True]


def test_overrides_returns_config_and_works_as_decorator() -> None:
  with Overrides(fail_fast=True) as cfg:
    assert isinstance(cfg, Config)
    assert cfg.fail_fast
    assert get_config() is cfg
  assert not get_config().fail_fast

  @Overrides(warn_only=True)
  def inner() -> bool:
    return get_config().warn_only

  assert inner()
  assert not get_config().warn_only


def test_overrides_rejects_unknown_and_invalid_settings() -> None:
  with pytest.raises(TypeError, match="Unknown setting"):
    Overrides(chunk_size=10)  # pyright: ignore[reportCallIssue]
  with pytest.raises(ValueError, match="chunk_size_rows"), Overrides(chunk_size_rows=0):
    pass


def test_plans_follow_config_changes_per_call() -> None:
  @validate
  def f(x: Validated[pd.Series, Gt(0), MaxDiff(5)]) -> None:
    pass

  data = pd.Series(np.arange(1.0, 50.0))
  f(data)
  with Overrides(use_numba=False):
    f(data)
  with Overrides(chunk_size_rows=7), pytest.raises(ValidationError, match="MaxDiff"):
    f(pd.concat([data, pd.Series([100.0])], ignore_index=True))


# ---------------------------------------------------------------------------
# Validator construction and semantics
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
  ("factory", "error", "match"),
  [
    (lambda: Ge("a"), TypeError, "two or more column names"),
    (lambda: Gt("a", 1), TypeError, "column names only"),
    (Gt, TypeError, "needs a value"),
    (lambda: Between(0, 1, inclusive="bogus"), ValueError, "inclusive"),  # pyright: ignore[reportArgumentType]
    (lambda: Between(2, 1), ValueError, "must not exceed"),
    (lambda: Columns("ab", Gt(0)), TypeError, "list of column names"),
    (lambda: MonoUp(True), TypeError, "positional"),  # pyright: ignore[reportCallIssue]
    (lambda: MaxDiff(-1), ValueError, "non-negative"),
    (lambda: NoTimeGaps("not a duration"), TypeError, "duration"),
    (OneOf, TypeError, "at least one value"),
  ],
)
def test_invalid_construction_fails_early(
  factory: object, error: type[Exception], match: str
) -> None:
  with pytest.raises(error, match=match):
    factory()  # pyright: ignore[reportCallIssue]


def test_reprs_read_like_code() -> None:
  assert repr(Gt(0)) == "Gt(0)"
  assert str(Ge(0.5)) == "Ge(0.5)"
  assert str(Ge("high", "low")) == "Ge('high', 'low')"
  assert str(Between(0, 1)) == "Between(0, 1)"
  assert str(Between(0, 1, inclusive="left")) == "Between(0, 1, inclusive='left')"
  assert str(MonoUp()) == "MonoUp"
  assert str(MonoUp(strict=True)) == "MonoUp(strict=True)"
  assert str(OneOf("a", "b")) == "OneOf('a', 'b')"
  assert str(NoTimeGaps("1min")) == "NoTimeGaps('1min')"
  assert str(Column("a", Gt(0))) == "Column('a', Gt(0))"
  assert str(~Gt(0)) == "Le(0)"


def test_eq_ne_compare_columns() -> None:
  @validate
  def f(df: Validated[pd.DataFrame, Eq("a", "b"), Ne("b", "c")]) -> None:
    pass

  f(pd.DataFrame({"a": [1, 2], "b": [1, 2], "c": [0, 0]}))
  with pytest.raises(ValidationError, match=r"Eq\('a', 'b'\) \(1/2 rows failed\)"):
    f(pd.DataFrame({"a": [1, 2], "b": [1, 3], "c": [0, 0]}))


def test_eq_accepts_non_numeric_values() -> None:
  @validate
  def f(s: Validated[pd.Series, Eq("x")]) -> None:
    pass

  f(pd.Series(["x", "x"]))
  with pytest.raises(ValidationError):
    f(pd.Series(["x", "y"]))


def test_between_and_outside_are_complements() -> None:
  data = pd.Series([-1.0, 0.0, 0.5, 1.0, 2.0])
  for inclusive in ("both", "neither", "left", "right"):
    between = Between(0, 1, inclusive=inclusive)
    outside = Outside(0, 1, inclusive=inclusive)
    inside_mask = between._get_mask_numpy(data.to_numpy())
    outside_mask = outside._get_mask_numpy(data.to_numpy())
    assert (inside_mask ^ outside_mask).all(), inclusive
    assert ~between == outside
    assert ~outside == between


def test_or_with_smart_negation_rejects_nan() -> None:
  @validate
  def f(x: Validated[pd.Series, Gt(0) | Le(0)]) -> None:
    pass

  f(pd.Series([-1.0, 1.0]))
  with pytest.raises(ValidationError):
    f(pd.Series([np.nan]))


def test_nan_tolerant_bounds() -> None:
  @validate
  def f(x: Validated[pd.Series, (Ge(0) & Le(1)) | IsNaN]) -> None:
    pass

  f(pd.Series([0.0, np.nan, 1.0]))
  with pytest.raises(ValidationError):
    f(pd.Series([2.0, np.nan]))


def test_oneof_accepts_a_collection() -> None:
  assert OneOf(["a", "b"]) == OneOf("a", "b")


def test_dtype_supports_extension_dtypes() -> None:
  @validate
  def f(s: Validated[pd.Series, Dtype("category")]) -> None:
    pass

  f(pd.Series(["a"], dtype="category"))
  with pytest.raises(ValidationError, match="category"):
    f(pd.Series(["a"]))


def test_datetime_accepts_any_resolution_and_timezone() -> None:
  @validate
  def f(s: Validated[pd.Series, Datetime]) -> None:
    pass

  f(pd.Series(pd.date_range("2024", periods=3, freq="D")))
  f(pd.Series(pd.date_range("2024", periods=3, freq="D", tz="UTC")))
  f(pd.Series(pd.date_range("2024", periods=3, freq="D").as_unit("s")))
  with pytest.raises(ValidationError, match=r"Datetime: got int64"):
    f(pd.Series([1, 2]))


def test_time_gap_durations() -> None:
  idx = pd.date_range("2024", periods=4, freq="1min", tz="UTC")
  s = pd.Series(range(4), index=idx)

  @validate
  def f(
    x: Validated[pd.Series, Column("v", Finite)] | None = None,  # pyright: ignore[reportArgumentType]
    y: Validated[pd.DatetimeIndex, NoTimeGaps(pd.Timedelta(minutes=1))] = idx,
    z: Validated[pd.DatetimeIndex, MaxGap(60_000_000_000)] = idx,
  ) -> None:
    pass

  f()
  with pytest.raises(
    ValidationError,
    match=r"NoTimeGaps\(Timedelta\(.0 days 00:01:00.\)\) \(1/3 rows failed\)",
  ):
    f(y=s.index.delete(1))


# ---------------------------------------------------------------------------
# Direct validation with check()
# ---------------------------------------------------------------------------


def test_check_direct_validators_and_aliases() -> None:
  s = pd.Series([1.0, 2.0, 3.0])
  assert check(s, NotEmpty, Finite, Positive) is s

  with pytest.raises(
    ValidationError, match=r"Validation failed for .prices.:\n - Positive \(1/2 rows"
  ):
    check(pd.Series([1.0, -2.0]), Finite, Positive, name="prices")

  type Prices = Validated[pd.Series, NotEmpty, Finite, Positive]
  assert check(s, Prices) is s
  assert check(None, Prices | None) is None

  with pytest.raises(ValidationError, match=r"Expected pandas\.Series, got int"):
    check(42, Prices)  # pyright: ignore[reportArgumentType]


def test_check_respects_overrides_and_errors() -> None:
  bad = pd.Series([-1.0])
  with Overrides(warn_only=True), pytest.warns(ValidationWarning, match="Positive"):
    assert check(bad, Positive) is bad

  with Overrides(skip_validation=True):
    assert check(bad, Positive) is bad

  with Overrides(fail_fast=True), pytest.raises(ValidationError) as exc:
    check(bad, Positive)
  assert "rows failed" not in str(exc.value)

  with Overrides(enforce_cow=True):
    assert check(pd.Series([1.0]), Positive).tolist() == [1.0]

  with pytest.raises(TypeError, match="at least one validator"):
    check(bad)
  with pytest.raises(TypeError, match="requires arguments"):
    check(bad, Gt)
  with pytest.raises(TypeError, match="Expected a validator"):
    check(bad, 123)


# ---------------------------------------------------------------------------
# Bare validator class operators and negation
# ---------------------------------------------------------------------------


def test_bare_validator_classes_in_logic_operators() -> None:
  assert (Finite & Positive) == And(Finite(), Positive())
  assert (IsNaN | Gt(0)) == Or(IsNaN(), Gt(0))
  assert (Gt(0) | IsNaN) == Or(Gt(0), IsNaN())
  assert (Positive & Gt(5)) == And(Positive(), Gt(5))
  assert (Gt(5) & Positive) == And(Gt(5), Positive())
  assert (~Positive) == NonPositive()
  assert (~NotEmpty) == Empty()
  assert (~Empty) == NotEmpty()

  # Non-validator union types still work as standard type annotations.
  union = BaseValidator | None
  assert type(None) in union.__args__

  with pytest.raises(TypeError, match="requires arguments"):
    _ = ~Gt  # pyright: ignore[reportOperatorIssue]
  with pytest.raises(TypeError, match="requires arguments"):
    _ = Gt & Positive  # pyright: ignore[reportOperatorIssue]

  @validate
  def f(x: Validated[pd.Series, IsNaN | Positive]) -> None:
    pass

  f(pd.Series([1.0, np.nan]))
  with pytest.raises(ValidationError):
    f(pd.Series([-1.0, np.nan]))


def test_not_negates_row_wise_for_non_numpy_validators() -> None:
  @validate
  def f(s: Validated[pd.Series, Not(OneOf("a", "b"))]) -> None:
    pass

  f(pd.Series(["c", "d"]))
  with pytest.raises(ValidationError, match=r"1/2 rows failed"):
    f(pd.Series(["a", "c"]))
  with pytest.raises(ValidationError):
    f(pd.Series(["a", "b"]))

  @validate
  def g(s: Validated[pd.Series, Not(Is(lambda x: x > 0))]) -> None:
    pass

  g(pd.Series([-1, 0]))
  with pytest.raises(ValidationError, match=r"1/2 rows failed"):
    g(pd.Series([1, -1]))

  assert Not(Index(Gt(0))).uses_index


# ---------------------------------------------------------------------------
# NaN, NaT, nullable dtypes, and Index masks
# ---------------------------------------------------------------------------


def test_ne_and_notoneof_reject_nan_and_support_nullable_dtypes() -> None:
  with pytest.raises(ValidationError):
    check(pd.Series([1.0, np.nan]), Ne(0))
  check(pd.Series([1.0, np.nan]), Ne(0) | IsNaN)

  # Numba path for Ne (scalar and column comparison)
  with Overrides(numba_threshold=0):
    with pytest.raises(ValidationError):
      check(pd.Series([1.0, np.nan]), Ne(0))
    df_nan = pd.DataFrame({"a": [1.0, np.nan], "b": [2.0, 2.0]})
    with pytest.raises(ValidationError):
      check(df_nan, Ne("a", "b"))

  with pytest.raises(ValidationError):
    check(pd.Series(["c", None]), NotOneOf("a", "b"))
  check(pd.Series(["c", np.nan]), NotOneOf("a", "b") | IsNaN)

  nullable = pd.Series([1, pd.NA], dtype="Int64")
  with pytest.raises(ValidationError):
    check(nullable, OneOf(1, 2))
  with pytest.raises(ValidationError):
    check(nullable, NotOneOf(2, 3))

  # IsNaN / NotNaN work across non-float dtypes (strings, datetimes, Int64)
  check(pd.Series(["a", "b"]), NotNaN)
  with pytest.raises(ValidationError):
    check(pd.Series(["a", None]), NotNaN)
  with pytest.raises(ValidationError):
    check(pd.Series(pd.to_datetime(["2024-01-01", "NaT"])), NotNaN)
  with pytest.raises(ValidationError):
    check(nullable, NotNaN)
  check(pd.Series([None, np.nan], dtype=object), IsNaN)


def test_index_masks_do_not_crash() -> None:
  s = pd.Series([1.0, 2.0, 3.0], index=pd.Index([-1.0, 5.0, 20.0]))
  with pytest.raises(ValidationError, match=r"Index\(Gt\(0\)\) \(1/3 rows failed\)"):
    check(s, Index(Gt(0) & Lt(10)))
  res = (Gt(0) & Lt(10)).validate(s.index, ValidationContext(root_data=s.index))
  assert not res.success
  assert res.mask is not None
  with pytest.raises(ValidationError, match=r"1/3 rows failed"):
    check(s, Index(Gt(10) | Lt(0)))
  with pytest.raises(ValidationError, match=r"2/3 rows failed"):
    check(s, Index(Not(Gt(0))))
  with Overrides(chunk_size_rows=2), pytest.raises(ValidationError):
    check(s, Index(MaxDiff(2)))
  check(pd.Index([1, 2]), NotEmpty)
  with pytest.raises(ValidationError):
    check(pd.Index([]), NotEmpty)


def test_time_gaps_handle_nat_and_sequence_validators_reject_dataframe() -> None:
  with pytest.raises(ValidationError):
    check(pd.Series(pd.to_datetime(["NaT"])), MaxGap("1D"))
  with pytest.raises(ValidationError, match=r"1/2 rows failed"):
    check(pd.Series(pd.to_datetime(["2024-01-01", "NaT"])), MaxGap("1D"))
  with pytest.raises(ValidationError, match=r"2/2 rows failed"):
    check(pd.Series(pd.to_datetime(["NaT", "2024-01-01"])), NoTimeGaps("1D"))

  df = pd.DataFrame({"a": [1.0, 2.0], "b": [3.0, 4.0]})
  for v in (Unique(), MonoUp(), NoTimeGaps("1D"), MaxGap("1D")):
    with pytest.raises(ValidationError, match="requires a Series or Index"):
      check(df, v)


def test_numba_leading_nan_rejected_for_monotonic_and_diff() -> None:
  s = pd.Series([np.nan, 1.0, 2.0])
  with Overrides(numba_threshold=0):
    with pytest.raises(ValidationError):
      check(s, MonoUp, MaxDiff(5))
    with pytest.raises(ValidationError):
      check(pd.Series([np.nan]), MonoUp, MaxDiff(5))


@pytest.mark.parametrize(
  ("factory", "error", "match"),
  [
    (lambda: Gt(float("nan")), ValueError, "NaN"),
    (lambda: Eq(float("nan")), ValueError, "NaN"),
    (lambda: Between(float("nan"), 1), ValueError, "NaN"),
    (lambda: Between("a", "z"), TypeError, "real numbers"),  # pyright: ignore[reportArgumentType]
    (lambda: MaxDiff(float("nan")), ValueError, "NaN"),
    (lambda: MaxGap("-1min"), ValueError, "non-negative"),
    (lambda: Shape(rows=-1), ValueError, "rows"),
    (lambda: Shape(cols=-1), ValueError, "cols"),
    (lambda: Columns([], Gt(0)), TypeError, "at least one column"),
    (And, TypeError, "at least one validator"),
    (Or, TypeError, "at least one validator"),
  ],
)
def test_additional_invalid_construction_fails_early(
  factory: object, error: type[Exception], match: str
) -> None:
  with pytest.raises(error, match=match):
    factory()  # pyright: ignore[reportCallIssue]


def test_staticmethod_and_classmethod_decorator_order() -> None:
  class Ops:
    @validate
    @staticmethod
    def s_above(x: Validated[pd.Series, Positive]) -> float:
      return float(x.sum())

    @validate
    @classmethod
    def c_above(cls, x: Validated[pd.Series, Positive]) -> str:
      return f"{cls.__name__}:{len(x)}"

  assert Ops.s_above(pd.Series([1.0, 2.0])) == 3.0
  with pytest.raises(ValidationError, match="Positive"):
    Ops.s_above(pd.Series([-1.0]))

  assert Ops.c_above(pd.Series([1.0, 2.0])) == "Ops:2"
  with pytest.raises(ValidationError, match="Positive"):
    Ops.c_above(pd.Series([-1.0]))


def test_chunked_respects_precondition_and_exports_context() -> None:
  assert ValidationContext is not None
  with Overrides(chunk_size_rows=2), pytest.raises(ValidationError) as exc:
    check(pd.Series([1.0, 2.0, -3.0, 4.0]), Shape(rows=2), Positive)
  assert len(exc.value.details) == 1
  assert "Shape(rows=2): got 4 rows" in str(exc.value)


def test_column_or_and_not_behave_correctly() -> None:
  # Both columns fail -> Or must fail (not silently succeed due to padded True masks)
  df_both_bad = pd.DataFrame({"a": [-1.0, -2.0], "b": [-3.0, -4.0]})
  with pytest.raises(ValidationError):
    check(df_both_bad, Column("a", Gt(0)) | Column("b", Gt(0)))

  # Each row satisfies at least one column -> Or passes
  df_mixed = pd.DataFrame({"a": [1.0, -2.0], "b": [-3.0, 4.0]})
  check(df_mixed, Column("a", Gt(0)) | Column("b", Gt(0)))

  # Not(Column("a", Gt(0))) only negates column "a", unaffected by column "b"
  df_neg_a = pd.DataFrame({"a": [-1.0, -2.0], "b": [10.0, 20.0]})
  check(df_neg_a, Not(Column("a", Gt(0))))
  with pytest.raises(ValidationError, match=r"1/2 rows failed"):
    check(pd.DataFrame({"a": [1.0, -2.0], "b": [10.0, 20.0]}), Not(Column("a", Gt(0))))


def test_numba_multi_column_dataframe_with_index_or_sequence_is_safe() -> None:
  # Multi-column DataFrame + MaxDiff must not diff across column boundaries in Numba
  df = pd.DataFrame(
    {"a": [1.0, 2.0, 3.0], "b": [100.0, 101.0, 102.0]},
    index=pd.Index([10.0, 20.0, 30.0]),
  )
  with Overrides(numba_threshold=0):
    check(df, Finite, MaxDiff(5))
    check(df, Finite, Index(Gt(0)))
    with pytest.raises(ValidationError, match=r"Index\(Gt\(15\)\)"):
      check(df, Finite, Index(Gt(15)))


def test_check_rejects_none_unless_optional() -> None:
  with pytest.raises(ValidationError, match="Expected non-None value"):
    check(None, NotEmpty)
  with pytest.raises(ValidationError, match="Expected non-None value"):
    check(None, Positive)
