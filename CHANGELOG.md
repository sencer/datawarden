# Changelog

## Unreleased

### Changed

- Numba is now an optional dependency: install it with `pip install 'datawarden[numba]'`.
  Without it, `use_numba` is always `False` and every check runs on NumPy/pandas with
  the same results. Previously a missing Numba was only handled by failing to compile
  a kernel on every large call.

## 0.2.0

A pass over the public API so it behaves consistently and does what the annotations say.

### Fixed

- Validated functions called from a thread other than the importing one crashed with
  `LookupError`. Defaults set with `config.set()` are now visible from every thread;
  `Overrides` stays per-thread / per-task.
- `Validated[pd.Series, NotNaN]` on its own crashed with a `TypeError` (the optimizer
  inserted the `NotNaN` class instead of an instance).
- Error messages from parallel and chunked validation were prefixed twice (` -  - `),
  and chunked validation lost the failed-row counts.
- `Gt(0) | Le(0)` was simplified to "always pass" and silently accepted NaN. Only the
  exact complement (`A | Not(A)`) is folded now.
- Plans were re-optimized in place when settings changed, which raced with other
  threads. Plans are now immutable and cached per setting combination.
- Annotations that could not be resolved (e.g. names imported only under
  `TYPE_CHECKING` with `from __future__ import annotations`) silently disabled all
  validation of the function. They are retried on the first call and then raise a
  clear `TypeError`. Names defined in an enclosing function now resolve.
- Converting durations for `NoTimeGaps`/`MaxGap` went through float seconds; it is exact now.
- `Dtype("category")` and other pandas extension dtypes are supported.
- `Not(check)` now negates row-by-row for non-NumPy validators that return masks
  (such as `OneOf`, `Is`, `Rows`, multi-column comparisons) instead of inverting
  whole-object pass/fail. `Not` also forwards `uses_index` for Numba index checks.
- `Ne` and `NotOneOf` now reject `NaN`/`NA` consistently with every other validator
  and with the documented `~` contract. `OneOf`/`NotOneOf` and `IsNaN`/`NotNaN` now
  work across all pandas dtypes (strings, datetimes, nullable `Int64`, etc.).
- `And`/`Or`/`Not` and `MaxDiff`/`MinDiff` no longer crash with `AttributeError`
  when producing failure masks on `pd.Index`.
- `NoTimeGaps`/`MaxGap` handle `NaT` without int64 overflow and reject negative durations.
- `MonoUp`/`MonoDown` and `MaxDiff`/`MinDiff` Numba kernels reject leading `NaN`s.
- `Unique`, `MonoUp`/`MonoDown`, and `NoTimeGaps`/`MaxGap` report clear messages when
  applied to a DataFrame instead of raising `AttributeError`/`ValueError`.
- Chunked validation now respects `precondition` checks; return validation respects
  `enforce_cow`.
- Fixed `Column(...) | Column(...)` and `Not(Column(...))` returning wrong results due
  to Numba 1D raveling and padded DataFrame masks.
- Fixed Numba 1D raveling on multi-column DataFrames when combined with `Index(...)`
  (out-of-bounds index access) or cross-row checks like `MaxDiff` (cross-column diffs).
- A stateful check listed twice (`MonoUp, MonoUp`, or one instance reused) failed
  with "broken between chunks" on valid data. Repeated identical checks now run once.
- Stateful checks inside `|`, `&` or `Not` (e.g. `MinDiff(1) | IsNaN`) lost their state
  between chunks and could pass invalid data when `chunk_size_rows` was set.
- `Not(check)` on empty data gave different answers with and without Numba; row-wise
  checks now pass on empty data in every mode (`~Empty` still fails, as it should).
- `MaxDiff`/`MinDiff` crashed on an empty multi-column DataFrame.
- `Validated[Gt(0), pd.Series]` (arguments swapped) silently disabled validation; it
  now raises `TypeError` when the function is decorated.
- `*args` / `**kwargs` annotated with `Validated[...]` were checked as a whole tuple /
  dict (and always failed the type check); each element is checked now.
- `enforce_cow=True` emitted a deprecation warning on pandas 3, where Copy-on-Write
  is always on; it is a no-op there now.

### Added

- **Return values** annotated with `Validated[...]` are validated.
- **Scalars and NumPy arrays**: `Validated[float, Gt(0)]`, `Validated[str, OneOf(...)]`,
  `Validated[np.ndarray, Finite]`. A `float` annotation accepts `int` (not `bool`).
- **All failures reported together**: every failing argument and every failing check in
  one `ValidationError`, including each failing part of a fused check, each with row counts.
- `ValidationError` has structured `function`, `arguments`, `results` (with masks) and
  `details`, is a `ValueError` subclass, and is picklable.
- `ValidationWarning` (a `UserWarning`) is used for `warn_only`.
- `Eq` and `Ne` compare columns like the other comparisons: `Eq("a", "b")`.
- A parameter whose default is `None` accepts `None`.
- `@validate()` works as well as `@validate`; `async` functions and PEP 695 `type`
  aliases are supported.
- `Overrides` returns the active `Config` from `with ... as cfg` and works as a decorator.
  `config.reset()` restores the defaults.
- `MinDiff`, `Config`, `config` and `ValidationWarning` are exported at the top level.
- Validators have code-like reprs (`Gt(0)`, `Between(0, 1)`, `MonoUp(strict=True)`).
- Validators check their arguments when constructed: `Ge("a")`, `Between(0, 1, inclusive="x")`,
  `Between(2, 1)`, `Columns("a", ...)`, `MaxDiff(-1)` and invalid durations fail with a clear message.
- `OneOf`/`NotOneOf` also accept a single list: `OneOf(["a", "b"])`.
- **Direct validation**: `check(data, *validators, name="value")` validates a value
  imperatively (also accepting a `Validated[...]` type alias) and returns it unchanged.
- **Bare validator classes in logic operators**: `Finite & Positive`, `IsNaN | Gt(0)`,
  `~Positive`, `~NotEmpty` work symmetrically with instances.
- `@validate` works in either order with `@staticmethod` and `@classmethod`.
- `NotEmpty` and `Empty` negate to each other and work on `pd.Index`.
- `ValidationContext` is exported at the top level for custom validators.
- `And()`, `Or()`, `Columns([])`, `Shape(rows=-1)`, `NaN` bounds, and negative gap
  durations fail early at construction time.
- **Datetime bounds**: comparisons and `Between`/`Outside` accept `pd.Timestamp`,
  `pd.Timedelta`, `datetime`, `date`, `timedelta` and NumPy datetimes:
  `Index(Datetime, Ge(pd.Timestamp("2020-01-01")))`.
- `pd.Series[float]` and other pandas-stubs type arguments work in annotations
  (with `from __future__ import annotations`, or on Python 3.14).
- `Pass` and `Fail` are documented.

### Changed (may affect existing code)

- Error message format: `Validation failed in 'f':` followed by one
  ` - argument 'x': <check> (n/m rows failed)` line per failure. Every line starts with
  the check as written (`Gt(0)`, `Column('a', Positive)`, `Index(MonoUp)`), optionally
  followed by `: detail` (`NotEmpty: data is empty`, `Shape(rows=2): got 3 rows`,
  `Dtype(int64): got float64`). Identical lines are reported once.
- `check()` errors read `Validation failed for '<name>':` followed by the failures.
- `~Finite` is now `Infinite` and `~Infinite` is `Finite`: like every other `~`, they
  reject NaN. Use `Not(Finite)` or `~Finite | IsNaN` to accept NaN.
- `A & ~A` (e.g. `Gt(0) & Le(0)`) raises `LogicError` when the function is decorated,
  like `Gt(0), Le(0)` already did, instead of failing on every call.
- `NotIsNaN` is deprecated (use `NotNaN`) and no longer in `__all__`.
- `fail_fast=True` now means "stop at the first failure" (it previously only skipped
  computing masks inside Numba kernels).
- A check that raises an exception is reported as a validation failure instead of
  propagating the exception.
- Single numeric checks respect `numba_threshold` like fused checks do, so inputs smaller
  than the threshold no longer trigger JIT compilation. Set `numba_threshold=0` for the
  old behavior.
- `Outside(lo, hi)` defaults to `inclusive="both"` and is the exact opposite of
  `Between(lo, hi, inclusive=...)`: `Outside(0, 1)` now rejects 0 and 1.
  `~Between(...)` returns the matching `Outside(...)`.
- `MonoUp`/`MonoDown` take `strict` as a keyword only: `MonoUp(strict=True)`.
- When a precondition check (type, `Dtype`, `Shape`) fails, the remaining checks for
  that argument are skipped.
- Boolean environment variables also accept `1`, `yes` and `on`.
- `loguru` is no longer a runtime dependency.
