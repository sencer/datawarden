# Changelog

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

### Changed (may affect existing code)

- Error message format: `Validation failed in 'f':` followed by one
  ` - argument 'x': <check> (n/m rows failed)` line per failure. Checks print as code:
  `Gt(0)` instead of `>0.0`.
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
