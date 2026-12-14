# datawarden

![CI](https://github.com/sencer/datawarden/actions/workflows/ci.yml/badge.svg)
![codecov](https://codecov.io/gh/sencer/datawarden/branch/master/graph/badge.svg)

**Declarative, JIT-accelerated data validation for pandas, written as type hints.**

```python
@validate
def returns(prices: Validated[pd.Series, NotEmpty, Finite, Gt(0)]) -> pd.Series:
    return prices.pct_change()
```

The constraints live in the signature, type checkers see a plain `pd.Series`, and
`@validate` checks every call. Chains of checks are fused into a single pass and,
for large inputs, compiled with Numba.

---

## Installation

```bash
pip install datawarden            # or: uv add datawarden
pip install 'datawarden[numba]'   # with Numba-compiled kernels for large inputs
```

Requires Python 3.12+. Numba is optional: without it every check runs on plain
NumPy/pandas and gives the same results, only slower on large inputs.

---

## Quick start

```python
import numpy as np
import pandas as pd
from datawarden import Finite, Gt, NotEmpty, Validated, validate

@validate
def calculate_returns(
    prices: Validated[pd.Series, NotEmpty, Finite, Gt(0)],
    threshold: float = 0.01,          # not Validated: passed through untouched
) -> pd.Series:
    return prices.pct_change()

calculate_returns(pd.Series([100.0, 102.0, 101.0]))   # OK

calculate_returns(pd.Series([100.0, np.nan, -1.0]))
# ValidationError: Validation failed in 'calculate_returns':
#  - argument 'prices': Gt(0) (2/3 rows failed)
#  - argument 'prices': Finite (1/3 rows failed)
```

---

## How validation works

* `Validated[T, check, ...]` is `typing.Annotated`. The value must be an instance of
  `T` (`float` also accepts `int`), then every check must pass. Type arguments for
  pandas-stubs are fine: `Validated[pd.Series[float], Gt(0)]` (with
  `from __future__ import annotations`).
* **Arguments and the return value** are validated. Annotate the return type with
  `Validated[...]` to check what the function produces.
* `Validated[...] | None`, and any parameter whose default is `None`, accepts `None`.
* Checks without arguments can be written bare: `Finite` and `Finite()` are the same.
* `*args` and `**kwargs` annotations apply to each element, reported as
  `args[0]` / `kwargs["name"]`.
* **All failures are reported together**: every failing argument and every failing check,
  each with the number of offending rows.
* **NaN fails every check** unless you allow it explicitly with `| IsNaN`.
* Works with `pd.Series`, `pd.DataFrame`, `pd.Index`, NumPy arrays and plain scalars,
  and on sync functions, `async` functions, methods, `staticmethod`, and `classmethod`.
  Validated functions are thread-safe.

### Direct validation with `check`

To validate a value outside a function signature, call `check(data, *validators)` —
it runs the same optimized pipeline, respects `Overrides`, and returns `data` unchanged:

```python
from datawarden import Finite, NotEmpty, Positive, Validated, check

prices = check(raw_prices, NotEmpty, Finite, Positive, name="prices")
# ValidationError: Validation failed for 'prices':
#  - Positive (1/2 rows failed)

type Prices = Validated[pd.Series, NotEmpty, Finite, Positive]
prices = check(raw_prices, Prices)   # also checks the type and | None
```

### Scalars and arrays

```python
@validate
def place_order(
    side: Validated[str, OneOf("buy", "sell")],
    qty: Validated[int, Gt(0)],
    limit: Validated[float, Positive] | None = None,
    weights: Validated[np.ndarray, Finite, Between(0, 1)] | None = None,
) -> None: ...
```

### Errors

Every failure line names the check exactly as it is written in the annotation,
followed by details or the number of offending rows:

```text
Validation failed in 'process_ohlc':
 - argument 'df': Index(MonoUp) (1/2 rows failed)
 - argument 'df': Column('close', Positive) (1/2 rows failed)
 - argument 'df': Column('volume'): column not found
```

```python
try:
    calculate_returns(bad)
except ValidationError as e:     # also a ValueError
    e.function                   # 'calculate_returns'
    e.arguments                  # ['prices']  ('return' for the return value)
    e.results["prices"][0].mask  # boolean Series, False marks the offending rows
```

With `warn_only=True` a `ValidationWarning` is emitted instead and the function runs.
With `fail_fast=True` validation stops at the first failure and skips the row counts.

---

## Composing checks

```python
from datawarden import Ge, IsNaN, Le, Not

UnitInterval = Validated[pd.Series, Ge(0) & Le(1)]
UnitOrMissing = Validated[pd.Series, (Ge(0) & Le(1)) | IsNaN]
PositiveOrMissing = Validated[pd.Series, IsNaN | Positive]   # bare classes work too
NotZero = Validated[pd.Series, ~Eq(0)]                       # same as Ne(0)
NonPos = Validated[pd.Series, ~Positive]                     # same as NonPositive
```

`&`, `|` and `~` build `And`, `Or` and negations (on both instances and bare
zero-argument classes). `~` picks the natural opposite
(`~Gt(0)` is `Le(0)`, `~Between(0, 1)` is `Outside(0, 1)`, `~OneOf(...)` is `NotOneOf(...)`,
`~Finite` is `Infinite`, `~NotEmpty` is `Empty`), and NaN still fails it. `Not(check)`
is the literal complement and does accept NaN.

Checks that can never pass together (`Gt(0) & Le(0)`, `Finite & ~Finite`, or
`Gt(10), Lt(5)` in one annotation) raise `LogicError` when the function is decorated.

Reusable constraints are just type aliases:

```python
type Prices = Validated[pd.Series, NotEmpty, Finite, Positive]

@validate
def vwap(price: Prices, volume: Validated[pd.Series, NonNegative]) -> float: ...
```

---

## DataFrames

```python
from datawarden import Column, Columns, Ge, Index, MonoUp, Unique, Datetime

@validate
def process_ohlc(
    df: Validated[
        pd.DataFrame,
        Columns(["open", "high", "low", "close"], Finite, Positive),
        Column("volume", NonNegative),
        Ge("high", "open", "low"),       # row-wise: high >= open >= low
        Ge("high", "close", "low"),
        Index(Datetime, MonoUp, Unique),
    ],
) -> pd.DataFrame: ...
```

* `Column(name, *checks)` / `Columns([names], *checks)` check particular columns; a missing
  column is a failure.
* `Gt/Ge/Lt/Le/Eq/Ne` with two or more column names compare columns row by row (chained).
* Comparisons and `Between`/`Outside` also take timestamps and durations:
  `Index(Datetime, Ge(pd.Timestamp("2020-01-01")))`, `Column("hold", Le(pd.Timedelta("1D")))`.
* `Index(*checks)` checks the index of a Series or DataFrame.
* A frame-wide numeric check (a comparison, `Finite`, `NotNaN`, `Between`, …) applies to
  every column **without** its own `Column(...)` check. A column check overrides the
  frame-wide default for that column:

  ```python
  # every column >= 0, except "pnl", which only has to be finite
  Validated[pd.DataFrame, Ge(0), Column("pnl", Finite)]
  ```

---

## Streaming and large data

Sequence checks (`MonoUp`, `MonoDown`, `MaxDiff`, `MinDiff`, `NoTimeGaps`, `MaxGap`)
carry their state across chunks, so validating in pieces gives the same answer as
validating everything at once:

```python
from datawarden import Overrides

with Overrides(chunk_size_rows=1_000_000):
    ingest(huge_df)    # validated chunk by chunk, with bounded memory
```

Checks that need the whole dataset (`Unique`, `Shape(rows=...)`, `Is`) still see all of it.

---

## Configuration

Change settings for a block of code (thread- and asyncio-safe, nestable), for one
function, or process-wide:

```python
from datawarden import Overrides, config, get_config

with Overrides(warn_only=True) as cfg:      # context manager
    run_pipeline()

@Overrides(chunk_size_rows=500_000)         # decorator
def nightly_job(): ...

config.set(use_numba=False)                 # process-wide default
get_config()                                # settings in effect here
```

| Setting | Default | Env variable | Meaning |
| :--- | :--- | :--- | :--- |
| `skip_validation` | `False` | `DATAWARDEN_SKIP_VALIDATION` | Don't validate. Functions decorated while set are returned unwrapped. |
| `warn_only` | `False` | `DATAWARDEN_WARN_ONLY` | Emit `ValidationWarning` instead of raising. |
| `fail_fast` | `False` | `DATAWARDEN_FAIL_FAST` | Stop at the first failure; skip row counts. |
| `chunk_size_rows` | `None` | `DATAWARDEN_CHUNK_SIZE` | Validate longer inputs in chunks of this size. |
| `use_numba` | `True` | `DATAWARDEN_USE_NUMBA` | Allow Numba kernels (always off when Numba is not installed). |
| `numba_threshold` | `5000` | `DATAWARDEN_NUMBA_THRESHOLD` | Minimum rows before Numba kernels are used. |
| `parallel_threshold_rows` | `100000` | `DATAWARDEN_PARALLEL_THRESHOLD` | Minimum rows before independent checks run in threads. |
| `max_workers` | `4` | `DATAWARDEN_MAX_WORKERS` | Thread pool size. |
| `enforce_cow` | `False` | `DATAWARDEN_ENFORCE_COW` | Validate with pandas Copy-on-Write enabled. |

> [!TIP]
> `Overrides(skip_validation=True)` around an import disables validation inside a library
> that uses datawarden, at zero cost: its functions are left undecorated.

---

## Validators

| Group | Validators |
| :--- | :--- |
| Comparison | `Gt(v)`, `Ge(v)`, `Lt(v)`, `Le(v)`, `Eq(v)`, `Ne(v)` (`v` a number, `pd.Timestamp` or `pd.Timedelta`); with column names: `Ge("a", "b", ...)` |
| Sign | `Positive`, `NonNegative`, `Negative`, `NonPositive` |
| Range | `Between(lo, hi, inclusive="both")`, `Outside(lo, hi, inclusive="both")` (`inclusive` as in `Series.between`; numbers or timestamps) |
| Missing / infinite | `Finite` (no NaN, no ±inf), `NotNaN`, `IsNaN`, `Infinite` |
| Membership | `OneOf(*values)`, `NotOneOf(*values)` (also accept a list) |
| Sequence | `MonoUp(strict=False)`, `MonoDown(strict=False)`, `MaxDiff(v)`, `MinDiff(v)`, `Unique` |
| Time series | `NoTimeGaps(freq)`, `MaxGap(duration)` (`"1min"`, `pd.Timedelta`, or nanoseconds) |
| Structure | `NotEmpty`, `Empty`, `Shape(rows=None, cols=None)`, `Dtype(dtype)`, `Datetime` |
| DataFrame | `Column(name, *checks)`, `Columns([names], *checks)`, `Index(*checks)` |
| Custom | `Is(predicate)` (vectorized), `Rows(predicate)` (row by row) |
| Logic | `&` / `And`, `\|` / `Or`, `~`, `Not(check)`, `Pass` (always passes), `Fail` (always fails) |

### Custom validators

Use `Is` for one-off checks. The predicate receives the whole Series/DataFrame (or the
scalar) and returns a boolean or a boolean mask:

```python
Validated[pd.Series, Is(lambda s: s.str.len() <= 12, name="short symbol")]
```

For reusable checks, subclass `BaseValidator`:

```python
from datawarden import BaseValidator, ValidationContext, ValidationResult

class EvenLength(BaseValidator):
    def validate(self, data, context: ValidationContext) -> ValidationResult:
        if len(data) % 2 == 0:
            return ValidationResult(success=True)
        # Start the message with the check itself, like the built-in validators.
        return ValidationResult(success=False, message=f"{self}: odd length {len(data)}")
```

Optional class attributes: `priority` (lower runs first), `precondition = True` (skip the
remaining checks if this one fails). Override `chunkable` to return `False` if the check
needs the whole dataset at once.

---

## Performance

With the `numba` extra installed, consecutive element-wise checks are fused into one Numba kernel, compiled once and cached
on disk (`~/.cache/datawarden`). Bounds are simplified at decoration time
(`Gt(0) & Gt(5)` → `Gt(5)`), and contradictions (`Gt(10) & Lt(5)`) raise `LogicError` when
the function is decorated. Cheap structural checks run before expensive ones.

| Operation (10M rows) | Hand-written pandas | datawarden (JIT) |
| :--- | :--- | :--- |
| `Ge(0) & Le(1)` | ~19 ms | ~2.6 ms |
| `MonoUp` | ~26 ms | ~17 ms |
| Multi-column `Ge("high", "low")` | ~8.4 ms | ~5.6 ms |

Measured on a 4-core Intel i5-7500T with float64 data, best of 15 runs, including
the decorator. "Hand-written pandas" is the equivalent one-liner, such as
`((s >= 0) & (s <= 1)).all()`.

With validation skipped, a decorated function costs about 0.4 µs more per call than an
undecorated one (`benchmarks/ci_regression.py`). Functions decorated while `skip_validation`
is on (e.g. `Overrides(skip_validation=True)` around an import) are left unwrapped and
cost nothing.

---

## License

MIT. See [LICENSE](LICENSE).
