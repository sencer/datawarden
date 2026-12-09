"""The ``@validate`` decorator and the machinery that plans and runs checks."""

from __future__ import annotations

import atexit
import concurrent.futures
from contextlib import suppress
import contextvars
from dataclasses import dataclass
from functools import wraps
import inspect
import threading
from types import UnionType
from typing import (
  TYPE_CHECKING,
  Annotated,
  TypeAliasType,
  Union,
  cast,
  get_args,
  get_origin,
  get_type_hints,
  overload,
  override,
)
import warnings

import numpy as np
import pandas as pd

from .backends.numba import run_numba_validation
from .config import get_config
from .context import CHUNKED_EXECUTION_KEY, FULL_DATA_EXECUTION_KEY, ValidationContext
from .exceptions import RETURN_KEY, LogicError, ValidationError, ValidationWarning
from .validators import (
  SUCCESS,
  And,
  BaseValidator,
  Column,
  Finite,
  Ge,
  Gt,
  Is,
  IsInstance,
  Le,
  Lt,
  NotNaN,
  NumericValidator,
  PandasLike,
  Priority,
  ValidationResult,
)

if TYPE_CHECKING:
  from collections.abc import Awaitable, Callable, Coroutine, Mapping

  import numpy.typing as npt

  from .config import Config

Validated = Annotated
"""Alias of :data:`typing.Annotated`: ``Validated[pd.Series, Finite, Gt(0)]``."""

NUMBA_FUSION_THRESHOLD = 2
_PANDAS_TYPES = (pd.Series, pd.DataFrame, pd.Index)

type Failures = dict[str, list[ValidationResult]]


# ---------------------------------------------------------------------------
# Thread pool for parallel checks
# ---------------------------------------------------------------------------

_executors: dict[int, concurrent.futures.ThreadPoolExecutor] = {}
_executors_lock = threading.Lock()
MAX_EXECUTOR_CACHE_SIZE = 8


def _shutdown_executors() -> None:
  with _executors_lock:
    for executor in _executors.values():
      executor.shutdown(wait=True)


_ = atexit.register(_shutdown_executors)


def _get_executor(max_workers: int) -> concurrent.futures.ThreadPoolExecutor:
  with _executors_lock:
    if (executor := _executors.pop(max_workers, None)) is None:
      if len(_executors) >= MAX_EXECUTOR_CACHE_SIZE:
        # Evicted executors are shut down by the GC once no longer referenced.
        _ = _executors.pop(next(iter(_executors)))
      executor = concurrent.futures.ThreadPoolExecutor(max_workers=max_workers)
    _executors[max_workers] = executor  # (re)insert as most recently used
    return executor


# ---------------------------------------------------------------------------
# Annotation parsing
# ---------------------------------------------------------------------------


def _unalias(hint: object) -> object:
  while isinstance(hint, TypeAliasType):
    hint = hint.__value__
  return hint


def _unwrap_annotation(hint: object) -> tuple[object, bool]:
  """Find the ``Validated[...]`` part of a hint and whether ``None`` is allowed."""
  hint = _unalias(hint)
  origin = get_origin(hint)
  if origin is not Union and origin is not UnionType:
    return hint, False

  args = [_unalias(a) for a in get_args(hint)]
  allow_none = type(None) in args
  for arg in args:
    if get_origin(arg) is Annotated:
      return arg, allow_none
  return hint, allow_none


def _extract_validators(args: tuple[object, ...]) -> list[BaseValidator[PandasLike]]:
  """Instantiate validators from ``Annotated`` metadata; other metadata is ignored."""
  validators: list[BaseValidator[PandasLike]] = []
  for v in args:
    if isinstance(v, BaseValidator):
      validators.append(cast("BaseValidator[PandasLike]", v))
    elif isinstance(v, type) and issubclass(v, BaseValidator):
      try:
        validators.append(cast("BaseValidator[PandasLike]", v()))
      except TypeError as e:
        raise TypeError(
          f"Validator {v.__name__} requires arguments; write {v.__name__}(...)"
        ) from e
  return validators


def _looks_validated(annotation: str) -> bool:
  return "Validated" in annotation or "Annotated" in annotation


def _raw_annotations(func: Callable[..., object]) -> dict[str, object]:
  try:
    return dict(inspect.get_annotations(func))
  except (NameError, TypeError, AttributeError):
    pass
  # Python 3.14+: lazily evaluated annotations that cannot be evaluated yet.
  try:
    import annotationlib  # noqa: PLC0415  # pyright: ignore[reportMissingImports]

    return dict(
      inspect.get_annotations(func, format=annotationlib.Format.STRING)  # pyright: ignore[reportCallIssue, reportUnknownMemberType, reportUnknownArgumentType]
    )
  except (ImportError, NameError, TypeError, AttributeError):
    return {}


def _resolve_type_hints(
  func: Callable[..., object],
  localns: Mapping[str, object] | None = None,
) -> tuple[dict[str, object], dict[str, Exception]]:
  """Resolve annotations, one by one if needed.

  ``localns`` holds the names visible where the function was defined (for
  functions defined inside other functions). Returns the hints that could be
  resolved and, for unresolvable annotations that look like they carry
  validators, the error raised while resolving them.
  """
  try:
    return get_type_hints(func, localns=dict(localns or {}), include_extras=True), {}
  except Exception:  # noqa: BLE001, S110 (fall back to per-annotation resolution)
    pass

  target = inspect.unwrap(func)
  globalns = cast("dict[str, object]", getattr(target, "__globals__", {}))
  hints: dict[str, object] = {}
  errors: dict[str, Exception] = {}
  for name, annotation in _raw_annotations(func).items():
    if not isinstance(annotation, str):
      hints[name] = annotation
      continue
    try:
      hints[name] = eval(annotation, globalns, dict(localns or {}))  # noqa: S307
    except Exception as e:  # noqa: BLE001
      if _looks_validated(annotation):
        errors[name] = e
  return hints, errors


def _is_pandas_type(tp: object) -> bool:
  if isinstance(tp, type):
    return issubclass(tp, _PANDAS_TYPES)
  if get_origin(tp) in {Union, UnionType}:
    return all(_is_pandas_type(a) for a in get_args(tp))
  if (origin := get_origin(tp)) is not None:
    return _is_pandas_type(origin)
  return False


@dataclass(frozen=True, slots=True)
class _Spec:
  """What to check for one argument (or the return value)."""

  base_type: object
  validators: tuple[BaseValidator[PandasLike], ...]
  allow_none: bool


def _spec_from_hint(hint: object, *, default_is_none: bool = False) -> _Spec | None:
  target, allow_none = _unwrap_annotation(hint)
  if get_origin(target) is not Annotated:
    return None
  base_type, *metadata = get_args(target)
  validators = _extract_validators(tuple(metadata))
  if not validators:
    return None
  return _Spec(base_type, tuple(validators), allow_none or default_is_none)


# ---------------------------------------------------------------------------
# Validation plan for a decorated function
# ---------------------------------------------------------------------------


class ValidationPlan:
  """Parses a function's annotations once and runs the resulting checks.

  Optimized per-argument plans depend on a couple of settings (``use_numba``,
  chunking); they are built lazily for each combination and cached, so plans are
  never mutated while another thread may be using them.
  """

  __slots__ = (
    "_localns",
    "_lock",
    "_plans",
    "_unresolved",
    "arg_indices",
    "arg_names",
    "arg_plans",
    "defaults",
    "func",
    "func_name",
    "has_var_args",
    "signature",
    "specs",
    "validate_return",
  )

  def __init__(
    self,
    func: Callable[..., object],
    *,
    validate_return: bool = True,
    localns: Mapping[str, object] | None = None,
  ) -> None:
    super().__init__()
    self.func = func
    self._localns = localns
    qualname: str = getattr(func, "__qualname__", getattr(func, "__name__", "?"))
    self.func_name = qualname.rsplit("<locals>.", 1)[-1]
    self.signature = inspect.signature(func)
    params = list(self.signature.parameters.values())
    self.arg_names = [p.name for p in params]
    self.arg_indices = {name: i for i, name in enumerate(self.arg_names)}
    self.has_var_args = any(
      p.kind in {inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD}
      for p in params
    )
    self.defaults: dict[str, object] = {
      p.name: p.default for p in params if p.default is not inspect.Parameter.empty
    }
    self.validate_return = validate_return
    self.specs: dict[str, _Spec] = {}
    self._unresolved: dict[str, Exception] = {}
    self._plans: dict[tuple[bool, bool], dict[str, OptimizedPlan[PandasLike]]] = {}
    self._lock = threading.Lock()

    self._resolve()
    # Build eagerly so contradictions (LogicError) surface at decoration time.
    self.arg_plans: dict[str, OptimizedPlan[PandasLike]] = (
      {} if self._unresolved else self.plans_for(get_config())
    )

  def _resolve(self) -> None:
    hints, self._unresolved = _resolve_type_hints(self.func, self._localns)
    specs: dict[str, _Spec] = {}
    for param in self.signature.parameters.values():
      if param.name in self._unresolved:
        continue
      hint = hints.get(param.name, param.annotation)
      spec = _spec_from_hint(hint, default_is_none=param.default is None)
      if spec is not None:
        specs[param.name] = spec
    if self.validate_return and RETURN_KEY not in self._unresolved:
      hint = hints.get(RETURN_KEY, self.signature.return_annotation)
      if (spec := _spec_from_hint(hint)) is not None:
        specs[RETURN_KEY] = spec
    self.specs = specs
    if not self._unresolved:
      self._localns = None  # don't keep the defining scope's objects alive

  def _ensure_resolved(self) -> None:
    """Retry unresolved annotations (e.g. forward references) on first call."""
    if not self._unresolved:
      return
    with self._lock:
      if not self._unresolved:
        return
      self._resolve()
      if self._unresolved:
        name, err = next(iter(self._unresolved.items()))
        what = "return annotation" if name == RETURN_KEY else f"annotation of '{name}'"
        raise TypeError(
          f"datawarden cannot evaluate the {what} of '{self.func_name}': "
          + f"{type(err).__name__}: {err}. Make sure every name used in the "
          + "annotation is importable at runtime (not only under TYPE_CHECKING) and "
          + "that subscripted pandas types such as pd.Series[float] are not used."
        ) from err
      self._plans.clear()

  def plans_for(self, cfg: Config) -> dict[str, OptimizedPlan[PandasLike]]:
    key = (cfg.use_numba, bool(cfg.chunk_size_rows))
    if (plans := self._plans.get(key)) is not None:
      return plans
    with self._lock:
      if (plans := self._plans.get(key)) is None:
        plans = {
          name: OptimizedPlan(
            list(spec.validators),
            allow_none=spec.allow_none,
            expected_type=spec.base_type,
            config=cfg,
          )
          for name, spec in self.specs.items()
        }
        self._plans[key] = plans
    return plans

  @property
  def has_return_check(self) -> bool:
    return RETURN_KEY in self.specs

  def check_args(
    self, args: tuple[object, ...], kwargs: Mapping[str, object], cfg: Config
  ) -> Failures:
    """Validate call arguments; return failures keyed by argument name."""
    self._ensure_resolved()
    plans = self.plans_for(cfg)
    if not plans:
      return {}
    if cfg.enforce_cow:
      with pd.option_context("mode.copy_on_write", True):
        return self._check_args(plans, args, kwargs, cfg)
    return self._check_args(plans, args, kwargs, cfg)

  def _check_args(
    self,
    plans: dict[str, OptimizedPlan[PandasLike]],
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
    cfg: Config,
  ) -> Failures:
    failures: Failures = {}
    for name, value in self._bound_values(plans, args, kwargs):
      if errors := plans[name].run(value, cfg):
        failures[name] = errors
        if cfg.fail_fast:
          break
    return failures

  def _bound_values(
    self,
    plans: dict[str, OptimizedPlan[PandasLike]],
    args: tuple[object, ...],
    kwargs: Mapping[str, object],
  ) -> list[tuple[str, object]]:
    if self.has_var_args or len(args) > len(self.arg_names):
      bound = self.signature.bind(*args, **kwargs)
      bound.apply_defaults()
      return [(n, v) for n, v in bound.arguments.items() if n in plans]

    values: list[tuple[str, object]] = []
    n_pos = len(args)
    for name in self.arg_names:
      if name not in plans:
        continue
      i = self.arg_indices[name]
      if i < n_pos:
        values.append((name, args[i]))
      elif name in kwargs:
        values.append((name, kwargs[name]))
      elif name in self.defaults:
        values.append((name, self.defaults[name]))
    return values

  def check_return(self, value: object, cfg: Config) -> Failures:
    plan = self.plans_for(cfg).get(RETURN_KEY)
    if plan is None:
      return {}
    errors = plan.run(value, cfg)
    return {RETURN_KEY: errors} if errors else {}

  def report(self, failures: Failures, cfg: Config) -> None:
    """Raise (or warn about) the collected failures."""
    if not failures:
      return
    err = ValidationError.from_results(
      self.func_name, failures, with_counts=not cfg.fail_fast
    )
    if not cfg.warn_only:
      raise err
    warnings.warn(str(err), ValidationWarning, stacklevel=3)


class GlobalScopeWrap(BaseValidator[pd.DataFrame]):
  __slots__ = ("exclude_columns", "validator")

  def __init__(
    self,
    validator: BaseValidator[PandasLike],
    exclude_columns: list[str],
  ) -> None:
    super().__init__()
    self.validator = validator
    self.exclude_columns = exclude_columns

  @override
  def validate(
    self,
    data: pd.DataFrame,
    context: ValidationContext,
  ) -> ValidationResult:
    # Optimized: Find columns to check without dropping
    cols_to_check = [c for c in data.columns if c not in self.exclude_columns]
    if not cols_to_check:
      return SUCCESS

    # If single column, pass as Series (usually a view)
    # If all columns, pass data as is
    target: pd.DataFrame | pd.Series[float]
    if len(cols_to_check) == 1:
      target = data[cols_to_check[0]]
    elif len(cols_to_check) < len(data.columns):
      target = data[cols_to_check]
    else:
      target = data

    res = self.validator.validate(target, context)
    if not res.success:
      return ValidationResult(
        success=False,
        message=f"{res.message} [columns other than {self.exclude_columns}]",
        mask=res.mask,
      )
    return SUCCESS

  @override
  def __str__(self) -> str:
    return f"Global({self.validator}, exclude={self.exclude_columns})"

  @property
  @override
  def chunkable(self) -> bool:
    return self.validator.chunkable

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return self.validator.requires_chunk_state


class NumbaFusedValidator(BaseValidator[PandasLike]):
  __slots__ = ("fallback", "validators")

  def __init__(self, validators: list[BaseValidator[PandasLike]]) -> None:
    super().__init__()
    self.validators = validators
    self.fallback = And(*validators)

  @property
  @override
  def numba_supported(self) -> bool:
    return True

  @property
  @override
  def uses_index(self) -> bool:
    return any(v.uses_index for v in self.validators)

  @property
  @override
  def chunkable(self) -> bool:
    return all(v.chunkable and not v.requires_chunk_state for v in self.validators)

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return any(v.requires_chunk_state for v in self.validators)

  @override
  def validate(
    self,
    data: PandasLike,
    context: ValidationContext,
  ) -> ValidationResult:
    if get_config().use_numba and len(data) >= get_config().numba_threshold:
      with suppress(Exception):
        success, mask = run_numba_validation(data, self.validators, cache_obj=self)

        if success:
          return SUCCESS

        if mask is not None:
          pd_mask: pd.Series[bool] | pd.DataFrame
          if isinstance(data, pd.Series):
            pd_mask = pd.Series(mask, index=data.index, copy=False)
          elif isinstance(data, pd.DataFrame):
            reshaped = mask.reshape(data.shape, order="F")
            pd_mask = pd.DataFrame(
              reshaped, index=data.index, columns=data.columns, copy=False
            )
          elif isinstance(data, pd.Index):
            pd_mask = pd.Series(mask, index=data, copy=False)
          else:
            pd_mask = pd.Series(mask, copy=False)
          return ValidationResult(success=False, message=str(self), mask=pd_mask)

        # Fast path failed, no mask available
        return ValidationResult(
          success=False, message=f"Fused validation failed: {self}"
        )

    return self.fallback.validate(data, context)

  @override
  def __str__(self) -> str:
    return "(" + " & ".join(str(v) for v in self.validators) + ")"


def _group_atoms[T: PandasLike](
  atoms: list[BaseValidator[T]], claimed_columns: list[str]
) -> dict[str, list[BaseValidator[PandasLike]]]:
  groups: dict[str, list[BaseValidator[PandasLike]]] = {}
  for a in atoms:
    if isinstance(a, Column):
      groups.setdefault(f"col:{a.column}", []).append(
        cast("BaseValidator[PandasLike]", a.validator)
      )
    elif isinstance(a, NumericValidator) and a.targets is None and claimed_columns:
      groups.setdefault("__global__", []).append(a)
    else:
      groups.setdefault("__root__", []).append(a)
  return groups


def _map_to_final[T: PandasLike](
  final: list[BaseValidator[T]],
  simplified: list[BaseValidator[PandasLike]],
  target: str,
  claimed_columns: list[str],
) -> None:
  for sv in simplified:
    if target.startswith("col:"):
      final.append(
        cast(
          "BaseValidator[T]", Column(target[4:], cast("BaseValidator[pd.Series]", sv))
        )
      )
    elif target == "__global__":
      final.append(cast("BaseValidator[T]", GlobalScopeWrap(sv, claimed_columns)))
    else:
      final.append(cast("BaseValidator[T]", sv))


def _get_lb(gt_v: float | None, ge_v: float | None) -> tuple[float | None, bool]:
  if gt_v is not None and ge_v is not None:
    return (gt_v, True) if gt_v >= ge_v else (ge_v, False)
  if gt_v is not None:
    return gt_v, True
  if ge_v is not None:
    return ge_v, False
  return None, False


def _get_ub(lt_v: float | None, le_v: float | None) -> tuple[float | None, bool]:
  if lt_v is not None and le_v is not None:
    return (lt_v, True) if lt_v <= le_v else (le_v, False)
  if lt_v is not None:
    return lt_v, True
  if le_v is not None:
    return le_v, False
  return None, False


def _combine_bounds[T: PandasLike](
  gt_v: float | None,
  ge_v: float | None,
  lt_v: float | None,
  le_v: float | None,
) -> list[BaseValidator[T]]:
  res: list[BaseValidator[T]] = []
  lb, lb_strict = _get_lb(gt_v, ge_v)
  if lb is not None:
    res.append(cast("BaseValidator[T]", Gt(lb) if lb_strict else Ge(lb)))

  ub, ub_strict = _get_ub(lt_v, le_v)
  if ub is not None:
    res.append(cast("BaseValidator[T]", Lt(ub) if ub_strict else Le(ub)))

  if lb is not None and ub is not None:
    contradiction = lb > ub or (lb == ub and (lb_strict or ub_strict))
    if contradiction:
      raise LogicError(f"Contradictory bounds: {res}")
  return res


def _extract_numeric_bounds[T: PandasLike](
  validators: list[BaseValidator[T]],
) -> tuple[
  float | None,
  float | None,
  float | None,
  float | None,
  bool,
  bool,
  list[BaseValidator[T]],
]:
  gt_v, ge_v, lt_v, le_v = None, None, None, None
  has_not_nan = False
  has_finite = False
  others: list[BaseValidator[T]] = []

  for v in validators:
    if isinstance(v, Gt) and v.targets is None and v.value is not None:
      gt_v = max(gt_v, v.value) if gt_v is not None else v.value
    elif isinstance(v, Ge) and v.targets is None and v.value is not None:
      ge_v = max(ge_v, v.value) if ge_v is not None else v.value
    elif isinstance(v, Lt) and v.targets is None and v.value is not None:
      lt_v = min(lt_v, v.value) if lt_v is not None else v.value
    elif isinstance(v, Le) and v.targets is None and v.value is not None:
      le_v = min(le_v, v.value) if le_v is not None else v.value
    elif isinstance(v, NotNaN):
      has_not_nan = True
    elif isinstance(v, Finite):
      has_finite = True
      others.append(v)
    else:
      others.append(v)

  if has_finite:
    has_not_nan = False

  return gt_v, ge_v, lt_v, le_v, has_not_nan, has_finite, others


def _fuse_numeric[T: PandasLike](
  validators: list[BaseValidator[T]],
) -> list[BaseValidator[T]]:
  gt_v, ge_v, lt_v, le_v, has_not_nan, _, others = _extract_numeric_bounds(validators)

  res: list[BaseValidator[T]] = _combine_bounds(gt_v, ge_v, lt_v, le_v)

  # Keep the user's own validators (e.g. `Positive`) when nothing was merged, so
  # error messages read the way the annotation was written.
  bounds = [v for v in validators if _is_scalar_bound(v)]
  lowers: list[BaseValidator[T]] = [v for v in bounds if isinstance(v, (Gt, Ge))]
  uppers: list[BaseValidator[T]] = [v for v in bounds if isinstance(v, (Lt, Le))]
  if len(lowers) <= 1 and len(uppers) <= 1:
    res = lowers + uppers

  if has_not_nan and not bounds:
    res.append(cast("BaseValidator[T]", NotNaN()))
  return res + others


def _is_scalar_bound[T: PandasLike](v: BaseValidator[T]) -> bool:
  return isinstance(v, (Gt, Ge, Lt, Le)) and v.targets is None and v.value is not None


def _fuse_and_simplify(
  validators: list[BaseValidator[PandasLike]],
  cfg: Config,
) -> list[BaseValidator[PandasLike]]:
  simplified = _fuse_numeric(validators)
  chunking_enabled = bool(cfg.chunk_size_rows)
  can_fuse = [
    v
    for v in simplified
    if v.numba_fusable and not (chunking_enabled and v.requires_chunk_state)
  ]
  if cfg.use_numba and len(can_fuse) >= NUMBA_FUSION_THRESHOLD:
    numba_ready = can_fuse
    numba_ready_ids = {id(v) for v in numba_ready}
    others = [v for v in simplified if id(v) not in numba_ready_ids]
    return [NumbaFusedValidator(numba_ready), *others]
  return simplified


def _optimize[T: PandasLike](
  validators: list[BaseValidator[T]],
  cfg: Config,
) -> list[BaseValidator[T]]:
  atoms: list[BaseValidator[T]] = []
  for v in validators:
    for transformed in v.transform():
      atoms.extend(transformed.decompose())

  claimed_columns = [v.column for v in atoms if isinstance(v, Column)]
  groups = _group_atoms(atoms, claimed_columns)

  final_validators: list[BaseValidator[T]] = []
  targets = ["__root__", *[t for t in groups if t != "__root__"]]

  for target in targets:
    if target not in groups:
      continue
    simplified = _fuse_and_simplify(groups[target], cfg)
    _map_to_final(final_validators, simplified, target, claimed_columns)

  final_validators.sort(key=lambda x: x.priority)
  return final_validators


def _is_array_like(data: object) -> bool:
  return isinstance(data, np.ndarray) and data.ndim in {1, 2}


def _row_ok_mask(
  mask: pd.Series[bool] | pd.DataFrame, length: int
) -> npt.NDArray[np.bool_] | None:
  """Collapse a failure mask to one boolean per row (True = row passed)."""
  arr: npt.NDArray[np.bool_] = np.asarray(mask.fillna(False), dtype=np.bool_)
  if arr.ndim == 2:  # noqa: PLR2004
    arr = arr.all(axis=1)
  return arr if arr.shape[0] == length else None


class OptimizedPlan[T: PandasLike]:
  """Optimized, ready-to-run checks for one argument."""

  __slots__ = ("allow_none", "heavy_validator_count", "type_check", "validators")

  def __init__(
    self,
    validators: list[BaseValidator[T]],
    allow_none: bool = False,
    *,
    expected_type: object = None,
    config: Config | None = None,
  ) -> None:
    super().__init__()
    self.allow_none = allow_none
    self.type_check: IsInstance[object] | None = (
      None if expected_type is None else IsInstance(cast("type", expected_type))
    )
    self.validators = _optimize(validators, config or get_config())
    self.heavy_validator_count = sum(
      1 for v in self.validators if v.priority >= Priority.VECTORIZED
    )

  def run(self, data: object, cfg: Config | None = None) -> list[ValidationResult]:
    """Validate ``data``; return the failed results (empty when valid)."""
    cfg = cfg or get_config()
    if data is None and self.allow_none:
      return []

    type_check = self.type_check
    if type_check is not None and not type_check.accepts(data):
      return [type_check.validate(cast("PandasLike", data), _EMPTY_CONTEXT)]

    if not isinstance(data, _PANDAS_TYPES):
      return self._run_non_pandas(data, cfg)

    if cfg.chunk_size_rows and len(data) > cfg.chunk_size_rows:
      return self._run_chunked(data, cfg.chunk_size_rows, cfg)

    if (
      cfg.parallel_threshold_rows
      and self.heavy_validator_count > 1
      and not cfg.fail_fast
      and not isinstance(data, pd.Index)
      and len(data) > cfg.parallel_threshold_rows
    ):
      ctx = ValidationContext(root_data=data)
      ctx.extra[FULL_DATA_EXECUTION_KEY] = True
      results = self._run_parallel(data, ctx, self.validators, cfg)
      return [
        f
        for v, r in zip(self.validators, results, strict=True)
        if not r.success
        for f in _explain(v, r, data)
      ]

    return self._run_sequential(data, cfg)

  def execute_fast(self, data: object) -> str | None:
    """Validate ``data``; return a failure summary or ``None`` when valid."""
    cfg = get_config()
    failures = self.run(data, cfg)
    if not failures:
      return None
    return "\n".join(r.get_summary(with_counts=not cfg.fail_fast) for r in failures)

  def _run_sequential(self, data: PandasLike, cfg: Config) -> list[ValidationResult]:
    ctx = ValidationContext(root_data=data)
    ctx.extra[FULL_DATA_EXECUTION_KEY] = True
    failures: list[ValidationResult] = []
    for v in self.validators:
      res = _safe_validate(v, data, ctx)
      if not res.success:
        failures.extend([res] if cfg.fail_fast else _explain(v, res, data))
        if cfg.fail_fast or v.precondition:
          break
    return failures

  def _run_non_pandas(self, data: object, cfg: Config) -> list[ValidationResult]:
    """Scalars are checked as one-element Series, NumPy arrays as Series/DataFrame.

    Top-level ``Is`` predicates receive the original value.
    """
    scalar = not _is_array_like(data)
    if scalar:
      wrapped: PandasLike = pd.Series([data])
    else:
      arr = cast("npt.NDArray[np.generic]", data)
      wrapped = pd.Series(arr) if arr.ndim == 1 else pd.DataFrame(arr)

    ctx = ValidationContext(root_data=wrapped)
    ctx.extra[FULL_DATA_EXECUTION_KEY] = True
    failures: list[ValidationResult] = []
    for v in self.validators:
      target = cast("PandasLike", data) if isinstance(v, Is) else wrapped
      res = _safe_validate(v, target, ctx)
      if not res.success:
        explained = [res] if cfg.fail_fast else _explain(v, res, target)
        failures.extend(r._replace(mask=None) if scalar else r for r in explained)
        if cfg.fail_fast or v.precondition:
          break
    return failures

  @staticmethod
  def _run_parallel(
    data: PandasLike,
    context: ValidationContext,
    validators: list[BaseValidator[T]],
    cfg: Config,
  ) -> list[ValidationResult]:
    executor = _get_executor(cfg.max_workers)
    futures = [
      executor.submit(contextvars.copy_context().run, _safe_validate, v, data, context)
      for v in validators
    ]
    return [f.result() for f in futures]

  def _run_chunked(
    self, data: PandasLike, chunk_size: int, cfg: Config
  ) -> list[ValidationResult]:
    full_data_items = [(i, v) for i, v in enumerate(self.validators) if not v.chunkable]
    chunk_items = [(i, v) for i, v in enumerate(self.validators) if v.chunkable]
    chunk_validators = [v for _, v in chunk_items]
    per_validator: list[list[ValidationResult]] = [[] for _ in self.validators]

    context = ValidationContext(root_data=data)
    for i, v in full_data_items:
      per_validator[i].append(_safe_validate(v, data, context))

    context.extra[CHUNKED_EXECUTION_KEY] = True
    use_parallel = (
      cfg.parallel_threshold_rows
      and not cfg.fail_fast
      and chunk_size >= cfg.parallel_threshold_rows
      and sum(1 for v in chunk_validators if v.priority >= Priority.VECTORIZED) > 1
    )

    total = len(data)
    bounds = [(s, min(s + chunk_size, total)) for s in range(0, total, chunk_size)]
    for start, end in bounds:
      chunk = data[start:end] if isinstance(data, pd.Index) else data.iloc[start:end]
      if use_parallel:
        results = self._run_parallel(chunk, context, chunk_validators, cfg)
      else:
        results = [_safe_validate(v, chunk, context) for v in chunk_validators]
      for (i, _), res in zip(chunk_items, results, strict=True):
        per_validator[i].append(res)
      if cfg.fail_fast and any(not r.success for r in results):
        break

    full_data_indices = {i for i, _ in full_data_items}
    failures: list[ValidationResult] = []
    for i, results in enumerate(per_validator):
      if i in full_data_indices:
        failures.extend(r for r in results if not r.success)
      elif (agg := _aggregate_chunks(data, results, bounds)) is not None:
        failures.append(agg)
    return failures


def _aggregate_chunks(
  data: PandasLike,
  results: list[ValidationResult],
  bounds: list[tuple[int, int]],
) -> ValidationResult | None:
  """Merge per-chunk results into one result with a full-length row mask."""
  failed = [r for r in results if not r.success]
  if not failed:
    return None

  index = data if isinstance(data, pd.Index) else data.index
  row_ok = np.ones(len(index), dtype=np.bool_)
  for (start, end), res in zip(bounds, results, strict=False):
    if res.success:
      continue
    chunk_mask = None if res.mask is None else _row_ok_mask(res.mask, end - start)
    if chunk_mask is None:
      # No per-row information for this chunk; report without counts.
      return failed[0]._replace(mask=None)
    row_ok[start:end] = chunk_mask
  mask = pd.Series(row_ok, index=index, copy=False)
  return ValidationResult(success=False, message=failed[0].message, mask=mask)


def _explain(
  validator: BaseValidator[PandasLike],
  result: ValidationResult,
  data: PandasLike,
) -> list[ValidationResult]:
  """Break a failed fused check into its individual failing checks.

  Fusion evaluates several checks in one pass; when it fails, each part is re-run
  on its own (failure path only) so every failing check is reported separately.
  """
  parts: list[BaseValidator[PandasLike]]
  if isinstance(validator, NumbaFusedValidator):
    parts = validator.validators
  elif isinstance(validator, Column) and isinstance(
    validator.validator, NumbaFusedValidator
  ):
    column = validator.column
    parts = [
      cast(
        "BaseValidator[PandasLike]", Column(column, cast("BaseValidator[pd.Series]", v))
      )
      for v in validator.validator.validators
    ]
  elif isinstance(validator, GlobalScopeWrap) and isinstance(
    validator.validator, NumbaFusedValidator
  ):
    excluded = validator.exclude_columns
    parts = [
      cast("BaseValidator[PandasLike]", GlobalScopeWrap(v, excluded))
      for v in validator.validator.validators
    ]
  else:
    return [result]

  ctx = ValidationContext(root_data=data)  # fresh: stateful checks start over
  ctx.extra[FULL_DATA_EXECUTION_KEY] = True
  failed = [r for r in (_safe_validate(v, data, ctx) for v in parts) if not r.success]
  return failed or [result]


def _safe_validate(
  validator: BaseValidator[PandasLike],
  data: PandasLike,
  context: ValidationContext,
) -> ValidationResult:
  """Run a validator, turning unexpected exceptions into failures."""
  try:
    return validator.validate(data, context)
  except Exception as e:  # noqa: BLE001 (report, never crash the caller)
    return ValidationResult(
      success=False, message=f"{validator} raised {type(e).__name__}: {e}"
    )


_EMPTY_CONTEXT = ValidationContext(root_data=pd.Series(dtype=float))


# ---------------------------------------------------------------------------
# The decorator
# ---------------------------------------------------------------------------


def _definition_locals(func: Callable[..., object]) -> Mapping[str, object] | None:
  """Local names of the scope that defines ``func`` (for nested functions only).

  Lets annotations refer to names defined inside an enclosing function, which
  ``typing.get_type_hints`` alone cannot see.
  """
  if "<locals>" not in getattr(func, "__qualname__", ""):
    return None
  frame = inspect.currentframe()
  try:
    # Walk out of datawarden's own frames to the scope applying the decorator.
    while frame is not None and frame.f_globals.get("__name__") == __name__:
      frame = frame.f_back
    if frame is None or frame.f_globals is not getattr(func, "__globals__", None):
      return None
    return frame.f_locals
  finally:
    del frame


@overload
def validate[**P, R](func: Callable[P, R], /) -> Callable[P, R]: ...


@overload
def validate[**P, R](
  func: None = None, /
) -> Callable[[Callable[P, R]], Callable[P, R]]: ...


def validate[**P, R](
  func: Callable[P, R] | None = None, /
) -> Callable[P, R] | Callable[[Callable[P, R]], Callable[P, R]]:
  """Validate arguments (and the return value) annotated with ``Validated[...]``.

  Usable as ``@validate`` or ``@validate()``. Arguments whose annotation is not
  ``Validated[...]`` are passed through untouched. All failures of one call are
  reported together in a single :class:`~datawarden.ValidationError`.

  If ``skip_validation`` is enabled when the function is decorated, the function
  is returned unchanged.
  """
  if func is None:
    return validate
  if get_config().skip_validation:
    return func

  target: Callable[..., object] = func  # avoid TypeGuard narrowing of `func`
  is_generator = inspect.isgeneratorfunction(target) or inspect.isasyncgenfunction(
    target
  )
  plan = ValidationPlan(
    func, validate_return=not is_generator, localns=_definition_locals(target)
  )

  if inspect.iscoroutinefunction(target):
    return _async_wrapper(func, plan)
  return _sync_wrapper(func, plan)


def _sync_wrapper[**P, R](func: Callable[P, R], plan: ValidationPlan) -> Callable[P, R]:
  @wraps(func)
  def wrapper(*args: P.args, **kwargs: P.kwargs) -> R:
    cfg = get_config()
    if cfg.skip_validation:
      return func(*args, **kwargs)
    if failures := plan.check_args(args, kwargs, cfg):
      plan.report(failures, cfg)
    result = func(*args, **kwargs)
    if plan.has_return_check and (failures := plan.check_return(result, cfg)):
      plan.report(failures, cfg)
    return result

  return wrapper


def _async_wrapper[**P, R](
  func: Callable[P, R], plan: ValidationPlan
) -> Callable[P, R]:
  async_func = cast("Callable[P, Coroutine[object, object, object]]", func)

  @wraps(func)
  async def wrapper(*args: P.args, **kwargs: P.kwargs) -> object:
    cfg = get_config()
    if cfg.skip_validation:
      return await async_func(*args, **kwargs)
    if failures := plan.check_args(args, kwargs, cfg):
      plan.report(failures, cfg)
    result = await async_func(*args, **kwargs)
    if plan.has_return_check and (failures := plan.check_return(result, cfg)):
      plan.report(failures, cfg)
    return result

  return cast("Callable[P, R]", cast("Callable[P, Awaitable[object]]", wrapper))
