from __future__ import annotations

from abc import ABC, ABCMeta, abstractmethod
from contextlib import suppress
import copy
from enum import IntEnum
import functools
from typing import TYPE_CHECKING, Any, ClassVar, NamedTuple, Self, cast, override

import numpy as np
import pandas as pd

from ..backends.numba import run_numba_validation
from ..common import LogicError, NumbaContext, PandasLike
from ..config import Overrides, get_config
from ..context import CHUNKED_EXECUTION_KEY

if TYPE_CHECKING:
  import numpy.typing as npt

  from ..common import NumbaContext
  from ..context import ValidationContext


class ValidationResult(NamedTuple):
  """Outcome of one check.

  ``mask`` (optional) is a boolean Series/DataFrame aligned with the data where
  ``False`` marks the offending rows/cells.
  """

  success: bool
  message: str | None = None
  mask: pd.Series[bool] | pd.DataFrame | None = None

  def get_summary(
    self, default_msg: str = "Validation failed", *, with_counts: bool = True
  ) -> str:
    msg = self.message or default_msg
    if (
      with_counts
      and not self.success
      and self.mask is not None
      and isinstance(self.mask, (pd.Series, pd.DataFrame))
    ):
      # Count both False and NA as failures. For DataFrames, report failed rows
      # rather than failed cells so scoped column checks produce useful summaries.
      valid_mask = self.mask.notna() & self.mask
      if isinstance(valid_mask, pd.DataFrame):
        row_success = valid_mask.all(axis=1)
        num_success = int(row_success.sum())
        total = len(row_success)
      else:
        num_success = int(valid_mask.sum())
        total = len(valid_mask)
      num_failures = total - num_success
      msg += f" ({num_failures}/{total} rows failed)"
    return msg


SUCCESS = ValidationResult(success=True)


class Priority(IntEnum):
  STRUCTURAL = 0  # Shape, Empty, NotEmpty
  VECTORIZED = 10  # Numeric comparisons
  COMPLEX = 20  # Monotonicity, Unique
  DEFAULT = 50  # Unknown
  SLOW = 100  # Rows (Python loops)


def ensure_instance[T: PandasLike](
  v: BaseValidator[T] | type[BaseValidator[T]],
) -> BaseValidator[T]:
  if isinstance(v, type) and issubclass(v, BaseValidator):
    try:
      return v()
    except TypeError as e:
      raise TypeError(
        f"Validator {v.__name__} requires arguments; write {v.__name__}(...)"
      ) from e
  return v


def wrap_message(outer: str, inner: BaseValidator[Any], message: str | None) -> str:
  """Phrase an inner check's failure message from the point of view of its wrapper.

  ``Column('a', Gt(0))`` reports itself rather than ``Gt(0)``, keeping any detail
  that follows the inner check's name: ``Column('a', Dtype(int64)): got float64``.
  """
  inner_str = str(inner)
  if not message or message == inner_str:
    return outer
  if message.startswith(inner_str):
    return outer + message[len(inner_str) :]
  return f"{outer}: {message}"


def describe_validators(validator: BaseValidator[Any]) -> str:
  """Render the checks held by a wrapper the way they are written: ``Gt(0), Finite``."""
  if type(validator) is And:
    return ", ".join(str(v) for v in validator.validators)
  if type(validator) is Pass:
    return ""
  return str(validator)


def mask_to_pandas(
  data: PandasLike, mask: npt.NDArray[np.bool_]
) -> pd.Series[bool] | pd.DataFrame:
  """Wrap a NumPy boolean mask as a pandas Series or DataFrame aligned with ``data``."""
  if isinstance(data, pd.Series):
    return pd.Series(mask, index=data.index, copy=False)
  if isinstance(data, pd.DataFrame):
    if mask.ndim == 1 and mask.size == data.size:
      mask = mask.reshape(data.shape, order="F")
    return pd.DataFrame(mask, index=data.index, columns=data.columns, copy=False)
  return pd.Series(mask, index=data, copy=False)


def _combine_masks(
  m1: pd.Series[bool] | pd.DataFrame,
  m2: pd.Series[bool] | pd.DataFrame,
  *,
  use_or: bool,
) -> pd.Series[bool] | pd.DataFrame:
  """Combine two boolean masks element-wise, broadcasting Series against DataFrame."""
  if isinstance(m1, pd.DataFrame) and isinstance(m2, pd.Series):
    m2 = pd.DataFrame(dict.fromkeys(m1.columns, m2), index=m1.index, copy=False)
  elif isinstance(m1, pd.Series) and isinstance(m2, pd.DataFrame):
    m1 = pd.DataFrame(dict.fromkeys(m2.columns, m1), index=m2.index, copy=False)
  return (m1 | m2) if use_or else (m1 & m2)


def _is_validator_operand(obj: object) -> bool:
  return isinstance(obj, BaseValidator) or (
    isinstance(obj, type) and issubclass(obj, BaseValidator)
  )


_MISSING = object()


def _hashable(val: object) -> object:
  """Convert common unhashable containers into deterministic hashable tuples."""
  if isinstance(val, dict):
    return tuple(sorted(((k, _hashable(v)) for k, v in val.items()), key=str))
  if isinstance(val, set):
    return tuple(sorted((_hashable(v) for v in val), key=str))
  if isinstance(val, list):
    return tuple(_hashable(v) for v in val)
  return val


def _public_dict(obj: object) -> dict[str, object]:
  d: dict[str, object] | None = getattr(obj, "__dict__", None)
  if not d:
    return {}
  return {k: v for k, v in d.items() if not k.startswith("_")}


@functools.cache
def _identity_slots(cls: type) -> tuple[str, ...]:
  """The slots that define a validator for ``==`` and ``hash``, sorted.

  Private slots (``_name``) hold values derived from the public ones or caches
  (e.g. the Numba kernel key, set after first use) and are left out, so a
  validator's hash never changes once it has been used.
  """
  slots: set[str] = set()
  for klass in cls.__mro__:
    declared = klass.__dict__.get("__slots__", ())
    slots.update((declared,) if isinstance(declared, str) else declared)
  return tuple(sorted(k for k in slots if not k.startswith("_")))


class _ValidatorMeta(ABCMeta):
  """Allow bare validator classes (e.g. ``Finite & Positive``, ``~Positive``) in logic ops."""

  def __and__(cls, other: object) -> And[Any]:
    if _is_validator_operand(other):
      lhs = ensure_instance(cast("type[BaseValidator[PandasLike]]", cls))
      rhs = ensure_instance(
        cast("BaseValidator[PandasLike] | type[BaseValidator[PandasLike]]", other)
      )
      return lhs & rhs
    return NotImplemented  # pyright: ignore[reportReturnType]

  def __rand__(cls, other: object) -> And[Any]:
    if _is_validator_operand(other):
      lhs = ensure_instance(
        cast("BaseValidator[PandasLike] | type[BaseValidator[PandasLike]]", other)
      )
      rhs = ensure_instance(cast("type[BaseValidator[PandasLike]]", cls))
      return lhs & rhs
    return NotImplemented  # pyright: ignore[reportReturnType]

  @override
  def __or__(cls, other: object) -> object:
    if _is_validator_operand(other):
      lhs = ensure_instance(cast("type[BaseValidator[PandasLike]]", cls))
      rhs = ensure_instance(
        cast("BaseValidator[PandasLike] | type[BaseValidator[PandasLike]]", other)
      )
      return lhs | rhs
    return type.__or__(cls, other)  # pyright: ignore[reportArgumentType]

  @override
  def __ror__(cls, other: object) -> object:
    if _is_validator_operand(other):
      lhs = ensure_instance(
        cast("BaseValidator[PandasLike] | type[BaseValidator[PandasLike]]", other)
      )
      rhs = ensure_instance(cast("type[BaseValidator[PandasLike]]", cls))
      return lhs | rhs
    return type.__ror__(cls, other)  # pyright: ignore[reportArgumentType]

  def __invert__(cls) -> BaseValidator[PandasLike]:
    return ~ensure_instance(cast("type[BaseValidator[PandasLike]]", cls))


class BaseValidator[T: PandasLike](ABC, metaclass=_ValidatorMeta):  # noqa: PLR0904
  """Base class for all validators.

  Subclasses implement :meth:`validate`, returning :data:`SUCCESS` or a failed
  :class:`ValidationResult`. Optional class attributes:

  * ``priority``: execution order; cheap checks (low values) run first.
  * ``precondition``: if ``True`` and the check fails, the remaining checks for
    that argument are skipped (they would only produce noise).

  Override the ``chunkable`` / ``requires_chunk_state`` properties for checks
  that need the whole dataset or state carried between chunks.
  """

  __slots__ = ("_numba_key", "complexity", "name")
  priority: int = Priority.DEFAULT
  precondition: ClassVar[bool] = False

  def __init__(self, name: str | None = None) -> None:
    self.name = name
    self.complexity = 1

  @property
  def numba_supported(self) -> bool:
    """Whether this validator can be accelerated by Numba."""
    return False

  @property
  def uses_index(self) -> bool:
    """Whether this validator requires access to the data index."""
    return False

  @property
  def numba_fusable(self) -> bool:
    """Whether this validator can participate in Numba fusion when composed.

    Typically the same as numba_supported, but some complex validators might
    only be fusable if they are the only ones in the chain.
    """
    return self.numba_supported

  @property
  def chunkable(self) -> bool:
    """Whether validation can run independently on data chunks."""
    return True

  @property
  def requires_chunk_state(self) -> bool:
    """Whether chunked validation needs state carried between chunks."""
    return False

  @property
  def row_wise(self) -> bool:
    """Whether this check evaluates elements/rows individually (vacuous on empty)."""
    return False

  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    """Build Numba expression.

    Args:
      target: Name of the variable representing the current value (e.g. 'x' or 'idx_val')
      parts: List to append expression parts to
      arr_name: Name of the array variable being validated (e.g. 'arr' or 'index_arr')
      is_range_index: Whether we are validating a RangeIndex (implies arr_name is not a real array)
    """
    raise NotImplementedError

  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    """Build Numba expression for column-mode validation.

    Args:
        arr_name: Name of the array variable (e.g., 'arr')
        idx_name: Name of the row index variable (e.g., 'i')
        ctx: NumbaContext with col_map for column offsets
        parts: List to append expression parts to
        is_range_index: Whether the row index is a RangeIndex
    """
    raise NotImplementedError

  def numba_expr(self, target: str) -> str:
    parts: list[str] = []
    self.build_numba_expr(target, parts)
    return "".join(parts)

  @abstractmethod
  def validate(self, data: T, context: ValidationContext) -> ValidationResult: ...

  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    # Fallback: call validate and extract mask? No, too slow.
    # Most NumericValidators will override this.
    raise NotImplementedError

  def decompose(self) -> list[BaseValidator[T]]:
    return [self]

  def negate(self) -> BaseValidator[T]:
    return Not(self)

  def transform(self) -> list[BaseValidator[T]]:
    return [self]

  def clone(self) -> Self:
    return copy.copy(self)

  @override
  def __str__(self) -> str:
    return type(self).__name__

  @override
  def __repr__(self) -> str:
    return str(self)

  @property
  def _state_key(self) -> str:
    """Unique key for storing state in ValidationContext.extra."""
    return f"{self.__class__.__name__.lower()}_{id(self)}"

  def __and__(self, other: BaseValidator[T] | type[BaseValidator[T]]) -> And[T]:
    return And(self, other)

  def __or__(self, other: BaseValidator[T] | type[BaseValidator[T]]) -> Or[T]:
    return Or(self, other)

  def __invert__(self) -> BaseValidator[T]:
    return self.negate()

  @override
  def __eq__(self, other: object) -> bool:
    if type(self) is not type(other):
      return False
    for k in _identity_slots(type(self)):
      if getattr(self, k, _MISSING) != getattr(other, k, _MISSING):
        return False
    if hasattr(self, "__dict__") or hasattr(other, "__dict__"):
      return _public_dict(self) == _public_dict(other)
    return True

  @override
  def __hash__(self) -> int:
    values: list[object] = [type(self)]
    values.extend(
      (k, _hashable(val))
      for k in _identity_slots(type(self))
      if (val := getattr(self, k, _MISSING)) is not _MISSING
    )
    if hasattr(self, "__dict__"):
      values.extend(
        (k, _hashable(val)) for k, val in sorted(_public_dict(self).items())
      )
    return hash(tuple(values))

  def _run_numba(
    self, data: T, validators: list[BaseValidator[PandasLike]]
  ) -> ValidationResult | None:
    with suppress(Exception):
      success, mask = run_numba_validation(data, validators, cache_obj=self)
      if success:
        return SUCCESS
      if mask is not None:
        return ValidationResult(
          success=False, message=str(self), mask=mask_to_pandas(data, mask)
        )
      return ValidationResult(success=False, message=str(self))
    return None

  def _try_accelerated_validation(
    self,
    data: T,
    validators: list[BaseValidator[PandasLike]],
    context: ValidationContext,
  ) -> ValidationResult | None:
    """Try Numba and Numpy validation paths."""
    if context.extra.get(CHUNKED_EXECUTION_KEY) and self.requires_chunk_state:
      # The fast paths see one chunk in isolation; stateful checks (MonoUp,
      # MaxDiff, ...) must run their own validate() to carry state across chunks.
      return None

    has_values = hasattr(data, "values")
    cfg = get_config()
    # Dynamic thresholding based on complexity:
    # - Simple validators (complexity=1): ~20k rows (Numpy is very fast)
    # - Complex chains (complexity>4): ~2k rows (Numba fusion pays off early)
    if (
      has_values
      and cfg.use_numba
      and self.numba_supported
      and len(data) >= max(2_000, 20_000 // self.complexity)
      and (res := self._run_numba(data, validators)) is not None
    ):
      return res

    # Fallback: numpy path
    if has_values:
      with suppress(NotImplementedError):
        mask = self._get_mask_numpy(data.values)
        if mask.all():
          return SUCCESS
        return ValidationResult(
          success=False, message=str(self), mask=mask_to_pandas(data, mask)
        )

    return None


class And[T: PandasLike](BaseValidator[T]):
  __slots__ = ("validators",)

  def __init__(self, *validators: BaseValidator[T] | type[BaseValidator[T]]) -> None:
    super().__init__()
    if not validators:
      raise TypeError(f"{type(self).__name__}() requires at least one validator")
    # Flatten nested And validators for better debugging
    flattened: list[BaseValidator[T]] = []
    for val in validators:
      instance = ensure_instance(val)
      if isinstance(instance, And):
        flattened.extend(instance.validators)
      else:
        flattened.append(instance)
    # Clone to ensure state isolation
    self.validators: tuple[BaseValidator[T], ...] = tuple(v.clone() for v in flattened)
    self.complexity = max(1, sum(v.complexity for v in self.validators))

  @override
  def clone(self) -> And[T]:
    # Re-instantiate to trigger deep cloning in __init__
    return And(*self.validators)

  @property
  @override
  def numba_supported(self) -> bool:
    # And can use Numba if all validators support it
    return all(v.numba_supported for v in self.validators)

  @property
  @override
  def uses_index(self) -> bool:
    return any(v.uses_index for v in self.validators)

  @property
  @override
  def numba_fusable(self) -> bool:
    return all(v.numba_fusable for v in self.validators)

  @property
  @override
  def chunkable(self) -> bool:
    return all(v.chunkable for v in self.validators)

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return any(v.requires_chunk_state for v in self.validators)

  @property
  @override
  def row_wise(self) -> bool:
    return all(v.row_wise for v in self.validators)

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    if not self.validators:
      parts.append("True")
      return
    parts.append("(")
    for i, v in enumerate(self.validators):
      if i > 0:
        parts.append(" and ")
      v.build_numba_expr(
        target, parts, arr_name=arr_name, is_range_index=is_range_index
      )
    parts.append(")")

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    if not self.validators:
      parts.append("True")
      return
    parts.append("(")
    for i, v in enumerate(self.validators):
      if i > 0:
        parts.append(" and ")
      v.build_numba_expr_column_mode(
        arr_name, idx_name, ctx, parts, is_range_index=is_range_index
      )
    parts.append(")")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if not self.validators:
      return np.ones(data.shape, dtype=np.bool_)
    mask = self.validators[0]._get_mask_numpy(data)
    for v in self.validators[1:]:
      mask &= v._get_mask_numpy(data)
    return mask

  @staticmethod
  def _validate_children(
    children: list[BaseValidator[T]],
    data: T,
    context: ValidationContext,
  ) -> ValidationResult:
    failed_res: ValidationResult | None = None
    combined_mask: pd.Series[bool] | pd.DataFrame | None = None
    has_missing_mask = False
    for v in children:
      res = v.validate(data, context)
      if res.success:
        continue
      if failed_res is None:
        failed_res = res
      if res.mask is None:
        has_missing_mask = True
      elif not has_missing_mask:
        combined_mask = (
          res.mask
          if combined_mask is None
          else _combine_masks(combined_mask, res.mask, use_or=False)
        )
    if failed_res is None:
      return SUCCESS
    if has_missing_mask or combined_mask is None:
      return ValidationResult(success=False, message=failed_res.message)
    return ValidationResult(
      success=False, message=failed_res.message, mask=combined_mask
    )

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    # Try accelerated paths (when all children are Numba/NumPy supported)
    res = self._try_accelerated_validation(data, [self], context)
    if res is not None:
      return res

    # If a mix of pandas-only and >=2 Numba checks runs on large data, fuse the
    # Numba subset into one sub-And while still evaluating every child so masks
    # combine accurately and stateful checks see every chunk.
    cfg = get_config()
    if (
      cfg.use_numba
      and hasattr(data, "__len__")
      and len(data) >= cfg.numba_threshold
      and not (context.extra.get(CHUNKED_EXECUTION_KEY) and self.requires_chunk_state)
    ):
      numba_supported = [v for v in self.validators if v.numba_supported]
      if 2 <= len(numba_supported) < len(self.validators):  # noqa: PLR2004
        pandas_preferred = [v for v in self.validators if not v.numba_supported]
        return self._validate_children(
          [*pandas_preferred, And(*numba_supported)], data, context
        )

    return self._validate_children(self.validators, data, context)

  @override
  def decompose(self) -> list[BaseValidator[T]]:
    atoms: list[BaseValidator[T]] = []
    for v in self.validators:
      atoms.extend(v.decompose())
    return atoms

  @override
  def __str__(self) -> str:
    return "(" + " & ".join(str(v) for v in self.validators) + ")"

  @override
  def transform(self) -> list[BaseValidator[T]]:
    # Contradiction: And(A, ~A) can never pass on non-empty data. Reported when
    # the function is decorated, like contradictory bounds (`Gt(10), Lt(5)`).
    for v in self.validators:
      if (negated := ~v) in self.validators:
        raise LogicError(f"Contradictory checks: {v} & {negated} can never pass")
    return [self]


class Or[T: PandasLike](BaseValidator[T]):
  __slots__ = ("validators",)

  def __init__(self, *validators: BaseValidator[T] | type[BaseValidator[T]]) -> None:
    super().__init__()
    if not validators:
      raise TypeError(f"{type(self).__name__}() requires at least one validator")
    # Flatten nested Or validators for better debugging
    flattened: list[BaseValidator[T]] = []
    for val in validators:
      instance = ensure_instance(val)
      if isinstance(instance, Or):
        flattened.extend(instance.validators)
      else:
        flattened.append(instance)
    # Clone to ensure state isolation
    self.validators: tuple[BaseValidator[T], ...] = tuple(v.clone() for v in flattened)
    self.complexity = max(1, sum(v.complexity for v in self.validators))

  @override
  def clone(self) -> Or[T]:
    # Re-instantiate to trigger deep cloning in __init__
    return Or(*self.validators)

  @property
  @override
  def numba_supported(self) -> bool:
    return all(v.numba_supported for v in self.validators)

  @property
  @override
  def uses_index(self) -> bool:
    return any(v.uses_index for v in self.validators)

  @property
  @override
  def numba_fusable(self) -> bool:
    return all(v.numba_fusable for v in self.validators)

  @property
  @override
  def chunkable(self) -> bool:
    return all(v.chunkable for v in self.validators)

  @property
  @override
  def requires_chunk_state(self) -> bool:
    return any(v.requires_chunk_state for v in self.validators)

  @property
  @override
  def row_wise(self) -> bool:
    return all(v.row_wise for v in self.validators)

  @override
  def build_numba_expr(
    self,
    target: str,
    parts: list[str],
    arr_name: str = "arr",
    is_range_index: bool = False,
  ) -> None:
    if not self.validators:
      parts.append("False")
      return
    parts.append("(")
    for i, v in enumerate(self.validators):
      if i > 0:
        parts.append(" or ")
      v.build_numba_expr(
        target, parts, arr_name=arr_name, is_range_index=is_range_index
      )
    parts.append(")")

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    if not self.validators:
      parts.append("False")
      return
    parts.append("(")
    for i, v in enumerate(self.validators):
      if i > 0:
        parts.append(" or ")
      v.build_numba_expr_column_mode(
        arr_name, idx_name, ctx, parts, is_range_index=is_range_index
      )
    parts.append(")")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    if not self.validators:
      return np.zeros(data.shape, dtype=np.bool_)
    mask = self.validators[0]._get_mask_numpy(data)
    for v in self.validators[1:]:
      mask |= v._get_mask_numpy(data)
    return mask

  def _validate_fallback(self, data: T, context: ValidationContext) -> ValidationResult:
    # Stateful children must see every chunk, so don't short-circuit for them.
    exhaustive = self.requires_chunk_state
    results: list[ValidationResult] = []
    for v in self.validators:
      res = v.validate(data, context)
      if res.success and not exhaustive:
        return SUCCESS
      results.append(res)
    if any(r.success for r in results):
      return SUCCESS

    # Try to combine masks if all children provided one
    if all(r.mask is not None for r in results):
      combined_mask = results[0].mask
      for r in results[1:]:
        assert combined_mask is not None and r.mask is not None  # noqa: S101
        combined_mask = _combine_masks(combined_mask, r.mask, use_or=True)

      if combined_mask is not None and bool(combined_mask.values.all()):
        return SUCCESS
      return ValidationResult(success=False, message=str(self), mask=combined_mask)

    return ValidationResult(success=False, message=str(self))

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    # Try accelerated paths
    res = self._try_accelerated_validation(data, [self], context)
    if res is not None:
      return res

    # Children must produce per-row masks so we can combine them with `|`.
    if get_config().fail_fast:
      with Overrides(fail_fast=False):
        return self._validate_fallback(data, context)
    return self._validate_fallback(data, context)

  @override
  def transform(self) -> list[BaseValidator[T]]:
    # Tautology: Or(A, Not(A)) always passes. "Smart" negations are not exact
    # complements (Gt(0) | Le(0) still rejects NaN), so they are not folded.
    for v in self.validators:
      if not isinstance(v, Not) and Not(v) in self.validators:
        return [Pass()]
    return [self]

  @override
  def __str__(self) -> str:
    return "(" + " | ".join(str(v) for v in self.validators) + ")"


class Not[T: PandasLike](BaseValidator[T]):
  __slots__ = ("validator",)

  def __init__(self, validator: BaseValidator[T] | type[BaseValidator[T]], /) -> None:
    super().__init__()
    self.validator = ensure_instance(validator).clone()
    self.complexity = self.validator.complexity

  @override
  def clone(self) -> Not[T]:
    return Not(self.validator)

  @override
  def __str__(self) -> str:
    return f"~{self.validator}"

  @property
  @override
  def numba_supported(self) -> bool:
    return self.validator.numba_supported

  @property
  @override
  def uses_index(self) -> bool:
    return self.validator.uses_index

  @property
  @override
  def numba_fusable(self) -> bool:
    return self.validator.numba_fusable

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
    parts.append("(not (")
    self.validator.build_numba_expr(
      target, parts, arr_name=arr_name, is_range_index=is_range_index
    )
    parts.append("))")

  @override
  def build_numba_expr_column_mode(
    self,
    arr_name: str,
    idx_name: str,
    ctx: NumbaContext,
    parts: list[str],
    is_range_index: bool = False,
  ) -> None:
    parts.append("(not (")
    self.validator.build_numba_expr_column_mode(
      arr_name, idx_name, ctx, parts, is_range_index=is_range_index
    )
    parts.append("))")

  @override
  def _get_mask_numpy(self, data: npt.NDArray[np.floating]) -> npt.NDArray[np.bool_]:
    return ~self.validator._get_mask_numpy(data)

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    if self.validator.row_wise and hasattr(data, "__len__") and len(data) == 0:
      # Row-wise checks are complemented row by row: no rows, nothing fails
      # (as in the fused Numba kernels). `Not(Empty)` etc. still invert.
      return SUCCESS

    # Try accelerated paths
    res = self._try_accelerated_validation(data, [self], context)
    if res is not None:
      return res

    # Child must produce a per-row mask so we can invert it element-wise.
    if get_config().fail_fast:
      with Overrides(fail_fast=False):
        res = self.validator.validate(data, context)
    else:
      res = self.validator.validate(data, context)
    if res.mask is not None:
      inv_mask = ~(res.mask.fillna(False).astype(bool))
      if bool(inv_mask.to_numpy().all()):
        return SUCCESS
      return ValidationResult(success=False, message=str(self), mask=inv_mask)

    if not res.success:
      return SUCCESS
    return ValidationResult(success=False, message=str(self))


class Pass[T: PandasLike](BaseValidator[T]):
  """Always passes."""

  __slots__ = ()

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del data, context  # Unused
    return SUCCESS


class Fail[T: PandasLike](BaseValidator[T]):
  """Always fails."""

  __slots__ = ()

  @override
  def validate(self, data: T, context: ValidationContext) -> ValidationResult:
    del data, context  # Unused
    return ValidationResult(success=False, message=str(self))
