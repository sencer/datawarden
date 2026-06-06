import pandas as pd

from datawarden import Overrides, Validated, get_config, validate
from datawarden.context import ValidationContext
from datawarden.validators.base import (
  SUCCESS,
  BaseValidator,
  Priority,
  ValidationResult,
)
from datawarden.validators.numeric import Gt
from datawarden.validators.structural import Column


def test_parallel_execution() -> None:
  df = pd.DataFrame({"a": range(20), "b": range(20)})

  @validate
  def process(
    _df: Validated[pd.DataFrame, Column("a", Gt(-1)), Column("b", Gt(-1))],
  ) -> bool:
    return True

  # Trigger parallel path
  with Overrides(parallel_threshold_rows=10):
    process(df)

  # Trigger serial path
  with Overrides(parallel_threshold_rows=100):
    process(df)


class ConfigAwareValidator(BaseValidator[pd.Series]):
  priority = Priority.VECTORIZED

  def validate(
    self,
    data: pd.Series,
    context: ValidationContext,
  ) -> ValidationResult:
    del data, context
    if get_config().numba_threshold == 123:
      return SUCCESS
    return ValidationResult(success=False, message="worker config was not propagated")


def test_parallel_execution_propagates_context_overrides() -> None:
  df = pd.DataFrame({"a": range(20), "b": range(20)})

  @validate
  def process(
    _df: Validated[
      pd.DataFrame,
      Column("a", ConfigAwareValidator()),
      Column("b", ConfigAwareValidator()),
    ],
  ) -> bool:
    return True

  with Overrides(parallel_threshold_rows=10, numba_threshold=123):
    assert process(df)
