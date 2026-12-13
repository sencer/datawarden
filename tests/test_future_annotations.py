from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from datawarden import Validated, validate
from datawarden.exceptions import ValidationError
from datawarden.validators import Finite, Gt


def test_future_annotations_are_validated() -> None:
  @validate
  def process(data: Validated[pd.Series, Finite]) -> float:
    return float(data.sum())

  assert process(pd.Series([1.0, 2.0])) == pytest.approx(3.0)

  with pytest.raises(ValidationError):
    process(pd.Series([1.0, np.inf]))


def test_future_annotations_preserve_optional_none_skip() -> None:
  @validate
  def process(data: Validated[pd.Series, Gt(0)] | None = None) -> int:
    if data is None:
      return 0
    return len(data)

  assert process(None) == 0
  assert process(pd.Series([1.0, 2.0])) == 2

  with pytest.raises(ValidationError):
    process(pd.Series([1.0, -1.0]))


def test_subscripted_pandas_types_are_accepted() -> None:
  # pandas-stubs makes pd.Series / pd.DataFrame generic for type checkers only;
  # at runtime the type arguments are ignored.
  @validate
  def process(
    prices: Validated[pd.Series[float], Gt(0)],
    frame: Validated[pd.DataFrame, Finite] | None = None,
    index: Validated[pd.Index[int], Gt(0)] | None = None,
  ) -> Validated[pd.Series[float], Finite]:
    del frame, index
    return prices

  process(pd.Series([1.0]), index=pd.Index([1, 2]))
  with pytest.raises(ValidationError, match=r"argument 'prices': Gt\(0\)"):
    process(pd.Series([-1.0]))
  with pytest.raises(ValidationError, match=r"Expected pandas.Index, got list"):
    process(pd.Series([1.0]), index=[1, 2])  # pyright: ignore[reportArgumentType]
