"""Tests for Is lambda validator."""

import pandas as pd
import pytest

from datawarden import Validated, validate
from datawarden.exceptions import ValidationError
from datawarden.validators.value import Is, Rows


class TestIsValidator:
  """Tests for Is lambda validator."""

  def test_series_valid(self):
    """Test Is with valid Series."""

    @validate
    def process(data: Validated[pd.Series, Is(lambda x: (x > 0).all())]) -> pd.Series:
      return data

    data = pd.Series([1, 2, 3])
    result = process(data)
    assert result.equals(data)

  def test_series_invalid(self):
    """Test Is with invalid Series."""

    @validate
    def process(data: Validated[pd.Series, Is(lambda x: (x > 0).all())]) -> pd.Series:
      return data

    data = pd.Series([1, -2, 3])
    with pytest.raises(ValidationError):
      process(data)

  def test_dataframe_valid(self):
    """Test Is with valid DataFrame."""

    @validate
    def process(
      df: Validated[pd.DataFrame, Is(lambda d: (d > 0).all().all())],
    ) -> pd.DataFrame:
      return df

    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    result = process(df)
    assert result.equals(df)

  def test_dataframe_invalid(self):
    """Test Is with invalid DataFrame."""

    @validate
    def process(
      df: Validated[pd.DataFrame, Is(lambda d: (d > 0).all().all())],
    ) -> pd.DataFrame:
      return df

    df = pd.DataFrame({"a": [1, -2], "b": [3, 4]})
    with pytest.raises(ValidationError):
      process(df)

  def test_is_with_name(self):
    """Test Is with custom name."""

    @validate
    def process(
      data: Validated[pd.Series, Is(lambda x: (x > 0).all(), name="positive")],
    ) -> pd.Series:
      return data

    data = pd.Series([1, -2, 3])
    with pytest.raises(ValidationError):
      process(data)

  def test_is_series_mask_na_fails(self):
    """Test Is treats missing values in a predicate mask as failures."""

    @validate
    def process(
      data: Validated[
        pd.Series,
        Is(lambda x: pd.Series([True, pd.NA], index=x.index, dtype="boolean")),
      ],
    ) -> pd.Series:
      return data

    with pytest.raises(ValidationError):
      process(pd.Series([1, 2]))

  def test_rows_mask_na_fails(self):
    """Test Rows treats missing row predicate results as failures."""

    @validate
    def process(
      data: Validated[
        pd.DataFrame,
        Rows(lambda row: pd.NA if row["a"] == 2 else True),
      ],
    ) -> pd.DataFrame:
      return data

    with pytest.raises(ValidationError):
      process(pd.DataFrame({"a": [1, 2]}))
