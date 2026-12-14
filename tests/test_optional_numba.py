"""Datawarden works, with identical results, when Numba is not installed."""

import numpy as np
import pandas as pd
import pytest

from datawarden import (
  Finite,
  Gt,
  NotEmpty,
  Validated,
  ValidationError,
  config,
  validate,
)
from datawarden.config import Config, Overrides


@pytest.fixture
def no_numba(monkeypatch: pytest.MonkeyPatch):
  monkeypatch.setattr(config, "NUMBA_AVAILABLE", False)
  config.reset()
  yield
  monkeypatch.undo()
  config.reset()


@pytest.mark.usefixtures("no_numba")
def test_use_numba_is_forced_off():
  assert Config(use_numba=True).use_numba is False
  assert config.get_config().use_numba is False
  config.set(use_numba=True)
  assert config.get_config().use_numba is False
  with Overrides(use_numba=True) as cfg:
    assert cfg.use_numba is False


@pytest.mark.usefixtures("no_numba")
def test_large_input_validates_without_numba():
  @validate
  def total(x: Validated[pd.Series, NotEmpty, Finite, Gt(0)]) -> float:
    return float(x.sum())

  big = pd.Series(np.arange(1, 100_001, dtype=float))
  assert total(big) == big.sum()

  bad = big.copy()
  bad.iloc[[5, 7]] = [-1.0, np.inf]
  with pytest.raises(ValidationError, match=r"Gt\(0\) \(1/100000 rows failed\)"):
    total(bad)
