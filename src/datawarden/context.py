from dataclasses import dataclass, field
from typing import TYPE_CHECKING

if TYPE_CHECKING:
  from .common import PandasLike


CHUNKED_EXECUTION_KEY = "__datawarden_chunked_execution__"
FULL_DATA_EXECUTION_KEY = "__datawarden_full_data_execution__"


@dataclass(slots=True)
class ValidationContext:
  root_data: "PandasLike"
  extra: dict[str, object] = field(default_factory=dict)
