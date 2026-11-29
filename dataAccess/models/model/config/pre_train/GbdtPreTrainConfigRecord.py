from dataclasses import dataclass
from typing import Any

from dataAccess.models.model.config.pre_train.BasePreTrainConfigRecord import BasePreTrainConfigRecord


@dataclass(frozen=True)
class GbdtPreTrainConfigRecord(BasePreTrainConfigRecord):
    depth: int
    learning_rate: float
    iterations: int
    l2_leaf_reg: float = 3.0

    @classmethod
    def from_query_row(cls, config_dict: dict[str, Any]):
        return cls(**config_dict)
