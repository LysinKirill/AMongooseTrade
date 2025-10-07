from dataclasses import dataclass
from typing import Any

from dataAccess.models.model.config.pre_train.BasePreTrainConfigRecord import BasePreTrainConfigRecord


@dataclass(frozen=True)
class LstmPreTrainConfigRecord(BasePreTrainConfigRecord):
    hidden_size: int
    num_layers: int
    sequence_length: int
    output_size: int = 1
    dropout: float = 0.0
    input_size: int = 1  # TODO: seems to always be equal to 1

    @classmethod
    def from_query_row(
            cls,
            config_dict: dict[str, Any]
    ):
        return cls(**config_dict)
