from dataclasses import dataclass
from typing import Any


@dataclass
class LstmConfigRecord:
    input_size: int
    hidden_layer_size: int
    num_layers: int
    sequence_length: int
    output_size: int = 1
    dropout: float = 0.0

    @classmethod
    def from_query_row(
            cls,
            config_dict: dict[str, Any]
    ):
        return cls(**config_dict)
