from dataclasses import dataclass


@dataclass(frozen=True)
class LstmModelKindModel:
    hidden_size: int
    num_layers: int
    sequence_length: int
