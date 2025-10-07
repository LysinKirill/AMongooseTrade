from dataclasses import dataclass

from app.domain.models.ml_model.configuration.pre_train.BaseModelKind import BaseModelKind


@dataclass(frozen=True)
class LstmModelKindModel(BaseModelKind):
    hidden_size: int
    num_layers: int
    sequence_length: int
