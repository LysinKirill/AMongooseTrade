from dataclasses import dataclass

from app.domain.models.ml_model.configuration.post_train.BasePostTrainConfig import BasePostTrainConfig


@dataclass
class LstmPostTrainConfigModel(BasePostTrainConfig):
    hidden_size: int
    num_layers: int
    sequence_length: int
    normalizer_mins: list[float]
    normalizer_maxs: list[float]
