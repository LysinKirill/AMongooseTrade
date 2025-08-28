from dataclasses import dataclass


@dataclass(frozen=True)
class TrainingResultModel:
    created_model_id: int
