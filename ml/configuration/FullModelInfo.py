import json
from dataclasses import dataclass
from datetime import datetime
from app.domain.models.ml_model.model_kind import ModelKindModel


@dataclass
class FullModelInfo: #TODO: should either be a domain entity or be replaced altogether. There should definitely be no dependency of kind domain -> ml or dataAccess -> ml
    id: int | None
    instrument_id: str
    name: str
    model_type: str                 #TODO: should be typed with ModelType or even better remove altogether and only use ModeKind
    created_at: datetime            #TODO: is it actually needed? probably can be removed
    model_configuration: ModelKindModel  #TODO: use domain model kind (or new ModelConfiguration class)
    normalizer_mins: list[float]    #TODO: should be a part of configuration
    normalizer_maxs: list[float]    #TODO: should be a part of configuration


    #TODO: check usages and remove
    @classmethod
    def from_json(cls, json_str: str):
        if json_str is None:
            return None
        config_dict = json.loads(json_str)
        return cls(**config_dict)
