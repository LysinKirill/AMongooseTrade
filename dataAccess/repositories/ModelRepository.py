import copy
import io
import json
from dataclasses import is_dataclass, fields
from datetime import datetime
from typing import Type
from typing import TypeVar

import torch
from pydapper.commands import CommandsAsync

from app.domain.models.ml_model.configuration.pre_train import ModelKindModel
from dataAccess.interfaces.IModelRepository import IModelRepository
from dataAccess.interfaces.IPgConnectionProvider import IPgConnectionProvider
from dataAccess.models.model.GetAllModelsInfo import GetAllModelsInfo
from dataAccess.models.model.GetModelResponse import GetModelResponse
from dataAccess.models.model.ModelType import ModelType
from dataAccess.models.model.ShortModelInfo import ShortModelInfo
from dataAccess.models.model.config.post_train import PostTrainConfigRecord
from dataAccess.models.model.config.post_train.GbdtPostTrainConfigRecord import GbdtPostTrainConfigRecord
from dataAccess.models.model.config.post_train.LstmPostTrainConfigRecord import LstmPostTrainConfigRecord
from ml.module.GbdtStockModel import GbdtStockModel
from ml.module.StockPriceLstm import StockPriceLstm

T = TypeVar('T')


class ModelRepository(IModelRepository):
    def __init__(self, connection_provider: IPgConnectionProvider):
        self.connection_provider = connection_provider
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    async def add_model(
            self,
            instrument_id: str,
            name: str,
            model_type: ModelType,
            model: torch.nn.Module | GbdtStockModel,
            configuration: ModelKindModel
    ) -> int:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            if isinstance(model, GbdtStockModel):
                model_bytes = model.save()
            else:
                buffer = io.BytesIO()
                torch.save(model.state_dict(), buffer)
                model_bytes = buffer.getvalue()

            model_id = await commands.execute_scalar_async(
                '''
                INSERT INTO models (
                    instrument_id, 
                    name, 
                    type, 
                    model_bytes, 
                    config
                )
                VALUES (
                    ?instrument_id?, 
                    ?name?, 
                    ?type?, 
                    ?model_bytes?, 
                    ?config?
                )
                RETURNING id;
                ''',
                param={
                    "instrument_id": instrument_id,
                    "name": name,
                    "type": model_type,
                    "model_bytes": model_bytes,
                    "config": json.dumps(configuration) if configuration else None
                }
            )
            return model_id

    async def get_short_model_info(
            self,
            model_id: int
    ) -> ShortModelInfo | None:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            record = await commands.query_first_or_default_async(
                '''
                SELECT
                    id,
                    instrument_id, 
                    name, 
                    type as model_type,
                    created_at
                FROM models 
                WHERE id = ?model_id?
                ''',
                param={"model_id": model_id},
                default=None
            )

            if record is None:
                return None

        return ShortModelInfo(
            id=record['id'],
            instrument_id=record['instrument_id'],
            name=record['name'],
            model_type=record['model_type'],
            created_at=record['created_at']
        )

    async def get_model(
            self,
            model_id: int
    ) -> GetModelResponse | None:
        async with self.connection_provider.get_connection() as commands:
            commands: CommandsAsync

            record = await commands.query_first_or_default_async(
                '''
                SELECT
                    id,
                    instrument_id, 
                    name, 
                    type as model_type,
                    created_at,
                    model_bytes, 
                    config
                FROM models 
                WHERE id = ?model_id?
                ''',
                param={"model_id": model_id},
                default=None
            )

            if not record:
                return None

            config_class = ModelRepository._get_post_train_config_class_by_type(record['model_type'])
            model_config = ModelRepository._load_dataclass(
                config_class,
                json.loads(record['config'])
            )

            if record['model_type'] == ModelType.GBDT:
                # the cbm payload carries the trained hyperparameters
                model_copy = GbdtStockModel.load(record['model_bytes'])
            else:
                model_cls = ModelRepository._get_model_class_by_type(record['model_type'])
                model_for_init = model_cls(model_config).to(self.device)

                model_copy = copy.deepcopy(model_for_init)

                buffer = io.BytesIO(record['model_bytes'])
                state_dict = torch.load(buffer, map_location=torch.device('cpu'))
                model_copy.load_state_dict(state_dict)

            return GetModelResponse(
                id=record['id'],
                instrument_id=record['instrument_id'],
                name=record['name'],
                model_type=record['model_type'],
                model=model_copy,
                config=model_config,
                created_at=record['created_at']
            )

    async def get_all_models_info(self) -> GetAllModelsInfo:
        async with (self.connection_provider.get_connection() as commands):
            commands: CommandsAsync

            records = await commands.query_async(
                '''
                SELECT 
                    id,
                    instrument_id,
                    name,
                    type as model_type,
                    created_at
                FROM models
                ORDER BY created_at DESC
                '''
            )

            models = [
                ShortModelInfo(
                    id=record['id'],
                    instrument_id=record['instrument_id'],
                    name=record['name'],
                    model_type=record['model_type'],
                    created_at=record['created_at']
                )
                for record in records
            ]

            return GetAllModelsInfo(models=models)

    @staticmethod
    def _get_model_class_by_type(model_type: ModelType) -> Type:
        match model_type:
            case ModelType.LSTM: return StockPriceLstm
            case ModelType.GBDT: return GbdtStockModel

        raise ValueError(f'Model type {model_type} not recognized')

    @staticmethod
    def _get_post_train_config_class_by_type(model_type: ModelType) -> PostTrainConfigRecord:
        match model_type:
            case ModelType.LSTM: return LstmPostTrainConfigRecord
            case ModelType.GBDT: return GbdtPostTrainConfigRecord

        raise ValueError(f'Model type {model_type} not recognized')

    @staticmethod
    def _load_dataclass(cls: Type[T], data: dict, **field_types) -> T: #TODO: get rid off field_types
        if not is_dataclass(cls):
            raise ValueError(f"{cls.__name__} is not a dataclass")

        converted = {}
        for field in fields(cls):
            if field.name not in data:
                continue

            value = data[field.name]

            try:
                if field.type is datetime:
                    converted[field.name] = datetime.fromisoformat(value) if isinstance(value, str) else value

                elif is_dataclass(field.type):
                    converted[field.name] = ModelRepository._load_dataclass(field.type, value)
                elif is_dataclass(field_types.get(field.name)):
                    converted[field.name] = ModelRepository._load_dataclass(field_types.get(field.name), value)
                elif hasattr(field.type, "__origin__") and field.type.__origin__ is list:
                    if field.type.__args__[0] is float:
                        converted[field.name] = [float(x) for x in value]
                    else:
                        converted[field.name] = list(value)

                else:
                    converted[field.name] = value

            except (ValueError, TypeError) as e:
                raise ValueError(f"Failed to convert field '{field.name}': {str(e)}") from e

        return cls(**converted)