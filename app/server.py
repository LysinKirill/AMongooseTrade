import asyncio
import grpc
import os
import logging
import sys
from app.configuration.EnvLoader import load_env
from dependency_injector import containers, providers
from grpc_reflection.v1alpha import reflection
from app.configuration import Settings, SupportedInstrumentsOptions
from app.grpcServices.InvestGrpcService import InvestGrpcService
from app.grpcServices.ModelGrpcService import ModelGrpcService
from app.grpcServices.BacktestGrpcService import BacktestGrpcService
from app.grpcServices.TradingDataGrpcService import TradingDataGrpcService
from app.interceptors.ContextInterceptor import ContextInterceptor
from app.proto import (
    user_pb2_grpc,
    invest_pb2_grpc,
    model_pb2_grpc,
    backtest_pb2_grpc,
    trading_data_pb2_grpc, user_pb2, invest_pb2, model_pb2, backtest_pb2, trading_data_pb2
)
from app.grpcServices.UserGrpcService import UserGrpcService
from app.services.BacktestService import BacktestService
from app.services.InvestService import InvestService
from app.services.TradingDataService import TradingDataService
from app.services.ModelExecutionService import ModelExecutionService
from app.services.ModelService import ModelService
from app.services.UserService import UserService
from app.services.ClaimValuesService import ClaimValuesService
from app.infrastructure.GrpcContextAccessor import GrpcContextAccessor
from app.workers.BacktestExecutionWorker import BacktestExecutionWorker
from app.workers.CandleUpdateWorker import CandleUpdateWorker
from app.workers.GridSearchWorker import GridSearchWorker
from app.workers.ModelExecutionWorker import ModelExecutionWorker
from app.workers.TrainingSessionWorker import TrainingSessionWorker
from dataAccess.repositories.BacktestRepository import BacktestRepository
from dataAccess.repositories.CandleRepository import CandleRepository
from dataAccess.repositories.ExecutionRepository import ExecutionRepository
from dataAccess.repositories.GridSearchRepository import GridSearchRepository
from dataAccess.repositories.TrainingSessionRepository import TrainingSessionRepository
from dataAccess.repositories.UserRepository import UserRepository
from dataAccess.repositories.ModelRepository import ModelRepository
from dataAccess.PgConnectionProvider import PgConnectionProvider
from externalClients.TInvestApi.handlers.MarketDataClient import MarketDataClient
from externalClients.TInvestApi.handlers.InstrumentsClient import InstrumentsClient
from externalClients.TInvestApi.handlers.OperationsClient import OperationClient
from externalClients.TInvestApi.handlers.UserClient import UserClient
from ml.data.ApiBroker import ApiBroker
from ml.data.ApiCandleGenerator import ApiCandleGenerator
from ml.data.ConstantTradingWindowManager import ConstantTradingWindowManager
from ml.data.RetryPolicy import RetryPolicy
from ml.data.configuration.BackoffStrategy import BackoffStrategy
from ml.data.configuration.RetryPolicyConfiguration import RetryPolicyConfiguration


logging.getLogger('asyncio').setLevel(logging.CRITICAL)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    stream=sys.stdout
)

logger = logging.getLogger(__name__)

SECONDS_IN_MINUTE = 60
GRACE_PERIOD_IN_SECOND = 15
SERVER_PORT = 50051

TINKOFF_API_PROD = 'invest-public-api.tinkoff.ru:443'
TINKOFF_API_SANDBOX = 'sandbox-invest-public-api.tinkoff.ru:443'
load_env()


class Container(containers.DeclarativeContainer):
    config = providers.Configuration()

    settings = providers.Singleton(Settings.Settings)

    supported_instruments_options = providers.Factory(
        SupportedInstrumentsOptions.SupportedInstrumentsOptions,
        settings = settings
    )

    retry_policy_configuration = RetryPolicyConfiguration(
        initial_delay_in_seconds=5,
        allowed_attempts=3,
        backoff_strategy=BackoffStrategy.Linear
    )

    t_api_endpoint = config.TINKOFF_API_PROD
    jwt_secret = config.JWT_SECRET

    context_accessor = providers.Singleton(GrpcContextAccessor)
    claim_values_service = providers.Singleton(
        ClaimValuesService,
        context_accessor=context_accessor,
        jwt_secret=jwt_secret,
    )

    pg_connection_provider = providers.Singleton(
        PgConnectionProvider,
        username=os.getenv('PYTHON_DB_USER'),
        password=os.getenv('PYTHON_DB_PASSWORD'),
        host=os.getenv('PYTHON_DB_HOST'),
        port=int(os.getenv('PYTHON_DB_PORT')),
        db=os.getenv('PYTHON_DB_NAME')
    )

    user_repository = providers.Factory(
        UserRepository,
        connection_provider=pg_connection_provider
    )

    model_repository = providers.Factory(
        ModelRepository,
        connection_provider=pg_connection_provider
    )

    execution_repository = providers.Factory(
        ExecutionRepository,
        connection_provider=pg_connection_provider
    )

    backtest_repository = providers.Factory(
        BacktestRepository,
        connection_provider=pg_connection_provider
    )

    grid_search_repository = providers.Factory(
        GridSearchRepository,
        connection_provider=pg_connection_provider
    )

    candle_repository = providers.Factory(
        CandleRepository,
        connection_provider=pg_connection_provider
    )

    training_session_repository = providers.Factory(
        TrainingSessionRepository,
        connection_provider=pg_connection_provider
    )

    user_client = providers.Factory(
        UserClient,
        endpoint=t_api_endpoint,
        claim_values_service=claim_values_service,
        user_repository=user_repository,
    )
    instruments_client = providers.Factory(
        InstrumentsClient,
        endpoint=t_api_endpoint,
        claim_values_service=claim_values_service,
        user_repository=user_repository,
    )
    marketdata_client = providers.Factory(
        MarketDataClient,
        endpoint=t_api_endpoint,
        claim_values_service=claim_values_service,
        user_repository=user_repository,
    )
    operations_client = providers.Factory(
        OperationClient,
        endpoint=t_api_endpoint,
        claim_values_service=claim_values_service,
        user_repository=user_repository,
    )

    user_service = providers.Factory(
        UserService,
        user_client=user_client,
        operations_client=operations_client,
        user_repository=user_repository,
        jwt_secret=jwt_secret,
    )

    invest_service = providers.Factory(
        InvestService,
        instruments_client=instruments_client,
        marketdata_client=marketdata_client,
        supported_instruments_options=supported_instruments_options
    )

    trading_data_service = providers.Factory(
        TradingDataService,
        marketdata_client=marketdata_client,
        candle_repository=candle_repository,
    )

    model_service = providers.Factory(
        ModelService,
        model_repository=model_repository,
        training_session_repository=training_session_repository,
        user_repository=user_repository,
        claim_values_service=claim_values_service
    )

    candle_generator_factory = providers.Singleton(
        ApiCandleGenerator,
        marketdata_client=marketdata_client,
        fetch_delay_in_seconds=SECONDS_IN_MINUTE,
        retry_policy=RetryPolicy(retry_policy_configuration)
    )
    broker = providers.Singleton(
        ApiBroker
    )

    # TODO: replace with proper trading window manager
    trading_window_manager = providers.Singleton(
        ConstantTradingWindowManager,
        constant_trading_flag=True
    )

    model_execution_service = providers.Factory(
        ModelExecutionService,
        model_repository=model_repository,
        execution_repository=execution_repository,
        user_repository=user_repository,
        user_service=user_service,
        candle_generator_factory=candle_generator_factory,
        broker=broker,
        trading_window_manager=trading_window_manager,
    )

    backtest_service = providers.Factory(
        BacktestService,
        backtest_repository=backtest_repository,
        user_repository=user_repository,
        model_repository=model_repository,
        instruments_client=instruments_client,
        claim_values_service=claim_values_service,
        grid_search_repository=grid_search_repository
    )
    user_grpc_service = providers.Factory(
        UserGrpcService,
        user_service=user_service,
        claim_values_service=claim_values_service
    )
    invest_grpc_service = providers.Factory(
        InvestGrpcService,
        invest_service=invest_service,
        claim_values_service=claim_values_service
    )
    model_grpc_service = providers.Factory(
        ModelGrpcService,
        model_service=model_service,
        model_execution_service=model_execution_service,
        claim_values_service=claim_values_service
    )
    backtest_grpc_service = providers.Factory(
        BacktestGrpcService,
        claim_values_service=claim_values_service,
        backtest_service=backtest_service
    )
    trading_data_grpc_service = providers.Factory(
        TradingDataGrpcService,
        claim_values_service=claim_values_service,
        trading_data_service=trading_data_service
    )

    model_execution_worker = providers.Factory(
        ModelExecutionWorker,
        execution_service=model_execution_service,
        interval_seconds=60
    )

    backtest_execution_worker = providers.Factory(
        BacktestExecutionWorker,
        backtest_service=backtest_service,
        interval_seconds=15
    )

    grid_search_worker = providers.Factory(
        GridSearchWorker,
        backtest_service=backtest_service,
        interval_seconds=15
    )

    training_session_worker = providers.Factory(
        TrainingSessionWorker,
        model_service=model_service,
        interval_seconds=60,
        max_simultaneous_sessions=3
    )

    candle_update_worker = providers.Factory(
        CandleUpdateWorker,
        connection_provider=pg_connection_provider,
        invest_token=os.getenv('INVEST_TOKEN'),
        universe_path=os.getenv('CANDLE_UNIVERSE_PATH', 'ml/data/universe.json'),
        interval_seconds=300,
    )


async def serve():
    jwt_secret = os.environ.get("JWT_SECRET")
    if not jwt_secret:
        raise ValueError("Environment variable JWT_SECRET is not set!")

    container = Container()
    container.config.override({
        'TINKOFF_API_PROD': TINKOFF_API_PROD,
        'JWT_SECRET': jwt_secret,
    })

    context_interceptor = ContextInterceptor(container.context_accessor())

    server = grpc.aio.server(
        interceptors=(context_interceptor,)
    )

    register_grpc_services(container, server)

    try:
        server.add_insecure_port(f'[::]:{SERVER_PORT}')
        logger.info(f"Server started on [::]:{SERVER_PORT}")

    except Exception as e:
        logger.error(f"Failed to start server: {str(e)}")
        raise

    await server.start()
    logger.info("Server is running...")

    execution_worker = container.model_execution_worker()
    backtest_worker = container.backtest_execution_worker()
    grid_search_worker = container.grid_search_worker()
    training_session_worker = container.training_session_worker()
    candle_update_worker = container.candle_update_worker()

    await execution_worker.start()
    await backtest_worker.start()
    await grid_search_worker.start()
    await training_session_worker.start()
    await candle_update_worker.start()

    try:
        while True:
            await asyncio.sleep(1)
    except (asyncio.CancelledError, KeyboardInterrupt):
        logger.info("Shutdown signal received. Gracefully stopping server...")

        #TODO: stop tasks in parallel
        await execution_worker.stop()
        await backtest_worker.stop()
        await grid_search_worker.stop()
        await training_session_worker.stop()
        await candle_update_worker.stop()

        await server.stop(GRACE_PERIOD_IN_SECOND)

        logger.info("Server shutdown complete")

def add_grpc_reflection(server: grpc.aio.server) -> None:
    SERVICE_NAMES = (
        user_pb2.DESCRIPTOR.services_by_name['UserService'].full_name,
        invest_pb2.DESCRIPTOR.services_by_name['InvestService'].full_name,
        model_pb2.DESCRIPTOR.services_by_name['ModelService'].full_name,
        backtest_pb2.DESCRIPTOR.services_by_name['BacktestService'].full_name,
        trading_data_pb2.DESCRIPTOR.services_by_name['TradingDataService'].full_name,
        reflection.SERVICE_NAME,
    )
    reflection.enable_server_reflection(SERVICE_NAMES, server)

def register_grpc_services(container: Container, server: grpc.Server) -> None:
    user_grpc_service = container.user_grpc_service()
    user_pb2_grpc.add_UserServiceServicer_to_server(user_grpc_service, server)

    invest_grpc_service = container.invest_grpc_service()
    invest_pb2_grpc.add_InvestServiceServicer_to_server(invest_grpc_service, server)

    model_grpc_service = container.model_grpc_service()
    model_pb2_grpc.add_ModelServiceServicer_to_server(model_grpc_service, server)

    backtest_grpc_service = container.backtest_grpc_service()
    backtest_pb2_grpc.add_BacktestServiceServicer_to_server(backtest_grpc_service, server)

    trading_data_grpc_service = container.trading_data_grpc_service()
    trading_data_pb2_grpc.add_TradingDataServiceServicer_to_server(trading_data_grpc_service, server)

    add_grpc_reflection(server)

if __name__ == '__main__':
    if os.name == 'nt':
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    if 'pydevd' in sys.modules:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
        try:
            loop.run_until_complete(serve())
        finally:
            loop.close()
    else:
        asyncio.run(serve())
