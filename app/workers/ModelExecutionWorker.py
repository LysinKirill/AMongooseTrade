import logging
from app.domain.models.execution.ExecutionStatusModel import ExecutionStatusModel
from app.domain.services.IModelExecutionService import IModelExecutionService
from app.workers.BackgroundWorker import BackgroundWorker


logger = logging.getLogger(__name__)

class ModelExecutionWorker(BackgroundWorker):
    def __init__(
            self,
            execution_service: IModelExecutionService,
            interval_seconds: int = 60
    ):
        super().__init__(interval_seconds)
        self.execution_service = execution_service

    async def _run_iteration(self):
        logger.debug(f"Running iteration of {__name__}")
        pending = (await self.execution_service.get_executions(ExecutionStatusModel.PENDING)).executions

        for execution in pending:
            logger.info(f"Starting execution {execution.id}")
            await self.execution_service.start_execution(execution.id)

        running = (await self.execution_service.get_executions(ExecutionStatusModel.RUNNING)).executions

        for execution in running:
            await self.execution_service.run_execution(execution.id)
