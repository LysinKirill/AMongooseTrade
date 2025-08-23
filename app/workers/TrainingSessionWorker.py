import asyncio
import logging
from asyncio import Future
from concurrent.futures import ThreadPoolExecutor
from app.domain.models.execution.ExecutionStatusModel import ExecutionStatusModel
from app.domain.models.ml_model.TrainingSessionStatusModel import TrainingSessionStatusModel
from app.domain.services.IModelService import IModelService, TrainingSessionId
from app.workers.BackgroundWorker import BackgroundWorker

logger = logging.getLogger(__name__)

class TrainingSessionWorker(BackgroundWorker):
    def __init__(
            self,
            model_service: IModelService,
            interval_seconds: int = 30,
            max_simultaneous_sessions: int = 3
    ):
        super().__init__(interval_seconds)
        self.model_service = model_service
        self.max_simultaneous_sessions = max_simultaneous_sessions
        self.executor = ThreadPoolExecutor(max_workers=max_simultaneous_sessions)
        self.active_tasks: dict[TrainingSessionId, Future] = {}
        self.lock = asyncio.Lock()

    async def _run_iteration(self):
        logger.debug(f"Running iteration of {__name__}")
        pending = (await self.model_service.get_training_sessions_by_status(TrainingSessionStatusModel.PENDING)).sessions

        async with self.lock:
            available_slots = self.max_simultaneous_sessions - len(self.active_tasks)
            for execution in pending[:available_slots]:
                if execution.id not in self.active_tasks:
                    logger.info(f"Starting execution {execution.id}")
                    await self.model_service.start_training_session(execution.id)

                    # Submit the training pipeline to the thread pool
                    future = self.executor.submit(
                        self._run_training_pipeline,
                        execution.id
                    )
                    future.add_done_callback(
                        lambda f, exec_id=execution.id: asyncio.create_task(
                            self._handle_completion(f, exec_id)
                        )
                    self.active_tasks[execution.id] = future

                    # Check status of running executions
                    running = (await self.execution_service.get_executions(ExecutionStatusModel.RUNNING)).executions
                    for execution in running:
                        if
                    execution.id not in self.active_tasks:
                    # This execution was marked as running but isn't in our active tasks
                    logger.warning(f"Found orphaned running execution {execution.id}, marking as failed")
                    await self.execution_service.fail_execution(execution.id, "Orphaned execution")

                    async

                    def _run_training_pipeline(self, execution_id: str):
            """This method runs in a separate thread"""
            try:
                # Get the execution details and configuration
                execution = await self.execution_service.get_execution(execution_id)

                # Here you would create your TrainingPipeline instance based on execution details
                # For example:
                # pipeline = TrainingPipeline(
                #     training_configuration=execution.config,
                #     model_info=execution.model_info,
                #     ...
                # )

                # Run the pipeline (this would be adapted to your actual pipeline)
                # await pipeline.run_pipeline()

                # For now, just simulate a training process
                logger.info(f"Running training pipeline for execution {execution_id}")
                await asyncio.sleep(10)  # Simulate training time

                # Mark as completed
                await self.execution_service.complete_execution(execution_id)

            except Exception as e:
                logger.exception(f"Training pipeline failed for execution {execution_id}")
                await self.execution_service.fail_execution(execution_id, str(e))

        async def _handle_completion(self, future: Future, execution_id: str):
            """Handle completion of a training task"""
            try:
                # Get the result (which will re-raise any exceptions)
                future.result()
            except Exception as e:
                logger.error(f"Execution {execution_id} failed: {str(e)}")

            async with self.lock:
                # Remove from active tasks
                if execution_id in self.active_tasks:
                    del self.active_tasks[execution_id]

        async def cancel_execution(self, execution_id: str) -> bool:
            """Cancel a running execution"""
            async with self.lock:
                if execution_id in self.active_tasks:
                    future = self.active_tasks[execution_id]
                    future.cancel()

                    try:
                        # Wait for cancellation to complete
                        await asyncio.get_event_loop().run_in_executor(None, future.result)
                    except Exception as e:
                        logger.info(f"Execution {execution_id} was cancelled")

                    # Remove from active tasks
                    del self.active_tasks[execution_id]

                    # Update execution status
                    await self.execution_service.cancel_execution(execution_id)
                    return True

            return False

        async def get_execution_status(self, execution_id: str) -> Optional[ExecutionStatusModel]:
            """Get the status of an execution"""
            async with self.lock:
                if execution_id in self.active_tasks:
                    future = self.active_tasks[execution_id]
                    if future.running():
                        return ExecutionStatusModel.RUNNING
                    elif future.done():
                        return ExecutionStatusModel.COMPLETED if not future.cancelled() else ExecutionStatusModel.CANCELLED
                    else:
                        return ExecutionStatusModel.PENDING

            # If not in active tasks, check with the service
            execution = await self.execution_service.get_execution(execution_id)
            return execution.status if execution else None

        async def shutdown(self):
            """Clean shutdown of the worker"""
            # Cancel all running tasks
            async with self.lock:
                for execution_id, future in self.active_tasks.items():
                    future.cancel()
                    await self.execution_service.cancel_execution(execution_id)

                self.active_tasks.clear()

            # Shutdown the executor
            self.executor.shutdown(wait=True)
            await super().shutdown()
