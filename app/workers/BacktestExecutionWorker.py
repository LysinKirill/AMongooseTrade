import asyncio
import logging
from app.domain.models.backtest.BacktestStatusModel import BacktestStatusModel
from app.domain.services.IBacktestService import IBacktestService
from app.workers.BackgroundWorker import BackgroundWorker


logger = logging.getLogger(__name__)

class BacktestExecutionWorker(BackgroundWorker):
    def __init__(
            self,
            backtest_service: IBacktestService,
            interval_seconds: int = 60
    ):
        super().__init__(interval_seconds)
        self.backtest_service = backtest_service
        self.active_backtest_task: asyncio.Task | None = None

    async def stop(self) -> None:
        """Graceful stop - waits for current backtest to complete"""
        logger.info("Initiating graceful stop of BacktestExecutionWorker")

        if self.active_backtest_task and not self.active_backtest_task.done():
            logger.info("Waiting for active backtest task to complete...")
            try:
                await self.active_backtest_task
            except Exception as e:
                logger.error(f"Active backtest completed with error: {str(e)}")

        await super().stop()

    async def shutdown(self) -> None:
        """Immediate shutdown - cancels current backtest"""
        logger.info("Initiating immediate shutdown of BacktestExecutionWorker")

        if self.active_backtest_task and not self.active_backtest_task.done():
            logger.info("Cancelling active backtest task...")
            self.active_backtest_task.cancel()
            try:
                await self.active_backtest_task
            except asyncio.CancelledError:
                logger.info("Active backtest task was cancelled")
            except Exception as e:
                logger.error(f"Error during backtest cancellation: {str(e)}")

        await super().shutdown()

    async def _run_iteration(self):
        logger.debug(f"Running iteration of {__name__}")

        if self.active_backtest_task and not self.active_backtest_task.done():
            logger.debug("Backtest task already in progress, skipping iteration")
            return

        # Clear completed task
        if self.active_backtest_task and self.active_backtest_task.done():
            try:
                await self.active_backtest_task
            except Exception as e:
                logger.error(f"Completed backtest task had exception: {str(e)}")
            finally:
                self.active_backtest_task = None

        running = await self.backtest_service.get_first_backtest_by_status(BacktestStatusModel.RUNNING)
        if running:
            logger.info(f"Found backtest in Running status. Backtest Id: {running.id}. Attempting to continue run")
            backtest_to_run = running
        else:
            backtest_to_run = await self.backtest_service.get_first_backtest_by_status(BacktestStatusModel.PENDING)

        if backtest_to_run is None:
            logger.debug("No backtest queued to run. Skipping iteration")
            return

        self.active_backtest_task = asyncio.create_task(
            self._execute_backtest(backtest_to_run.id)
        )
        logger.info(f"Started backtest task for backtest Id: {backtest_to_run.id}")

    async def _execute_backtest(self, backtest_id: int):
        try:
            await self.backtest_service.run_backtest(backtest_id)
            logger.info(f"Successfully completed backtest Id: {backtest_id}")
        except Exception as e:
            logger.error(f"Error running backtest with id: {backtest_id}: {str(e)}")
            await self.backtest_service.update_backtest_status(backtest_id, BacktestStatusModel.FAILED)
