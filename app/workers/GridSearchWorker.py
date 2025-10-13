import logging
import asyncio
import traceback
from typing import Optional
from app.domain.models.backtest.GridSearchStatusModel import GridSearchStatusModel
from app.domain.services.IBacktestService import IBacktestService
from app.workers.BackgroundWorker import BackgroundWorker

logger = logging.getLogger(__name__)


class GridSearchWorker(BackgroundWorker):
    def __init__(
            self,
            backtest_service: IBacktestService,
            interval_seconds: int = 60
    ):
        super().__init__(interval_seconds)
        self.backtest_service = backtest_service
        self.active_grid_search_task: Optional[asyncio.Task] = None

    async def stop(self) -> None:
        """Graceful stop - waits for current grid search to complete"""
        logger.info("Initiating graceful stop of GridSearchWorker")

        if self.active_grid_search_task and not self.active_grid_search_task.done():
            logger.info("Waiting for active grid search task to complete...")
            try:
                await self.active_grid_search_task
            except Exception as e:
                logger.error(f"Active grid search completed with error: {str(e)}")

        await super().stop()

    async def shutdown(self) -> None:
        """Immediate shutdown - cancels current grid search"""
        logger.info("Initiating immediate shutdown of GridSearchWorker")

        if self.active_grid_search_task and not self.active_grid_search_task.done():
            logger.info("Cancelling active grid search task...")
            self.active_grid_search_task.cancel()
            try:
                await self.active_grid_search_task
            except asyncio.CancelledError:
                logger.info("Active grid search task was cancelled")
            except Exception as e:
                logger.error(f"Error during grid search cancellation: {str(e)}")

        await super().shutdown()

    async def _run_iteration(self):
        logger.debug(f"Running iteration of {__name__}")

        if self.active_grid_search_task and not self.active_grid_search_task.done():
            logger.debug("Grid search task already in progress, skipping iteration")
            return

        if self.active_grid_search_task and self.active_grid_search_task.done():
            try:
                await self.active_grid_search_task
            except Exception as e:
                logger.error(f"Completed grid search task had exception: {str(e)}")
            finally:
                self.active_grid_search_task = None

        running = await self.backtest_service.get_first_grid_search_by_status(GridSearchStatusModel.RUNNING)
        if running is not None:
            logger.info(
                f"Found grid search in Running status. Grid search Id: {running.grid_search_id}. Attempting to continue run")
            grid_search_to_run = running
        else:
            grid_search_to_run = await self.backtest_service.get_first_grid_search_by_status(
                GridSearchStatusModel.PENDING)

        if grid_search_to_run is None:
            logger.debug("No grid search queued to run. Skipping iteration")
            return

        self.active_grid_search_task = asyncio.create_task(
            self._execute_grid_search(grid_search_to_run.grid_search_id)
        )
        logger.info(f"Started grid search task for grid search ID: {grid_search_to_run.grid_search_id}")

    async def _execute_grid_search(self, grid_search_id: int):
        try:
            await self.backtest_service.run_grid_search(grid_search_id)
            logger.info(f"Successfully completed grid search ID: {grid_search_id}")
        except asyncio.CancelledError:
            logger.warning(f"Grid search ID: {grid_search_id} was cancelled")
            await self.backtest_service.update_grid_search_status(grid_search_id, GridSearchStatusModel.CANCELLED)
            raise
        except Exception as e:
            logger.error(f"Error running grid search with id: {grid_search_id}: {str(e)}"
                         f"Stack trace: {traceback.format_exc()}")
            await self.backtest_service.update_grid_search_status(grid_search_id, GridSearchStatusModel.FAILED)