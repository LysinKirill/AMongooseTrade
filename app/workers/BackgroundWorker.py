import asyncio
import logging
import traceback
from abc import ABC, abstractmethod
from typing import Optional

logger = logging.getLogger(__name__)


class BackgroundWorker(ABC):
    def __init__(
            self,
            interval_seconds: int = 60
    ):
        self.interval = interval_seconds
        self.is_running = False
        self._task: Optional[asyncio.Task] = None
        self._shutdown_event = asyncio.Event()

    async def start(self) -> None:
        if self.is_running:
            logger.warning(f"{self.__class__.__name__} is already running")
            return

        self.is_running = True
        self._shutdown_event.clear()
        logger.info(f"Starting {self.__class__.__name__}")

        self._task = asyncio.create_task(self._run_worker())

    async def _run_worker(self) -> None:
        """Main worker loop"""
        while self.is_running and not self._shutdown_event.is_set():
            try:
                await self._run_iteration()
            except asyncio.CancelledError:
                logger.info(f"{self.__class__.__name__} was cancelled")
                break
            except Exception as e:
                logger.error(f"Error in worker iteration: {str(e)}"
                             f" {traceback.format_exc()}")

            try:
                await asyncio.wait_for(
                    self._shutdown_event.wait(),
                    timeout=self.interval
                )
                break
            except asyncio.TimeoutError:
                continue

    async def stop(self) -> None:
        """Graceful stop - waits for current iteration to complete"""
        if not self.is_running:
            return

        logger.info(f"Stopping {self.__class__.__name__} gracefully")
        self.is_running = False
        self._shutdown_event.set()

        if self._task:
            await self._task
            self._task = None

    async def shutdown(self) -> None:
        """Immediate shutdown - cancels current iteration"""
        logger.info(f"Shutting down {self.__class__.__name__} immediately")
        self.is_running = False
        self._shutdown_event.set()

        if self._task and not self._task.done():
            self._task.cancel()
            try:
                await self._task
            except asyncio.CancelledError:
                logger.info(f"{self.__class__.__name__} task cancelled")
            except Exception as e:
                logger.error(f"Error during shutdown: {str(e)}")
            finally:
                self._task = None

        await self._worker_shutdown()

    async def _worker_shutdown(self) -> None:
        """Override this method for worker-specific shutdown logic"""
        pass

    @abstractmethod
    async def _run_iteration(self) -> None:
        pass