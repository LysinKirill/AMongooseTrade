import asyncio
import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class BackgroundWorker(ABC):
    def __init__(
            self,
            interval_seconds: int = 60
    ):
        self.interval = interval_seconds
        self.is_running = False

    async def start(self) -> None:
        self.is_running = True
        logger.info(f"Starting {__name__}")
        while self.is_running:
            try:
                await self._run_iteration()
            except Exception as e:
                logger.error(f"Error in worker iteration: {str(e)}")

            await asyncio.sleep(self.interval)

    async def stop(self) -> None:
        self.is_running = False
        logger.info(f"Stopping {__name__}")
        #TODO: worker task cancellation

    @abstractmethod
    async def _run_iteration(self) -> None:
        pass

