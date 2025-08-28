import asyncio
import logging
import traceback
from datetime import datetime, timezone
from typing import Dict
from concurrent.futures import Future

from app.domain.models.ml_model.TrainingResultModel import TrainingResultModel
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
        self.active_sessions: Dict[TrainingSessionId, Future] = {}
        self.lock = asyncio.Lock()
        self.main_loop = asyncio.get_event_loop()

    async def _run_iteration(self):
        logger.debug(f"Running iteration of {self.__class__.__name__}")

        pending_result = await self.model_service.get_training_sessions_by_status(TrainingSessionStatusModel.PENDING)
        pending = pending_result.sessions if hasattr(pending_result, 'sessions') else []

        async with self.lock:
            available_slots = self.max_simultaneous_sessions - len(self.active_sessions)

            for session in pending[:available_slots]:
                if session.id not in self.active_sessions:
                    logger.info(f"Starting training for session {session.id}")

                    try:
                        future = await self.model_service.train_model(session.id)
                        self.active_sessions[session.id] = future

                        future.add_done_callback(
                            lambda f, sid=session.id: asyncio.create_task(
                                self._handle_future_completion_threadsafe(f, sid)
                            )
                        )
                    except Exception as e:
                        logger.error(f"Failed to start training for session {session.id}. "
                                     f"Changing session status to Failed.\n"
                                     f"Reason of failure: {str(e)}.\n"
                                     f"Traceback: {traceback.format_exc()}")
                        await self.model_service.update_training_session(
                            session.id,
                            TrainingSessionStatusModel.FAILED,
                        )

    def _handle_future_completion_threadsafe(self, future: Future[TrainingResultModel], session_id: TrainingSessionId):
        asyncio.run_coroutine_threadsafe(
            self._handle_session_completion(future, session_id),
            self.main_loop
        )

    async def _handle_session_completion(self, future: Future[TrainingResultModel], session_id: TrainingSessionId) -> None:
        async with self.lock:
            if session_id in self.active_sessions:
                try:
                    training_result = future.result()

                    await self.model_service.update_training_session(
                        training_session_id=session_id,
                        new_status=TrainingSessionStatusModel.COMPLETED,
                        created_model_id=training_result.created_model_id,
                        finished_at=datetime.now(timezone.utc)
                    )
                    logger.info(f"Session {session_id} completed successfully")
                except asyncio.CancelledError:
                    await self.model_service.update_training_session(
                        training_session_id=session_id,
                        new_status=TrainingSessionStatusModel.CANCELLED,
                        finished_at=datetime.now(timezone.utc)
                    )
                    logger.info(f"Session {session_id} was cancelled")
                except Exception as e:
                    await self.model_service.update_training_session(
                        training_session_id=session_id,
                        new_status=TrainingSessionStatusModel.FAILED,
                        finished_at=datetime.now(timezone.utc)
                    )
                    logger.error(f"Session {session_id} failed with error: {str(e)}\n"
                                 f"Traceback: {traceback.format_exc()}")

                del self.active_sessions[session_id]

    async def _worker_shutdown(self):
        """Worker-specific shutdown logic"""
        logger.info(f"Shutting down {self.__class__.__name__}")

        async with self.lock:
            cancellation_tasks = []

            for session_id, future in self.active_sessions.items():
                if not future.done():
                    future.cancel()

                    cancellation_task = asyncio.create_task(
                        self._cancel_session(session_id, future)
                    )
                    cancellation_tasks.append(cancellation_task)

            if cancellation_tasks:
                try:
                    await asyncio.wait_for(
                        asyncio.gather(*cancellation_tasks, return_exceptions=True),
                        timeout=30.0
                    )
                except asyncio.TimeoutError:
                    logger.warning("Timeout during session cancellation")
                except Exception as e:
                    logger.error(f"Error during session cancellation: {str(e)}")

            self.active_sessions.clear()

    async def _cancel_session(self, session_id: TrainingSessionId, future: Future):
        """Cancel a session through the service and wait for completion"""
        try:
            await self.model_service.update_training_session(
                training_session_id=session_id,
                new_status=TrainingSessionStatusModel.CANCELLED
            )

            try:
                await asyncio.wait_for(
                    asyncio.get_event_loop().run_in_executor(
                        None,
                        TrainingSessionWorker._wait_for_future_completion,
                        future
                    ),
                    timeout=10.0
                )
            except asyncio.TimeoutError:
                logger.warning(f"Timeout waiting for session {session_id} to cancel")
            except asyncio.CancelledError:
                logger.info(f"Session {session_id} cancellation completed")
            except Exception as e:
                logger.warning(f"Session {session_id} cancellation had exception: {str(e)}")

        except Exception as e:
            logger.error(f"Error cancelling session {session_id}: {str(e)}")

    @staticmethod
    def _wait_for_future_completion(future: Future):
        try:
            return future.result()
        except asyncio.CancelledError:
            return None
        except Exception:
            raise
