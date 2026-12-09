import asyncio
from contextlib import suppress
from typing import Callable

from app.clients.protocols import AssistantEngineProtocol
from app.schemas.health import HealthResponse
from app.services.version import IGNIS_VERSION, build_id


class HealthService:
    def __init__(
        self,
        ready_event: asyncio.Event,
        peek_engine: Callable[[], AssistantEngineProtocol | None],
        max_wait_seconds: float,
    ) -> None:
        self._ready_event = ready_event
        self._peek_engine = peek_engine
        self._max_wait_seconds = max_wait_seconds

    def startup_status(self) -> str:
        if self._peek_engine() is not None:
            return "healthy"
        return "failed" if self._ready_event.is_set() else "starting"

    async def check(self, wait_seconds: float = 0.0) -> HealthResponse:
        if wait_seconds > 0 and not self._ready_event.is_set():
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(
                    self._ready_event.wait(),
                    min(wait_seconds, self._max_wait_seconds),
                )
        engine = self._peek_engine()
        chroma_ready = engine is not None and engine.vector_store is not None
        return HealthResponse(
            status=self.startup_status(),
            service="TableForge_Ignis",
            version=IGNIS_VERSION,
            build=build_id(),
            chroma_connected=chroma_ready,
        )
