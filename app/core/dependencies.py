import asyncio
from dataclasses import dataclass
import logging
from typing import Annotated

from fastapi import Depends, Request

from app.clients.bucket_sync_client import BucketSyncClient
from app.clients.protocols import AssistantEngineProtocol
from app.core.config import Settings, get_settings
from app.core.exceptions import ServiceWarmingUpError
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.repositories.chroma_repository import ChromaVectorRepository
from app.repositories.config_repository import ConfigRepository
from app.services.chat_service import ChatService
from app.services.config_service import ConfigService
from app.services.health_service import HealthService
from app.services.ingestion_service import IngestionService
from app.services.ai_service import get_ai_service, peek_ai_service

logger = logging.getLogger("ignis.dependencies")

WARMING_UP_MESSAGE = "A forja ainda está aquecendo. Tente novamente em alguns instantes."


@dataclass
class AppContainer:
    settings: Settings
    ready_event: asyncio.Event
    rate_limiter: SlidingWindowRateLimiter
    vector_repository: ChromaVectorRepository
    warm_up_task: asyncio.Task[None] | None = None


def _warm_up_blocking(settings: Settings) -> None:
    BucketSyncClient().sync(settings.chroma_bucket_mount, settings.chroma_db_dir)
    engine = get_ai_service()
    logger.info("Mestre da Forja (Ignis) pronto. Vetores em: %s", engine.chroma_dir.resolve())


async def _run_warm_up(container: AppContainer) -> None:
    try:
        await asyncio.to_thread(_warm_up_blocking, container.settings)
    except Exception as error:
        logger.error("Falha na inicialização da IA: %s", error, exc_info=True)
    finally:
        container.ready_event.set()


async def build_container(settings: Settings) -> AppContainer:
    container = AppContainer(
        settings=settings,
        ready_event=asyncio.Event(),
        rate_limiter=SlidingWindowRateLimiter(),
        vector_repository=ChromaVectorRepository(chroma_dir=settings.chroma_db_dir),
    )
    container.warm_up_task = asyncio.create_task(_run_warm_up(container))
    return container


async def shutdown_container(container: AppContainer) -> None:
    if container.warm_up_task and not container.warm_up_task.done():
        container.warm_up_task.cancel()
        try:
            await container.warm_up_task
        except asyncio.CancelledError:
            pass
    logger.info("Encerrando o microsserviço TableForge_Ignis.")


def get_container(request: Request) -> AppContainer:
    container: AppContainer | None = getattr(request.app.state, "container", None)
    if container is None:
        return AppContainer(
            settings=get_settings(),
            ready_event=asyncio.Event(),
            rate_limiter=SlidingWindowRateLimiter(),
            vector_repository=ChromaVectorRepository(chroma_dir=get_settings().chroma_db_dir),
        )
    return container


AppContainerDep = Annotated[AppContainer, Depends(get_container)]


def get_rate_limiter(container: AppContainerDep) -> SlidingWindowRateLimiter:
    return container.rate_limiter


RateLimiterDep = Annotated[SlidingWindowRateLimiter, Depends(get_rate_limiter)]


def get_health_service(container: AppContainerDep) -> HealthService:
    return HealthService(
        ready_event=container.ready_event,
        peek_engine=peek_ai_service,
        max_wait_seconds=container.settings.health_max_wait_seconds,
    )


HealthServiceDep = Annotated[HealthService, Depends(get_health_service)]


async def get_ready_engine(container: AppContainerDep) -> AssistantEngineProtocol:
    engine = peek_ai_service()
    if engine is not None:
        return engine
    try:
        await asyncio.wait_for(
            container.ready_event.wait(),
            container.settings.startup_wait_seconds,
        )
    except asyncio.TimeoutError as exc:
        raise ServiceWarmingUpError(WARMING_UP_MESSAGE) from exc
    return get_ai_service()


AssistantEngineDep = Annotated[AssistantEngineProtocol, Depends(get_ready_engine)]


def get_chat_service(
    container: AppContainerDep,
    engine: AssistantEngineDep,
) -> ChatService:
    return ChatService(
        engine=engine,
        request_deadline_seconds=container.settings.request_deadline_seconds,
    )


ChatServiceDep = Annotated[ChatService, Depends(get_chat_service)]


def get_config_service(engine: AssistantEngineDep) -> ConfigService:
    return ConfigService(repository=ConfigRepository(engine=engine))


ConfigServiceDep = Annotated[ConfigService, Depends(get_config_service)]


def get_ingestion_service(container: AppContainerDep) -> IngestionService:
    def _on_ingested() -> None:
        engine = peek_ai_service()
        notify = getattr(engine, "notify_knowledge_updated", None) if engine is not None else None
        if callable(notify):
            notify()

    return IngestionService(vector_repository=container.vector_repository, on_ingested=_on_ingested)


IngestionServiceDep = Annotated[IngestionService, Depends(get_ingestion_service)]
