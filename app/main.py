from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import logging

from dotenv import load_dotenv
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import RedirectResponse

from app.core.config import Settings, get_settings
from app.core.dependencies import AppContainer, build_container, shutdown_container
from app.core.exceptions import register_exception_handlers
from app.core.middleware import ScannerBlockMiddleware
from app.routers import admin, chat, health, ingestion
from app.services.version import IGNIS_VERSION

load_dotenv(override=True)

OPENAPI_TAGS = [
    {
        "name": "Ignis",
        "description": "Serviço RAG do Mestre da Forja (Ignis) para consulta de regras de TTRPG (D&D 5e 2014/2024, Pathfinder 2e, Lancer RPG e compêndios oficiais).",
    },
    {
        "name": "Health",
        "description": "Monitoramento de disponibilidade e conexão com o banco vetorial ChromaDB.",
    },
    {
        "name": "Ingestion",
        "description": "Gerenciamento de coleções e indexação de documentos no ChromaDB.",
    },
]

SWAGGER_DESCRIPTION = "Microsserviço de Inteligência Artificial e RAG (Retrieval-Augmented Generation) do ecossistema **TableForge**."


def _configure_logging(level: str) -> None:
    logging.basicConfig(
        level=level,
        format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings = get_settings()
    logger = logging.getLogger("ignis.main")
    logger.info("🔥 Inicializando o microsserviço TableForge_Ignis...")
    if settings.swagger_prefix:
        logger.info("📖 Swagger UI disponível em: http://localhost:%s%s/index.html", settings.port, settings.swagger_prefix)

    container: AppContainer = await build_container(settings)
    app.state.container = container
    try:
        yield
    finally:
        await shutdown_container(container)


def create_app(settings: Settings | None = None) -> FastAPI:
    resolved_settings = settings or get_settings()
    _configure_logging(resolved_settings.log_level)

    swagger_prefix = resolved_settings.swagger_prefix
    swagger_docs_url = f"{swagger_prefix}/index.html" if swagger_prefix else None

    application = FastAPI(
        title="TableForge Ignis AI",
        version=IGNIS_VERSION,
        description=SWAGGER_DESCRIPTION,
        openapi_tags=OPENAPI_TAGS,
        docs_url=swagger_docs_url,
        redoc_url=f"{swagger_prefix}/redoc" if swagger_prefix else None,
        openapi_url=f"{swagger_prefix}/v1/swagger.json" if swagger_prefix else None,
        swagger_ui_parameters={
            "persistAuthorization": True,
            "displayRequestDuration": True,
        },
        lifespan=lifespan,
    )

    if swagger_prefix and swagger_docs_url:
        @application.get(swagger_prefix, include_in_schema=False)
        async def redirect_to_swagger_index() -> RedirectResponse:
            return RedirectResponse(url=swagger_docs_url)

    application.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_settings.cors_allowed_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "OPTIONS"],
        allow_headers=["Authorization", "Content-Type"],
        expose_headers=["Retry-After"],
    )
    application.add_middleware(ScannerBlockMiddleware)

    register_exception_handlers(application)

    application.include_router(health.router)
    application.include_router(chat.router)
    application.include_router(admin.router)
    application.include_router(ingestion.router)

    return application


app = create_app()
