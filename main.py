import asyncio
from collections import defaultdict, deque
from contextlib import asynccontextmanager, suppress
import json
import logging
import os
from pathlib import Path
import secrets
import time
from typing import AsyncGenerator, Deque, Dict, Optional, Tuple, List

from dotenv import load_dotenv
import openai
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse, StreamingResponse
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from models.schemas import (
    AskIgnisRequest,
    AskIgnisResponse,
    ErrorResponse,
    HealthResponse,
    IgnisConfig,
    IgnisProviderCatalog,
)
from services.provider_catalog import PROVIDER_CATALOG
from services.ai_service import NoProviderConfiguredError, get_ai_service, peek_ai_service
from services.chroma_sync import sync_chroma_from_bucket
from services.version import IGNIS_VERSION, build_id

load_dotenv(override=True)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
)
logger = logging.getLogger("ignis.main")

REQUEST_DEADLINE_SECONDS = float(os.getenv("REQUEST_DEADLINE_SECONDS", "45"))
STARTUP_WAIT_SECONDS = float(os.getenv("STARTUP_WAIT_SECONDS", "25"))
HEALTH_MAX_WAIT_SECONDS = 240.0
CHROMA_BUCKET_MOUNT = Path(os.getenv("CHROMA_BUCKET_MOUNT", "/mnt/chroma_bucket"))
WARMING_UP_MESSAGE = "A forja ainda está aquecendo. Tente novamente em alguns instantes."
service_ready = asyncio.Event()

TIMEOUT_MESSAGE = "A forja demorou mais do que o esperado para responder. Tente novamente em instantes."
FAILURE_MESSAGE = "As chamas da forja vacilaram ao consultar os compêndios. Tente novamente em instantes."
QUOTA_EXHAUSTED_MESSAGE = "O limite de consultas do Ignis acabou por agora: a cota do provedor de IA foi esgotada. Tente novamente mais tarde, quando a cota for renovada."

SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

SCANNER_BLOCKED_PREFIXES = (
    "/.env",
    "/.git",
    "/wp-admin",
    "/wp-login",
    "/xmlrpc.php",
    "/phpmyadmin",
    "/phpinfo",
    "/actuator",
    "/vendor/phpunit",
    "/.aws",
)

STATUS_TITLES: Dict[int, str] = {
    400: "BadRequest",
    401: "Unauthorized",
    403: "Forbidden",
    404: "NotFound",
    422: "ValidationError",
    429: "TooManyRequests",
    500: "InternalError",
    503: "ServiceUnavailable",
    504: "GatewayTimeout",
}

OPENAPI_TAGS = [
    {
        "name": "Ignis",
        "description": "Serviço RAG do Mestre da Forja (Ignis) para consulta de regras de TTRPG (D&D 5e 2014/2024, Pathfinder 2e, Lancer RPG e compêndios oficiais).",
    },
    {
        "name": "Health",
        "description": "Monitoramento de disponibilidade e conexão com o banco vetorial ChromaDB.",
    },
]

SWAGGER_DESCRIPTION = "Microsserviço de Inteligência Artificial e RAG (Retrieval-Augmented Generation) do ecossistema **TableForge**."


class RateLimitExceededError(Exception):
    def __init__(self, retry_after_seconds: int, message: str) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, retry_after_seconds)
        self.message = message


class SlidingWindowRateLimiter:
    def __init__(self) -> None:
        self._ip_hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._user_hits: Dict[str, Deque[float]] = defaultdict(deque)
        self._window_seconds = 60.0

    def _prune_and_check(self, bucket: Deque[float], limit: int, now: float) -> Optional[int]:
        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = int(self._window_seconds - (now - bucket[0])) + 1
            return max(1, retry_after)
        bucket.append(now)
        return None

    def check(self, client_ip: Optional[str], user_id: Optional[str]) -> None:
        now = time.monotonic()
        ip_limit = int(os.getenv("RATE_LIMIT_PER_IP_MINUTE", "30"))
        user_limit = int(os.getenv("RATE_LIMIT_PER_USER_MINUTE", "15"))

        if client_ip:
            ip_retry = self._prune_and_check(self._ip_hits[client_ip], ip_limit, now)
            if ip_retry is not None:
                raise RateLimitExceededError(
                    retry_after_seconds=ip_retry,
                    message="Requisições demais a partir deste endereço em pouco tempo. Aguarde antes de consultar a forja novamente.",
                )

        if user_id:
            user_retry = self._prune_and_check(self._user_hits[user_id], user_limit, now)
            if user_retry is not None:
                raise RateLimitExceededError(
                    retry_after_seconds=user_retry,
                    message="As chamas da forja precisam respirar. Aguarde alguns segundos antes de enviar uma nova pergunta.",
                )


rate_limiter = SlidingWindowRateLimiter()

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="Chave de serviço (`IGNIS_API_KEY`) enviada pelo TableForge_Backend no formato `Bearer <chave>`.",
)


def generate_error_id() -> str:
    return secrets.token_hex(12).upper()


def build_error_payload(code: int, message: str, title: Optional[str] = None) -> dict:
    resolved_title = title or STATUS_TITLES.get(code, "Error")
    return {
        "id": generate_error_id(),
        "code": code,
        "title": resolved_title,
        "message": message,
    }


def extract_client_ip(request: Request) -> Optional[str]:
    end_user_ip = request.headers.get("x-client-ip", "").strip()
    if end_user_ip:
        return end_user_ip
    if os.getenv("IGNIS_API_KEY", "").strip():
        return None
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def verify_ignis_api_key(
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
) -> None:
    expected_key = os.getenv("IGNIS_API_KEY", "").strip()
    if not expected_key:
        return

    provided_key = bearer.credentials.strip() if bearer and bearer.credentials else ""

    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credencial de acesso ao Ignis ausente ou inválida.",
        )


def resolve_swagger_prefix() -> Optional[str]:
    raw_prefix = os.getenv("SWAGGER_ROUTE_PREFIX", "swagger").strip().strip("/")
    if not raw_prefix or raw_prefix.lower() in ("none", "false", "disabled"):
        return None
    if raw_prefix.endswith("/index.html"):
        raw_prefix = raw_prefix[: -len("/index.html")].strip("/")
    return f"/{raw_prefix}"


def warm_up_service() -> None:
    chroma_dir = Path(os.getenv("CHROMA_DB_DIR", str(Path(__file__).resolve().parent / "chroma_db")))
    sync_chroma_from_bucket(CHROMA_BUCKET_MOUNT, chroma_dir)
    service = get_ai_service()
    logger.info("Mestre da Forja (Ignis) pronto. Vetores em: %s", service.chroma_dir.resolve())


async def run_warm_up() -> None:
    try:
        await asyncio.to_thread(warm_up_service)
    except Exception as error:
        logger.error("Falha na inicialização da IA: %s", error, exc_info=True)
    finally:
        service_ready.set()


def startup_status() -> str:
    if peek_ai_service() is not None:
        return "healthy"
    return "failed" if service_ready.is_set() else "starting"


async def ready_ai_service():
    service = peek_ai_service()
    if service is not None:
        return service
    try:
        await asyncio.wait_for(service_ready.wait(), STARTUP_WAIT_SECONDS)
    except asyncio.TimeoutError as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=WARMING_UP_MESSAGE) from exc
    return get_ai_service()


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    port = os.getenv("PORT", "8000")
    swagger_path = resolve_swagger_prefix()
    logger.info("🔥 Inicializando o microsserviço TableForge_Ignis...")
    if swagger_path:
        logger.info("📖 Swagger UI disponível em: http://localhost:%s%s/index.html", port, swagger_path)
    app.state.warm_up_task = asyncio.create_task(run_warm_up())
    yield
    logger.info("Encerrando o microsserviço TableForge_Ignis.")


swagger_prefix = resolve_swagger_prefix()
swagger_docs_url = f"{swagger_prefix}/index.html" if swagger_prefix else None

app = FastAPI(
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
    @app.get(swagger_prefix, include_in_schema=False)
    async def redirect_to_swagger_index() -> RedirectResponse:
        return RedirectResponse(url=swagger_docs_url)

raw_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").strip()
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type"],
    expose_headers=["Retry-After"],
)


@app.middleware("http")
async def scanner_shield_middleware(request: Request, call_next):
    lowered_path = request.url.path.lower()
    if any(lowered_path.startswith(prefix) for prefix in SCANNER_BLOCKED_PREFIXES):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content=build_error_payload(
                code=status.HTTP_404_NOT_FOUND,
                title="NotFound",
                message="Recurso não encontrado.",
            ),
        )
    return await call_next(request)


@app.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    tags=["Health"],
    summary="Verificação de saúde do microsserviço",
    description=(
        "Retorna o estado operacional do serviço Ignis e a conectividade com o banco vetorial ChromaDB. "
        "Com `?wait=<segundos>` a resposta aguarda o fim da inicialização (máximo de 240 s), "
        "mantendo a instância com CPU alocada enquanto o índice é copiado."
    ),
)
async def health_check(wait: float = 0) -> HealthResponse:
    if wait > 0 and not service_ready.is_set():
        with suppress(asyncio.TimeoutError):
            await asyncio.wait_for(service_ready.wait(), min(wait, HEALTH_MAX_WAIT_SECONDS))
    service = peek_ai_service()
    chroma_ready = service is not None and service.vector_store is not None
    return HealthResponse(
        status=startup_status(),
        service="TableForge_Ignis",
        version=IGNIS_VERSION,
        build=build_id(),
        chroma_connected=chroma_ready,
    )


def resolve_client_source(payload: AskIgnisRequest, request: Request) -> str:
    if payload.client_source == "panel":
        return "panel"
    header_source = request.headers.get("x-client-source", "").strip().lower()
    if header_source == "panel":
        return "panel"
    origin = (request.headers.get("origin") or request.headers.get("referer") or "").lower()
    if "painel" in origin or "panel" in origin:
        return "panel"
    return "app"


@app.get(
    "/config",
    response_model=IgnisConfig,
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Obter configurações e diretrizes do Ignis",
    dependencies=[Depends(verify_ignis_api_key)],
)
async def get_ignis_config() -> IgnisConfig:
    service = await ready_ai_service()
    await service.arefresh_config()
    return service.get_config()


@app.put(
    "/config",
    response_model=IgnisConfig,
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Atualizar configurações e diretrizes do Ignis",
    dependencies=[Depends(verify_ignis_api_key)],
)
async def update_ignis_config(config: IgnisConfig) -> IgnisConfig:
    service = await ready_ai_service()
    await service.arefresh_config()
    try:
        return await asyncio.to_thread(service.update_config, config)
    except ValueError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc


@app.get(
    "/providers",
    response_model=List[IgnisProviderCatalog],
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Catálogo de provedores e modelos disponíveis para a cadeia do Ignis",
    dependencies=[Depends(verify_ignis_api_key)],
)
async def get_ignis_providers() -> List[IgnisProviderCatalog]:
    return [IgnisProviderCatalog(**entry) for entry in PROVIDER_CATALOG]


def admit_ask_request(payload: AskIgnisRequest, http_request: Request, route: str) -> Tuple[Optional[str], str]:
    user_identifier = str(payload.user_id) if payload.user_id is not None else None
    client_ip = extract_client_ip(http_request)
    client_source = resolve_client_source(payload, http_request)

    rate_limiter.check(client_ip=client_ip, user_id=user_identifier)

    logger.info(
        "Recebida requisição %s | user_id: %s | source: %s | ip: %s | question: %s",
        route,
        user_identifier,
        client_source,
        client_ip or "trusted-gateway",
        payload.question,
    )
    return user_identifier, client_source


def extract_fallback_events_payload(exc: BaseException) -> List[dict]:
    events = getattr(exc, "fallback_events", None) or getattr(exc.__cause__, "fallback_events", None)
    if not events:
        return []
    return [item.model_dump() if hasattr(item, "model_dump") else item for item in events]
def is_provider_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, openai.RateLimitError) or isinstance(exc.__cause__, openai.RateLimitError)


def format_sse(event: str, data: object) -> str:
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


ASK_IGNIS_ERROR_RESPONSES = {
    status.HTTP_400_BAD_REQUEST: {
        "model": ErrorResponse,
        "description": "Pergunta inválida, fora do limite de tamanho ou bloqueada por tentativa de Prompt Injection.",
    },
    status.HTTP_401_UNAUTHORIZED: {
        "model": ErrorResponse,
        "description": "Chave de API (`IGNIS_API_KEY`) ausente ou inválida.",
    },
    status.HTTP_429_TOO_MANY_REQUESTS: {
        "model": ErrorResponse,
        "description": "Limite de requisições por minuto excedido (acompanha header `Retry-After`).",
    },
    status.HTTP_500_INTERNAL_SERVER_ERROR: {
        "model": ErrorResponse,
        "description": "Falha interna ao consultar o banco vetorial ou o provedor de LLM.",
    },
    status.HTTP_503_SERVICE_UNAVAILABLE: {
        "model": ErrorResponse,
        "description": "O provedor de IA recusou a consulta por limite de uso (quota/rate limit).",
    },
    status.HTTP_504_GATEWAY_TIMEOUT: {
        "model": ErrorResponse,
        "description": f"A consulta excedeu o prazo máximo de processamento (`REQUEST_DEADLINE_SECONDS`, padrão {REQUEST_DEADLINE_SECONDS:.0f}s).",
    },
}


@app.post(
    "/ask-ignis",
    response_model=AskIgnisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Consulta ao Mestre da Forja (Ignis)",
    description=(
        "Envia uma dúvida de regras mecânicas ou criação de campanha para o Mestre da Forja (Ignis). "
        "Retorna a resposta limpa (`answer`), a expressão visual principal (`expression`), os trechos "
        "com mudança dinâmica de expressão por parágrafo (`segments`) e as fontes consultadas (`source_documents`). "
        "Requer chave de API (`IGNIS_API_KEY`) quando configurada no ambiente."
    ),
    dependencies=[Depends(verify_ignis_api_key)],
    responses=ASK_IGNIS_ERROR_RESPONSES,
)
async def ask_ignis(payload: AskIgnisRequest, http_request: Request) -> AskIgnisResponse:
    user_identifier, client_source = admit_ask_request(payload, http_request, "/ask-ignis")
    service = await ready_ai_service()

    try:
        return await asyncio.wait_for(
            service.aquery(
                question=payload.question,
                user_id=user_identifier,
                client_source=client_source,
                history=payload.history,
                topic=payload.topic,
                user_name=payload.user_name,
            ),
            timeout=REQUEST_DEADLINE_SECONDS,
        )
    except TimeoutError as exc:
        logger.warning(
            "Consulta ao Ignis excedeu o prazo de %.0fs | user_id: %s | question: %s",
            REQUEST_DEADLINE_SECONDS,
            user_identifier,
            payload.question,
        )
        raise HTTPException(status_code=status.HTTP_504_GATEWAY_TIMEOUT, detail=TIMEOUT_MESSAGE) from exc
    except NoProviderConfiguredError as exc:
        logger.warning("Consulta recusada: nenhum provedor de IA configurado.")
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except Exception as exc:
        if is_provider_rate_limit(exc):
            fallback_payload = extract_fallback_events_payload(exc)
            logger.warning("Provedor de IA recusou a consulta por limite de uso: %s", exc)
            if fallback_payload:
                body = build_error_payload(status.HTTP_503_SERVICE_UNAVAILABLE, QUOTA_EXHAUSTED_MESSAGE, "ServiceUnavailable")
                body["fallback_events"] = fallback_payload
                return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content=body)
            raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=QUOTA_EXHAUSTED_MESSAGE) from exc
        logger.error("Falha ao processar requisição no Ignis: %s", exc, exc_info=True)
        raise HTTPException(status_code=status.HTTP_500_INTERNAL_SERVER_ERROR, detail=FAILURE_MESSAGE) from exc


@app.post(
    "/ask-ignis/stream",
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Consulta ao Mestre da Forja (Ignis) com streaming (SSE)",
    description=(
        "Mesma consulta de `/ask-ignis`, mas a resposta chega como Server-Sent Events (`text/event-stream`). "
        "Eventos emitidos, na ordem: `sources` (lista de `source_documents`), depois uma sequência de "
        "`expression` (troca da expressão visual) e `delta` (trecho de texto com a expressão vigente), e por fim "
        "`done` com o payload completo de `AskIgnisResponse`. Em falha, um evento `error` carrega o `ErrorResponse`."
    ),
    dependencies=[Depends(verify_ignis_api_key)],
    responses={
        status.HTTP_200_OK: {
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
            "description": "Fluxo SSE com os eventos `sources`, `expression`, `delta`, `done` e `error`.",
        },
        **{code: spec for code, spec in ASK_IGNIS_ERROR_RESPONSES.items() if code != status.HTTP_504_GATEWAY_TIMEOUT},
    },
)
async def ask_ignis_stream(payload: AskIgnisRequest, http_request: Request) -> StreamingResponse:
    user_identifier, client_source = admit_ask_request(payload, http_request, "/ask-ignis/stream")
    service = await ready_ai_service()

    async def event_source() -> AsyncGenerator[str, None]:
        try:
            async with asyncio.timeout(REQUEST_DEADLINE_SECONDS):
                async for event_name, data in service.astream(
                    question=payload.question,
                    user_id=user_identifier,
                    client_source=client_source,
                    history=payload.history,
                    topic=payload.topic,
                    user_name=payload.user_name,
                ):
                    yield format_sse(event_name, data)
        except TimeoutError:
            logger.warning(
                "Streaming do Ignis excedeu o prazo de %.0fs | user_id: %s | question: %s",
                REQUEST_DEADLINE_SECONDS,
                user_identifier,
                payload.question,
            )
            yield format_sse("error", build_error_payload(status.HTTP_504_GATEWAY_TIMEOUT, TIMEOUT_MESSAGE))
        except NoProviderConfiguredError as exc:
            logger.warning("Streaming recusado: nenhum provedor de IA configurado.")
            yield format_sse("error", build_error_payload(status.HTTP_503_SERVICE_UNAVAILABLE, str(exc)))
        except Exception as exc:
            if is_provider_rate_limit(exc):
                fallback_payload = extract_fallback_events_payload(exc)
                logger.warning("Provedor de IA recusou o streaming por limite de uso: %s", exc)
                err_body = build_error_payload(status.HTTP_503_SERVICE_UNAVAILABLE, QUOTA_EXHAUSTED_MESSAGE)
                if fallback_payload:
                    err_body["fallback_events"] = fallback_payload
                yield format_sse("error", err_body)
                return
            logger.error("Falha no streaming do Ignis: %s", exc, exc_info=True)
            yield format_sse("error", build_error_payload(status.HTTP_500_INTERNAL_SERVER_ERROR, FAILURE_MESSAGE))

    return StreamingResponse(event_source(), media_type="text/event-stream", headers=SSE_HEADERS)


@app.exception_handler(RateLimitExceededError)
async def rate_limit_exception_handler(request: Request, exc: RateLimitExceededError) -> JSONResponse:
    return JSONResponse(
        status_code=status.HTTP_429_TOO_MANY_REQUESTS,
        headers={"Retry-After": str(exc.retry_after_seconds)},
        content=build_error_payload(
            code=status.HTTP_429_TOO_MANY_REQUESTS,
            title="TooManyRequests",
            message=exc.message,
        ),
    )


@app.exception_handler(RequestValidationError)
async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    first_error = exc.errors()[0] if exc.errors() else {}
    raw_msg = str(first_error.get("msg", "Dados de entrada inválidos."))
    clean_msg = raw_msg.replace("Value error, ", "")
    return JSONResponse(
        status_code=status.HTTP_400_BAD_REQUEST,
        content=build_error_payload(
            code=status.HTTP_400_BAD_REQUEST,
            title="BadRequest",
            message=clean_msg,
        ),
    )


@app.exception_handler(StarletteHTTPException)
async def http_exception_handler(request: Request, exc: StarletteHTTPException) -> JSONResponse:
    return JSONResponse(
        status_code=exc.status_code,
        content=build_error_payload(
            code=exc.status_code,
            message=str(exc.detail),
        ),
    )


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    logger.error("Erro não tratado na API do Ignis: %s", exc, exc_info=True)
    return JSONResponse(
        status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
        content=build_error_payload(
            code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            title="InternalError",
            message="Erro interno inesperado no serviço Ignis.",
        ),
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("main:app", host=host, port=port, reload=True)
