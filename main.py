from collections import defaultdict, deque
from contextlib import asynccontextmanager
import logging
import os
import secrets
import time
from typing import AsyncGenerator, Deque, Dict, Optional

from dotenv import load_dotenv
from fastapi import Depends, FastAPI, HTTPException, Request, Security, status
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.security import APIKeyHeader, HTTPAuthorizationCredentials, HTTPBearer
from starlette.exceptions import HTTPException as StarletteHTTPException

from models.schemas import (
    AskIgnisRequest,
    AskIgnisResponse,
    ErrorResponse,
    HealthResponse,
)
from services.ai_service import get_ai_service

load_dotenv(override=True)

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
)
logger = logging.getLogger("ignis.main")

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
}

OPENAPI_TAGS = [
    {
        "name": "Ignis",
        "description": "Oráculo RAG do Mestre da Forja para consulta de regras de TTRPG (D&D 5e 2014/2024, Pathfinder 2e, Lancer RPG e compêndios oficiais).",
    },
    {
        "name": "Health",
        "description": "Monitoramento de disponibilidade e conexão com o banco vetorial ChromaDB.",
    },
]

SWAGGER_DESCRIPTION = """
Microsserviço de Inteligência Artificial e **RAG (*Retrieval-Augmented Generation*)** do ecossistema **TableForge**.

### 🔥 Persona: Ignis (Mestre da Forja)
Ignis atua como guardião dos compêndios mecânicos e co-autor de campanhas, respondendo dúvidas de jogadores e mestres com base estrita nas fontes oficiais indexadas.

### 🎭 Sistema de Expressões Visuais (`expression` & `segments`)
A resposta do endpoint `POST /ask-ignis` retorna tanto a expressão principal (`expression`) quanto a lista ordenada de blocos de fala (`segments`), permitindo que o front-end troque o sprite do Ignis conforme ele fala cada parágrafo:
- `neutral`: Saudação padrão ou postura calma na forja.
- `focused`: Explicando regras passo a passo, mecânicas ou cálculos.
- `confident`: Cravando um veredito oficial com certeza absoluta.
- `angry`: Esforço pesado na bigorna, alerta de perigo mortal ou bronca.
- `exhausted`: Cansado, quando não encontra a regra nos livros ou em erro/rate limit.
- `wink`: Dando uma dica esperta de mestre, sugestão criativa ou despedida.
- `focused-on-paper`: Consultando ou citando diretamente um livro, tabela ou página.
- `side`: Olhando de canto (desconfiado de combo apelão ou regra ambígua).
- `laughing`: Rindo de uma situação caótica, falha crítica ou piada de mesa.
- `surprised`: Chocado/surpreso com acerto crítico, dano alto ou reviravolta.

### 🛡️ Camadas de Segurança (Padrão TableForge)
- **Autenticação Service-to-Service (`IGNIS_API_KEY`):** Suporte via header `Authorization: Bearer <token>` ou `X-Api-Key: <token>`. Clique no botão **Authorize** ao lado para autenticar no Swagger.
- **Rate Limiting por Usuário e IP:** Proteção de cota do LLM com cabeçalho `Retry-After` em respostas `HTTP 429`.
- **Proteção contra Prompt Injection:** Validação estrutural e sanitização de instruções maliciosas no payload.
- **Respostas de Erro Padronizadas:** Estrutura idêntica ao `TableForge_Backend` (`id`, `code`, `title`, `message`).
"""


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

    def check(self, client_ip: str, user_id: Optional[str]) -> None:
        now = time.monotonic()
        ip_limit = int(os.getenv("RATE_LIMIT_PER_IP_MINUTE", "30"))
        user_limit = int(os.getenv("RATE_LIMIT_PER_USER_MINUTE", "15"))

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
api_key_header_scheme = APIKeyHeader(
    name="X-Api-Key",
    auto_error=False,
    scheme_name="ApiKeyHeader",
    description="Chave de serviço (`IGNIS_API_KEY`) enviada diretamente no header `X-Api-Key`.",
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


def extract_client_ip(request: Request) -> str:
    forwarded_for = request.headers.get("x-forwarded-for")
    if forwarded_for:
        return forwarded_for.split(",")[0].strip()
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


async def verify_ignis_api_key(
    bearer: Optional[HTTPAuthorizationCredentials] = Security(bearer_scheme),
    api_key_header: Optional[str] = Security(api_key_header_scheme),
) -> None:
    expected_key = os.getenv("IGNIS_API_KEY", "").strip()
    if not expected_key:
        return

    provided_key = ""
    if bearer and bearer.credentials:
        provided_key = bearer.credentials.strip()
    elif api_key_header:
        provided_key = api_key_header.strip()

    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Credencial de acesso ao Ignis ausente ou inválida.",
        )


def resolve_swagger_prefix() -> Optional[str]:
    raw_prefix = os.getenv("SWAGGER_ROUTE_PREFIX", "docs").strip().strip("/")
    if not raw_prefix or raw_prefix.lower() in ("none", "false", "disabled"):
        return None
    return f"/{raw_prefix}"


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    port = os.getenv("PORT", "8000")
    swagger_path = resolve_swagger_prefix()
    logger.info("🔥 Inicializando o microsserviço TableForge_Ignis...")
    if swagger_path:
        logger.info("📖 Swagger UI disponível em: http://localhost:%s%s", port, swagger_path)
    try:
        service = get_ai_service()
        logger.info(
            "Mestre da Forja (Ignis) pronto. Vetores em: %s",
            service.chroma_dir.resolve(),
        )
    except Exception as error:
        logger.warning("Inicialização preliminar da IA com aviso: %s", error)
    yield
    logger.info("Encerrando o microsserviço TableForge_Ignis.")


swagger_prefix = resolve_swagger_prefix()

app = FastAPI(
    title="TableForge Ignis AI",
    version="1.0.0",
    description=SWAGGER_DESCRIPTION,
    openapi_tags=OPENAPI_TAGS,
    docs_url=swagger_prefix,
    redoc_url=f"{swagger_prefix}/redoc" if swagger_prefix else None,
    openapi_url=f"{swagger_prefix}/openapi.json" if swagger_prefix else None,
    swagger_ui_parameters={
        "persistAuthorization": True,
        "displayRequestDuration": True,
    },
    lifespan=lifespan,
)

raw_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").strip()
allowed_origins = [origin.strip() for origin in raw_origins.split(",") if origin.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins or ["*"],
    allow_credentials=True,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-Api-Key"],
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
    description="Retorna o estado operacional do serviço Ignis e a conectividade com o banco vetorial ChromaDB.",
)
async def health_check() -> HealthResponse:
    service = get_ai_service()
    chroma_ready = service.vector_store is not None
    return HealthResponse(
        status="healthy",
        service="TableForge_Ignis",
        version="1.0.0",
        chroma_connected=chroma_ready,
    )


@app.post(
    "/ask-ignis",
    response_model=AskIgnisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Consulta ao Mestre da Forja (Ignis)",
    description=(
        "Envia uma dúvida de regras mecânicas ou criação de campanha para o oráculo de IA RAG (Ignis). "
        "Retorna a resposta limpa (`answer`), a expressão visual principal (`expression`), os trechos "
        "com mudança dinâmica de expressão por parágrafo (`segments`) e as fontes consultadas (`source_documents`). "
        "Requer chave de API (`IGNIS_API_KEY`) quando configurada no ambiente."
    ),
    dependencies=[Depends(verify_ignis_api_key)],
    responses={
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
    },
)
async def ask_ignis(payload: AskIgnisRequest, http_request: Request) -> AskIgnisResponse:
    user_identifier = str(payload.user_id) if payload.user_id is not None else None
    client_ip = extract_client_ip(http_request)

    rate_limiter.check(client_ip=client_ip, user_id=user_identifier)

    logger.info(
        "Recebida requisição /ask-ignis | user_id: %s | ip: %s | question: %s",
        user_identifier,
        client_ip,
        payload.question,
    )

    try:
        service = get_ai_service()
        response = service.query(
            question=payload.question,
            user_id=user_identifier,
        )
        return response
    except Exception as exc:
        logger.error(
            "Falha ao processar requisição no Ignis: %s",
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="As chamas da forja vacilaram ao consultar os compêndios. Tente novamente em instantes.",
        ) from exc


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
