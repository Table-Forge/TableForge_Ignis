from collections.abc import AsyncIterator
import logging
from typing import Annotated

from fastapi import APIRouter, Depends, Header, Request, status
from fastapi.responses import StreamingResponse

from app.core.config import get_settings
from app.core.dependencies import ChatServiceDep, RateLimiterDep
from app.core.security import extract_client_ip, verify_ignis_api_key
from app.schemas.chat import AskIgnisRequest, AskIgnisResponse
from app.schemas.common import ErrorResponse

logger = logging.getLogger("ignis.routers.chat")

SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
}

ASK_IGNIS_ERROR_RESPONSES: dict[int | str, dict[str, object]] = {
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
        "description": f"A consulta excedeu o prazo máximo de processamento (`REQUEST_DEADLINE_SECONDS`, padrão {get_settings().request_deadline_seconds:.0f}s).",
    },
}

router = APIRouter(
    tags=["Ignis"],
    dependencies=[Depends(verify_ignis_api_key)],
)


def resolve_client_source(
    payload: AskIgnisRequest,
    x_client_source: str | None,
    origin: str | None,
    referer: str | None,
) -> str:
    if payload.client_source == "panel":
        return "panel"
    if (x_client_source or "").strip().lower() == "panel":
        return "panel"
    combined_origin = (origin or referer or "").lower()
    if "painel" in combined_origin or "panel" in combined_origin:
        return "panel"
    return "app"


def _admit_request(
    payload: AskIgnisRequest,
    http_request: Request,
    rate_limiter: RateLimiterDep,
    route: str,
    x_client_source: str | None,
    origin: str | None,
    referer: str | None,
) -> tuple[str | None, str]:
    user_identifier = str(payload.user_id) if payload.user_id is not None else None
    client_ip = extract_client_ip(http_request)
    client_source = resolve_client_source(payload, x_client_source, origin, referer)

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


@router.post(
    "/ask-ignis",
    response_model=AskIgnisResponse,
    status_code=status.HTTP_200_OK,
    summary="Consulta ao Mestre da Forja (Ignis)",
    description=(
        "Envia uma dúvida de regras mecânicas ou criação de campanha para o Mestre da Forja (Ignis). "
        "Retorna a resposta limpa (`answer`), a expressão visual principal (`expression`), os trechos "
        "com mudança dinâmica de expressão por parágrafo (`segments`) e as fontes consultadas (`source_documents`). "
        "Requer chave de API (`IGNIS_API_KEY`) quando configurada no ambiente."
    ),
    responses=ASK_IGNIS_ERROR_RESPONSES,
)
async def ask_ignis(
    payload: AskIgnisRequest,
    http_request: Request,
    chat_service: ChatServiceDep,
    rate_limiter: RateLimiterDep,
    x_client_source: Annotated[str | None, Header()] = None,
    origin: Annotated[str | None, Header()] = None,
    referer: Annotated[str | None, Header()] = None,
) -> AskIgnisResponse:
    user_identifier, client_source = _admit_request(
        payload,
        http_request,
        rate_limiter,
        "/ask-ignis",
        x_client_source,
        origin,
        referer,
    )
    return await chat_service.ask(
        payload=payload,
        user_id=user_identifier,
        client_source=client_source,
    )


@router.post(
    "/ask-ignis/stream",
    status_code=status.HTTP_200_OK,
    summary="Consulta ao Mestre da Forja (Ignis) com streaming (SSE)",
    description=(
        "Mesma consulta de `/ask-ignis`, mas a resposta chega como Server-Sent Events (`text/event-stream`). "
        "Eventos emitidos, na ordem: `sources` (lista de `source_documents`), depois uma sequência de "
        "`expression` (troca da expressão visual) e `delta` (trecho de texto com a expressão vigente), e por fim "
        "`done` com o payload completo de `AskIgnisResponse`. Em falha, um evento `error` carrega o `ErrorResponse`."
    ),
    responses={
        status.HTTP_200_OK: {
            "content": {"text/event-stream": {"schema": {"type": "string"}}},
            "description": "Fluxo SSE com os eventos `sources`, `expression`, `delta`, `done` e `error`.",
        },
        **{
            code: spec
            for code, spec in ASK_IGNIS_ERROR_RESPONSES.items()
            if code != status.HTTP_504_GATEWAY_TIMEOUT
        },
    },
)
async def ask_ignis_stream(
    payload: AskIgnisRequest,
    http_request: Request,
    chat_service: ChatServiceDep,
    rate_limiter: RateLimiterDep,
    x_client_source: Annotated[str | None, Header()] = None,
    origin: Annotated[str | None, Header()] = None,
    referer: Annotated[str | None, Header()] = None,
) -> StreamingResponse:
    user_identifier, client_source = _admit_request(
        payload,
        http_request,
        rate_limiter,
        "/ask-ignis/stream",
        x_client_source,
        origin,
        referer,
    )

    async def event_source() -> AsyncIterator[str]:
        async for chunk in chat_service.stream_ask(
            payload=payload,
            user_id=user_identifier,
            client_source=client_source,
        ):
            yield chunk

    return StreamingResponse(
        event_source(),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )
