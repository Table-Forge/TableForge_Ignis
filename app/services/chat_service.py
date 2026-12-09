import asyncio
from collections.abc import AsyncIterator
import json
import logging

import openai

from app.clients.protocols import AssistantEngineProtocol
from app.core.exceptions import (
    IgnisDomainError,
    InferenceTimeoutError,
    NoProviderConfiguredError,
    ProviderQuotaExhaustedError,
    build_error_payload,
)
from app.schemas.chat import AskIgnisRequest, AskIgnisResponse
from app.services.ai_service import NoProviderConfiguredError as LegacyNoProviderConfiguredError

logger = logging.getLogger("ignis.chat_service")

TIMEOUT_MESSAGE = "A forja demorou mais do que o esperado para responder. Tente novamente em instantes."
FAILURE_MESSAGE = "As chamas da forja vacilaram ao consultar os compêndios. Tente novamente em instantes."
QUOTA_EXHAUSTED_MESSAGE = (
    "O limite de consultas do Ignis acabou por agora: a cota do provedor de IA foi esgotada. "
    "Tente novamente mais tarde, quando a cota for renovada."
)


def _is_provider_rate_limit(exc: BaseException) -> bool:
    return isinstance(exc, openai.RateLimitError) or isinstance(exc.__cause__, openai.RateLimitError)


def _extract_fallback_events_payload(exc: BaseException) -> list[dict[str, object]]:
    events = getattr(exc, "fallback_events", None) or getattr(exc.__cause__, "fallback_events", None)
    if not events:
        return []
    return [item.model_dump() if hasattr(item, "model_dump") else item for item in events]


def format_sse(event_name: str, data: object) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


class ChatService:
    def __init__(
        self,
        engine: AssistantEngineProtocol,
        request_deadline_seconds: float,
    ) -> None:
        self._engine = engine
        self._request_deadline_seconds = request_deadline_seconds

    async def ask(
        self,
        payload: AskIgnisRequest,
        user_id: str | None,
        client_source: str,
    ) -> AskIgnisResponse:
        try:
            return await asyncio.wait_for(
                self._engine.aquery(
                    question=payload.question,
                    user_id=user_id,
                    client_source=client_source,
                    history=payload.history,
                    topic=payload.topic,
                    user_name=payload.user_name,
                ),
                timeout=self._request_deadline_seconds,
            )
        except TimeoutError as exc:
            logger.warning(
                "Consulta ao Ignis excedeu o prazo de %.0fs | user_id: %s | question: %s",
                self._request_deadline_seconds,
                user_id,
                payload.question,
            )
            raise InferenceTimeoutError(TIMEOUT_MESSAGE) from exc
        except LegacyNoProviderConfiguredError as exc:
            logger.warning("Consulta recusada: nenhum provedor de IA configurado.")
            raise NoProviderConfiguredError(str(exc)) from exc
        except Exception as exc:
            if _is_provider_rate_limit(exc):
                fallback_payload = _extract_fallback_events_payload(exc)
                logger.warning("Provedor de IA recusou a consulta por limite de uso: %s", exc)
                raise ProviderQuotaExhaustedError(
                    QUOTA_EXHAUSTED_MESSAGE,
                    fallback_events=fallback_payload,
                ) from exc
            logger.error("Falha ao processar requisição no Ignis: %s", exc, exc_info=True)
            raise IgnisDomainError(FAILURE_MESSAGE) from exc

    async def stream_ask(
        self,
        payload: AskIgnisRequest,
        user_id: str | None,
        client_source: str,
    ) -> AsyncIterator[str]:
        try:
            async with asyncio.timeout(self._request_deadline_seconds):
                async for event_name, data in self._engine.astream(
                    question=payload.question,
                    user_id=user_id,
                    client_source=client_source,
                    history=payload.history,
                    topic=payload.topic,
                    user_name=payload.user_name,
                ):
                    yield format_sse(event_name, data)
        except TimeoutError:
            logger.warning(
                "Streaming do Ignis excedeu o prazo de %.0fs | user_id: %s | question: %s",
                self._request_deadline_seconds,
                user_id,
                payload.question,
            )
            yield format_sse("error", build_error_payload(504, TIMEOUT_MESSAGE, "GatewayTimeout"))
        except LegacyNoProviderConfiguredError as exc:
            logger.warning("Streaming recusado: nenhum provedor de IA configurado.")
            yield format_sse("error", build_error_payload(503, str(exc), "ServiceUnavailable"))
        except Exception as exc:
            if _is_provider_rate_limit(exc):
                fallback_payload = _extract_fallback_events_payload(exc)
                logger.warning("Provedor de IA recusou o streaming por limite de uso: %s", exc)
                err_body = build_error_payload(503, QUOTA_EXHAUSTED_MESSAGE, "ServiceUnavailable")
                if fallback_payload:
                    err_body["fallback_events"] = fallback_payload
                yield format_sse("error", err_body)
                return
            logger.error("Falha no streaming do Ignis: %s", exc, exc_info=True)
            yield format_sse("error", build_error_payload(500, FAILURE_MESSAGE, "InternalError"))
