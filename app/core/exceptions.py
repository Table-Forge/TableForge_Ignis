import logging
import secrets

from fastapi import FastAPI, Request, status
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

logger = logging.getLogger("ignis.exceptions")

STATUS_TITLES: dict[int, str] = {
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


class IgnisDomainError(Exception):
    status_code: int = status.HTTP_500_INTERNAL_SERVER_ERROR
    title: str = "InternalError"

    def __init__(self, message: str) -> None:
        super().__init__(message)
        self.message = message


class UnauthorizedError(IgnisDomainError):
    status_code = status.HTTP_401_UNAUTHORIZED
    title = "Unauthorized"


class InvalidDocumentError(IgnisDomainError):
    status_code = status.HTTP_400_BAD_REQUEST
    title = "BadRequest"


class RateLimitExceededError(IgnisDomainError):
    status_code = status.HTTP_429_TOO_MANY_REQUESTS
    title = "TooManyRequests"

    def __init__(self, retry_after_seconds: int, message: str) -> None:
        super().__init__(message)
        self.retry_after_seconds = max(1, retry_after_seconds)


class ServiceWarmingUpError(IgnisDomainError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "ServiceUnavailable"


class NoProviderConfiguredError(IgnisDomainError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "ServiceUnavailable"


class VectorStoreUnavailableError(IgnisDomainError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "ServiceUnavailable"


class ProviderQuotaExhaustedError(IgnisDomainError):
    status_code = status.HTTP_503_SERVICE_UNAVAILABLE
    title = "ServiceUnavailable"

    def __init__(
        self,
        message: str,
        fallback_events: list[dict[str, object]] | None = None,
    ) -> None:
        super().__init__(message)
        self.fallback_events = fallback_events or []


class InferenceTimeoutError(IgnisDomainError):
    status_code = status.HTTP_504_GATEWAY_TIMEOUT
    title = "GatewayTimeout"


def generate_error_id() -> str:
    return secrets.token_hex(12).upper()


def build_error_payload(
    code: int,
    message: str,
    title: str | None = None,
) -> dict[str, object]:
    resolved_title = title or STATUS_TITLES.get(code, "Error")
    return {
        "id": generate_error_id(),
        "code": code,
        "title": resolved_title,
        "message": message,
    }


def register_exception_handlers(app: FastAPI) -> None:
    @app.exception_handler(RateLimitExceededError)
    async def rate_limit_exception_handler(
        request: Request,
        exc: RateLimitExceededError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            headers={"Retry-After": str(exc.retry_after_seconds)},
            content=build_error_payload(
                code=exc.status_code,
                title=exc.title,
                message=exc.message,
            ),
        )

    @app.exception_handler(ProviderQuotaExhaustedError)
    async def quota_exhausted_exception_handler(
        request: Request,
        exc: ProviderQuotaExhaustedError,
    ) -> JSONResponse:
        body = build_error_payload(
            code=exc.status_code,
            title=exc.title,
            message=exc.message,
        )
        if exc.fallback_events:
            body["fallback_events"] = exc.fallback_events
        return JSONResponse(status_code=exc.status_code, content=body)

    @app.exception_handler(IgnisDomainError)
    async def domain_exception_handler(
        request: Request,
        exc: IgnisDomainError,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=exc.status_code,
                title=exc.title,
                message=exc.message,
            ),
        )

    @app.exception_handler(RequestValidationError)
    async def validation_exception_handler(
        request: Request,
        exc: RequestValidationError,
    ) -> JSONResponse:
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
    async def http_exception_handler(
        request: Request,
        exc: StarletteHTTPException,
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content=build_error_payload(
                code=exc.status_code,
                message=str(exc.detail),
            ),
        )

    @app.exception_handler(Exception)
    async def unhandled_exception_handler(
        request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.error("Erro não tratado na API do Ignis: %s", exc, exc_info=True)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content=build_error_payload(
                code=status.HTTP_500_INTERNAL_SERVER_ERROR,
                title="InternalError",
                message="Erro interno inesperado no serviço Ignis.",
            ),
        )
