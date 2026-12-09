from fastapi import Request, status
from fastapi.responses import JSONResponse, Response
from starlette.middleware.base import BaseHTTPMiddleware, RequestResponseEndpoint

from app.core.exceptions import build_error_payload

SCANNER_BLOCKED_PREFIXES: tuple[str, ...] = (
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


class ScannerBlockMiddleware(BaseHTTPMiddleware):
    async def dispatch(
        self,
        request: Request,
        call_next: RequestResponseEndpoint,
    ) -> Response:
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
