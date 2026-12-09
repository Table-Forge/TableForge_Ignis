import os
import secrets

from fastapi import Request, Security
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.core.exceptions import UnauthorizedError

bearer_scheme = HTTPBearer(
    auto_error=False,
    scheme_name="BearerAuth",
    description="Chave de serviço (`IGNIS_API_KEY`) enviada pelo TableForge_Backend no formato `Bearer <chave>`.",
)


def extract_client_ip(request: Request) -> str | None:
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
    bearer: HTTPAuthorizationCredentials | None = Security(bearer_scheme),
) -> None:
    expected_key = os.getenv("IGNIS_API_KEY", "").strip()
    if not expected_key:
        return

    provided_key = bearer.credentials.strip() if bearer and bearer.credentials else ""
    if not provided_key or not secrets.compare_digest(provided_key, expected_key):
        raise UnauthorizedError("Credencial de acesso ao Ignis ausente ou inválida.")
