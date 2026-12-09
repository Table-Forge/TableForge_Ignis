from fastapi import APIRouter, status

from app.core.dependencies import HealthServiceDep
from app.schemas.health import HealthResponse

router = APIRouter(tags=["Health"])


@router.get(
    "/health",
    response_model=HealthResponse,
    status_code=status.HTTP_200_OK,
    summary="Verificação de saúde do microsserviço",
    description=(
        "Retorna o estado operacional do serviço Ignis e a conectividade com o banco vetorial ChromaDB. "
        "Com `?wait=<segundos>` a resposta aguarda o fim da inicialização (máximo de 240 s), "
        "mantendo a instância com CPU alocada enquanto o índice é copiado."
    ),
)
async def health_check(
    health_service: HealthServiceDep,
    wait: float = 0.0,
) -> HealthResponse:
    return await health_service.check(wait_seconds=wait)
