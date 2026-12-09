from fastapi import APIRouter, Depends, status

from app.core.dependencies import ConfigServiceDep
from app.core.security import verify_ignis_api_key
from app.schemas.config import IgnisConfig, IgnisProviderCatalog

router = APIRouter(
    tags=["Ignis"],
    dependencies=[Depends(verify_ignis_api_key)],
)


@router.get(
    "/config",
    response_model=IgnisConfig,
    status_code=status.HTTP_200_OK,
    summary="Obter configurações e diretrizes do Ignis",
)
async def get_ignis_config(config_service: ConfigServiceDep) -> IgnisConfig:
    return await config_service.get_config()


@router.put(
    "/config",
    response_model=IgnisConfig,
    status_code=status.HTTP_200_OK,
    summary="Atualizar configurações e diretrizes do Ignis",
)
async def update_ignis_config(
    config: IgnisConfig,
    config_service: ConfigServiceDep,
) -> IgnisConfig:
    return await config_service.update_config(config)


@router.get(
    "/providers",
    response_model=list[IgnisProviderCatalog],
    status_code=status.HTTP_200_OK,
    summary="Catálogo de provedores e modelos disponíveis para a cadeia do Ignis",
)
async def get_ignis_providers(
    config_service: ConfigServiceDep,
) -> list[IgnisProviderCatalog]:
    return config_service.list_providers()
