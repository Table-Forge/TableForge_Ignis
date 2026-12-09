import asyncio

from app.core.exceptions import InvalidDocumentError
from app.repositories.protocols import ConfigRepositoryProtocol
from app.schemas.config import IgnisConfig, IgnisProviderCatalog
from app.services.provider_catalog import PROVIDER_CATALOG


class ConfigService:
    def __init__(self, repository: ConfigRepositoryProtocol) -> None:
        self._repository = repository

    async def get_config(self) -> IgnisConfig:
        await self._repository.refresh()
        return self._repository.get()

    async def update_config(self, config: IgnisConfig) -> IgnisConfig:
        await self._repository.refresh()
        try:
            return await asyncio.to_thread(self._repository.update, config)
        except ValueError as exc:
            raise InvalidDocumentError(str(exc)) from exc

    def list_providers(self) -> list[IgnisProviderCatalog]:
        return [IgnisProviderCatalog(**entry) for entry in PROVIDER_CATALOG]
