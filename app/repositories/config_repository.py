from app.clients.protocols import AssistantEngineProtocol
from app.schemas.config import IgnisConfig


class ConfigRepository:
    def __init__(self, engine: AssistantEngineProtocol) -> None:
        self._engine = engine

    async def refresh(self) -> None:
        await self._engine.arefresh_config()

    def get(self) -> IgnisConfig:
        return self._engine.get_config()

    def update(self, config: IgnisConfig) -> IgnisConfig:
        return self._engine.update_config(config)
