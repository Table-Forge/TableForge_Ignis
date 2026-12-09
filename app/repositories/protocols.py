from typing import Protocol

from app.schemas.config import IgnisConfig
from app.schemas.ingestion import IngestCollectionStatus


class VectorRepositoryProtocol(Protocol):
    def is_connected(self) -> bool: ...

    def list_collections(self) -> list[IngestCollectionStatus]: ...

    def upsert_texts(
        self,
        collection_name: str,
        texts: list[str],
        metadatas: list[dict[str, str | int | float | bool]],
        ids: list[str],
    ) -> int: ...


class ConfigRepositoryProtocol(Protocol):
    async def refresh(self) -> None: ...

    def get(self) -> IgnisConfig: ...

    def update(self, config: IgnisConfig) -> IgnisConfig: ...
