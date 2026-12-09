from collections.abc import AsyncIterator
from pathlib import Path
from typing import Protocol

from app.schemas.chat import AskIgnisResponse, ChatTurn, IgnisTopic
from app.schemas.config import IgnisConfig


class AssistantEngineProtocol(Protocol):
    chroma_dir: Path
    vector_store: object | None

    async def arefresh_config(self) -> None: ...

    def get_config(self) -> IgnisConfig: ...

    def update_config(self, config: IgnisConfig) -> IgnisConfig: ...

    async def aquery(
        self,
        question: str,
        user_id: str | None = None,
        client_source: str = "app",
        history: list[ChatTurn] | None = None,
        topic: IgnisTopic | None = None,
        user_name: str | None = None,
    ) -> AskIgnisResponse: ...

    def astream(
        self,
        question: str,
        user_id: str | None = None,
        client_source: str = "app",
        history: list[ChatTurn] | None = None,
        topic: IgnisTopic | None = None,
        user_name: str | None = None,
    ) -> AsyncIterator[tuple[str, object]]: ...


class BucketSyncClientProtocol(Protocol):
    def sync(self, mount_dir: Path, target_dir: Path) -> None: ...
