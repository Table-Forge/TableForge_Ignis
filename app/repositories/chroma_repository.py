from pathlib import Path
from typing import Callable

import chromadb

from app.core.exceptions import VectorStoreUnavailableError
from app.schemas.ingestion import IngestCollectionStatus


class ChromaVectorRepository:
    def __init__(
        self,
        chroma_dir: Path,
        embedding_fn: Callable[[list[str]], list[list[float]]] | None = None,
    ) -> None:
        self._chroma_dir = chroma_dir
        self._embedding_fn = embedding_fn
        self._client: chromadb.ClientAPI | None = None

    def _get_client(self) -> chromadb.ClientAPI:
        if self._client is None:
            try:
                self._chroma_dir.mkdir(parents=True, exist_ok=True)
                self._client = chromadb.PersistentClient(path=str(self._chroma_dir))
            except Exception as exc:
                raise VectorStoreUnavailableError("Banco vetorial ChromaDB indisponível.") from exc
        return self._client

    def is_connected(self) -> bool:
        try:
            client = self._get_client()
            client.heartbeat()
            return True
        except Exception:
            return False

    def list_collections(self) -> list[IngestCollectionStatus]:
        client = self._get_client()
        collections = client.list_collections()
        return [
            IngestCollectionStatus(
                collection_name=collection.name,
                document_count=collection.count(),
            )
            for collection in collections
        ]

    def upsert_texts(
        self,
        collection_name: str,
        texts: list[str],
        metadatas: list[dict[str, str | int | float | bool]],
        ids: list[str],
    ) -> int:
        if not texts:
            return 0
        client = self._get_client()
        collection = client.get_or_create_collection(name=collection_name)
        if self._embedding_fn is not None:
            embeddings = self._embedding_fn(texts)
            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
                embeddings=embeddings,
            )
        else:
            collection.upsert(
                ids=ids,
                documents=texts,
                metadatas=metadatas,
            )
        return len(texts)
