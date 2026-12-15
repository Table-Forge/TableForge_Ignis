from typing import Callable

from app.core.exceptions import InvalidDocumentError
from app.repositories.protocols import VectorRepositoryProtocol
from app.schemas.ingestion import (
    IngestCollectionStatus,
    IngestTextRequest,
    IngestTextResponse,
)
from app.services.chunking import build_hierarchical_chunks, split_semantic_units


def split_text_into_chunks(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> list[str]:
    normalized = text.strip()
    if not normalized:
        return []
    if chunk_size <= overlap:
        raise InvalidDocumentError("Tamanho do chunk deve ser maior que o overlap.")
    return split_semantic_units(normalized, chunk_size=chunk_size, overlap=overlap)


class IngestionService:
    def __init__(
        self,
        vector_repository: VectorRepositoryProtocol,
        on_ingested: Callable[[], None] | None = None,
    ) -> None:
        self._vector_repository = vector_repository
        self._on_ingested = on_ingested

    def list_collections(self) -> list[IngestCollectionStatus]:
        return self._vector_repository.list_collections()

    def ingest_text(self, payload: IngestTextRequest) -> IngestTextResponse:
        hierarchical_chunks = build_hierarchical_chunks(
            source=payload.source,
            text=payload.content,
            parent_size=1800,
            parent_overlap=200,
            child_size=480,
            child_overlap=80,
        )
        if not hierarchical_chunks:
            raise InvalidDocumentError("Conteúdo textual vazio para indexação.")

        ids: list[str] = []
        texts: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        for item in hierarchical_chunks:
            ids.append(item.child_id)
            texts.append(item.child_text)
            metadata: dict[str, str | int | float | bool] = {
                "source": payload.source,
                "chunk_index": item.child_index,
                "parent_id": item.parent_id,
                "parent_index": item.parent_index,
                "parent_text": item.parent_text,
            }
            if item.section_title:
                metadata["section_title"] = item.section_title
            if payload.system:
                metadata["system"] = payload.system
            metadatas.append(metadata)

        indexed = self._vector_repository.upsert_texts(
            collection_name=payload.collection_name,
            texts=texts,
            metadatas=metadatas,
            ids=ids,
        )
        if self._on_ingested is not None:
            self._on_ingested()
        return IngestTextResponse(
            source=payload.source,
            collection_name=payload.collection_name,
            chunks_indexed=indexed,
        )
