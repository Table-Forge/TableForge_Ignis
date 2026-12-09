import hashlib

from app.core.exceptions import InvalidDocumentError
from app.repositories.protocols import VectorRepositoryProtocol
from app.schemas.ingestion import (
    IngestCollectionStatus,
    IngestTextRequest,
    IngestTextResponse,
)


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

    chunks: list[str] = []
    start = 0
    step = chunk_size - overlap
    while start < len(normalized):
        chunk = normalized[start : start + chunk_size].strip()
        if chunk:
            chunks.append(chunk)
        start += step
    return chunks


class IngestionService:
    def __init__(self, vector_repository: VectorRepositoryProtocol) -> None:
        self._vector_repository = vector_repository

    def list_collections(self) -> list[IngestCollectionStatus]:
        return self._vector_repository.list_collections()

    def ingest_text(self, payload: IngestTextRequest) -> IngestTextResponse:
        chunks = split_text_into_chunks(payload.content)
        if not chunks:
            raise InvalidDocumentError("Conteúdo textual vazio para indexação.")

        ids: list[str] = []
        metadatas: list[dict[str, str | int | float | bool]] = []
        for index, chunk in enumerate(chunks):
            digest = hashlib.sha256(f"{payload.source}:{index}:{chunk}".encode("utf-8")).hexdigest()[:24]
            ids.append(digest)
            metadata: dict[str, str | int | float | bool] = {
                "source": payload.source,
                "chunk_index": index,
            }
            if payload.system:
                metadata["system"] = payload.system
            metadatas.append(metadata)

        indexed = self._vector_repository.upsert_texts(
            collection_name=payload.collection_name,
            texts=chunks,
            metadatas=metadatas,
            ids=ids,
        )
        return IngestTextResponse(
            source=payload.source,
            collection_name=payload.collection_name,
            chunks_indexed=indexed,
        )
