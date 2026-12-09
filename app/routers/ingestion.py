from fastapi import APIRouter, Depends, status

from app.core.dependencies import IngestionServiceDep
from app.core.security import verify_ignis_api_key
from app.schemas.ingestion import (
    IngestCollectionStatus,
    IngestTextRequest,
    IngestTextResponse,
)

router = APIRouter(
    prefix="/ingestion",
    tags=["Ingestion"],
    dependencies=[Depends(verify_ignis_api_key)],
)


@router.get(
    "/collections",
    response_model=list[IngestCollectionStatus],
    status_code=status.HTTP_200_OK,
    summary="Listar coleções indexadas no ChromaDB",
)
async def list_collections(
    ingestion_service: IngestionServiceDep,
) -> list[IngestCollectionStatus]:
    return ingestion_service.list_collections()


@router.post(
    "/documents",
    response_model=IngestTextResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Indexar conteúdo textual no ChromaDB",
)
async def ingest_text(
    payload: IngestTextRequest,
    ingestion_service: IngestionServiceDep,
) -> IngestTextResponse:
    return ingestion_service.ingest_text(payload)
