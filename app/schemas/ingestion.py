from pydantic import BaseModel, Field


class IngestCollectionStatus(BaseModel):
    collection_name: str = Field(..., description="Nome da coleção no ChromaDB")
    document_count: int = Field(..., ge=0, description="Quantidade de chunks indexados na coleção")


class IngestTextRequest(BaseModel):
    source: str = Field(..., min_length=1, max_length=200, description="Identificador da fonte ou livro")
    content: str = Field(..., min_length=10, description="Conteúdo textual para chunking e indexação")
    system: str | None = Field(default=None, max_length=50, description="Chave do sistema de RPG associado")
    collection_name: str = Field(default="tableforge_rules", min_length=1, max_length=100)


class IngestTextResponse(BaseModel):
    source: str
    collection_name: str
    chunks_indexed: int = Field(..., ge=0)
