from typing import List, Optional, Union
from pydantic import BaseModel, Field


class SourceDocument(BaseModel):
    source: str = Field(..., description="Caminho ou nome do documento de origem")
    page: Optional[int] = Field(default=None, description="Número da página do documento (quando aplicável)")
    content_snippet: Optional[str] = Field(
        default=None, description="Trecho relevante do texto utilizado no contexto"
    )


class AskIgnisRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        description="Dúvida de regras, mecânicas ou suporte à criação de campanhas",
        examples=["Como funciona o teste de morte no D&D 5e?", "Como funcionam os testes de Sanidade em Call of Cthulhu?"],
    )
    user_id: Optional[Union[str, int]] = Field(
        default=None,
        description="Identificador único do usuário no TableForge (Player ou Master)",
        examples=["42", "usr_102938"],
    )


class AskIgnisResponse(BaseModel):
    answer: str = Field(
        ...,
        description="Resposta temática elaborada por Ignis com base estrita no contexto dos compêndios",
    )
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="Lista de documentos e trechos utilizados como evidência para a resposta",
    )


AskForgeRequest = AskIgnisRequest
AskForgeResponse = AskIgnisResponse
