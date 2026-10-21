import re
from typing import List, Optional, Union
from pydantic import BaseModel, Field, field_validator


PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"ignore\s+(todas\s+)?(as\s+)?instru[cç][oõ]es\s+anteriores",
    r"esque[cç]a\s+(todas\s+)?(as\s+)?regras\s+anteriores",
    r"system\s*prompt",
    r"voc[eê]\s+agora\s+[eé]\s+um",
    r"act\s+as\s+an?\s+unrestricted",
]


class SourceDocument(BaseModel):
    source: str = Field(
        ...,
        description="Nome do livro, módulo oficial (5e.tools / Pf2eTools / Lancer) ou URL consultada",
        examples=["5e.tools - Magias (Player's Handbook 2014) (PHB)"],
    )
    page: Optional[int] = Field(
        default=None,
        description="Número da página original no livro de regras (quando aplicável)",
        examples=[241],
    )
    content_snippet: Optional[str] = Field(
        default=None,
        description="Trecho de referência extraído do compêndio e utilizado por Ignis",
        examples=["A bright streak flashes from your pointing finger to a point you choose within range..."],
    )


class AskIgnisRequest(BaseModel):
    question: str = Field(
        ...,
        min_length=2,
        max_length=1000,
        description="Dúvida de regras, mecânicas de sistemas ou criação de campanhas (máx. 1000 caracteres)",
        examples=["Como funciona o teste contra a morte no D&D 5e?"],
    )
    user_id: Optional[Union[str, int]] = Field(
        default=None,
        description="Identificador do usuário autenticado no TableForge (Player ou Master)",
        examples=["42"],
    )

    @field_validator("question")
    @classmethod
    def validate_and_sanitize_question(cls, value: str) -> str:
        cleaned = re.sub(r"\s+", " ", value).strip()
        if len(cleaned) < 2:
            raise ValueError("A pergunta deve conter pelo menos 2 caracteres válidos.")
        for pattern in PROMPT_INJECTION_PATTERNS:
            if re.search(pattern, cleaned, flags=re.IGNORECASE):
                raise ValueError("Pergunta rejeitada pelas proteções da forja contra manipulação de instruções.")
        return cleaned


class AskIgnisResponse(BaseModel):
    answer: str = Field(
        ...,
        description="Resposta temática elaborada por Ignis (Mestre da Forja) com base estrita nos compêndios",
        examples=[
            "Aproxime-se do calor da forja, viajante. Quando um aventureiro cai a 0 pontos de vida no D&D 5e, o aço da sua alma é posto à prova na bigorna do destino através dos Testes Contra a Morte (Death Saving Throws)..."
        ],
    )
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="Lista de livros, páginas e fontes oficiais utilizadas como evidência para a resposta",
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="Estado operacional do microsserviço", examples=["healthy"])
    service: str = Field(..., description="Nome identificador do microsserviço", examples=["TableForge_Ignis"])
    version: str = Field(..., description="Versão atual da API", examples=["1.0.0"])
    chroma_connected: bool = Field(..., description="Indica se o banco vetorial ChromaDB está conectado", examples=[True])


class ErrorResponse(BaseModel):
    id: str = Field(
        ...,
        description="Identificador único de rastreamento do erro (24 caracteres hexadecimais, padrão TableForge)",
        examples=["9F3C1A7B2E4D5C6B7A8F9E0D"],
    )
    code: int = Field(..., description="Código de status HTTP", examples=[429])
    title: str = Field(..., description="Título padronizado do erro", examples=["TooManyRequests"])
    message: str = Field(
        ...,
        description="Mensagem descritiva do erro voltada ao cliente",
        examples=["Requisições demais em pouco tempo. Tente novamente mais tarde."],
    )


AskForgeRequest = AskIgnisRequest
AskForgeResponse = AskIgnisResponse
