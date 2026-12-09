from typing import Dict, List, Literal, Optional

from pydantic import BaseModel, Field, field_validator

IgnisProviderId = Literal["gemini", "groq"]
MAX_PROVIDERS = 6
MIN_PERSONALITY_PROMPT_LENGTH = 40


class IgnisProviderEntry(BaseModel):
    id: str = Field(..., min_length=1, max_length=64, description="Identificador estável da entrada (gerado pelo Painel)")
    provider: IgnisProviderId = Field(..., description="Provedor da chave e do modelo")
    model: str = Field(..., min_length=1, max_length=120, description="Identificador do modelo no provedor")
    fallback_model: Optional[str] = Field(default=None, max_length=120, description="Modelo de contingência para este provedor")
    api_key: Optional[str] = Field(
        default=None,
        exclude=True,
        max_length=512,
        description="Chave de API; só na escrita. Vazia mantém a chave já gravada para o mesmo id.",
    )
    has_api_key: bool = Field(default=False, description="Indica que há chave gravada para a entrada")
    api_key_hint: str = Field(default="", description="Últimos caracteres da chave gravada")


class IgnisProviderModel(BaseModel):
    id: str
    name: str


class IgnisProviderCatalog(BaseModel):
    provider: IgnisProviderId
    name: str
    models: List[IgnisProviderModel]


class IgnisConfig(BaseModel):
    personality_prompt: str = Field(
        ...,
        description="Template de prompt do Ignis com diretrizes de comportamento e persona",
    )
    temperature: float = Field(
        default=0.2,
        ge=0.0,
        le=1.0,
        description="Temperatura do modelo de linguagem",
    )
    model: str = Field(
        default="gemini-2.5-flash",
        description="Identificador do modelo de linguagem ativo",
    )
    enable_web_search: bool = Field(
        default=True,
        description="Habilita busca na web complementar",
    )
    expression_images: Dict[str, str] = Field(
        default_factory=dict,
        description="Mapeamento de expressões para URLs de imagens",
    )
    providers: List[IgnisProviderEntry] = Field(
        default_factory=list,
        max_length=MAX_PROVIDERS,
        description="Cadeia ordenada de provedores: o primeiro é o principal, os demais entram quando o anterior esgota a cota",
    )

    @field_validator("providers")
    @classmethod
    def validate_unique_provider_ids(cls, value: List[IgnisProviderEntry]) -> List[IgnisProviderEntry]:
        ids = [entry.id for entry in value]
        if len(ids) != len(set(ids)):
            raise ValueError("Cada provedor da cadeia precisa de um id único.")
        return value

    @field_validator("personality_prompt")
    @classmethod
    def validate_personality_prompt(cls, value: str) -> str:
        cleaned = value.strip()
        if len(cleaned) < MIN_PERSONALITY_PROMPT_LENGTH:
            raise ValueError(
                f"A personalidade do Ignis precisa de pelo menos {MIN_PERSONALITY_PROMPT_LENGTH} caracteres."
            )
        return cleaned
