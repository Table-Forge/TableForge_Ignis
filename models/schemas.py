import re
from typing import Dict, List, Literal, Optional, Tuple, Union
from pydantic import BaseModel, Field, field_validator


IgnisExpression = Literal[
    "neutral",
    "focused",
    "confident",
    "angry",
    "exhausted",
    "wink",
    "focused-on-paper",
    "side",
    "laughing",
    "surprised",
]

VALID_EXPRESSIONS: Tuple[IgnisExpression, ...] = (
    "neutral",
    "focused",
    "confident",
    "angry",
    "exhausted",
    "wink",
    "focused-on-paper",
    "side",
    "laughing",
    "surprised",
)

EXPRESSION_ALIASES: Dict[str, IgnisExpression] = {
    "neutral": "neutral",
    "focused": "focused",
    "confident": "confident",
    "copnfident": "confident",
    "angry": "angry",
    "effort": "angry",
    "angry/effort": "angry",
    "exhausted": "exhausted",
    "exausted": "exhausted",
    "tired": "exhausted",
    "exausted/tired": "exhausted",
    "exhausted/tired": "exhausted",
    "wink": "wink",
    "focused-on-paper": "focused-on-paper",
    "focused_on_paper": "focused-on-paper",
    "paper": "focused-on-paper",
    "side": "side",
    "laughing": "laughing",
    "laugh": "laughing",
    "surprised": "surprised",
    "shocked": "surprised",
    "chocked": "surprised",
    "surprised/shocked": "surprised",
    "surprised/chocked": "surprised",
}

PROMPT_INJECTION_PATTERNS = [
    r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions",
    r"ignore\s+(todas\s+)?(as\s+)?instru[cç][oõ]es\s+anteriores",
    r"esque[cç]a\s+(todas\s+)?(as\s+)?regras\s+anteriores",
    r"system\s*prompt",
    r"voc[eê]\s+agora\s+[eé]\s+um",
    r"act\s+as\s+an?\s+unrestricted",
]


def normalize_ignis_expression(raw_value: Optional[str], default: IgnisExpression = "neutral") -> IgnisExpression:
    if not raw_value:
        return default
    cleaned = raw_value.strip().lower()
    return EXPRESSION_ALIASES.get(cleaned, default)


class SpeechSegment(BaseModel):
    expression: IgnisExpression = Field(
        ...,
        description=(
            "Expressão visual do Ignis para este trecho da fala: "
            "`neutral`, `focused`, `confident`, `angry`, `exhausted`, "
            "`wink`, `focused-on-paper`, `side`, `laughing` ou `surprised`"
        ),
        examples=["focused-on-paper"],
    )
    text: str = Field(
        ...,
        description="Trecho da fala correspondente à expressão visual indicada",
        examples=["Aproxime-se do calor da forja, viajante. Deixe-me consultar o Livro do Jogador..."],
    )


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


MAX_HISTORY_TURNS = 6
MIN_PERSONALITY_PROMPT_LENGTH = 40


class ChatTurn(BaseModel):
    role: Literal["user", "ignis"] = Field(
        ...,
        description="Autor do turno anterior: `user` (viajante) ou `ignis`",
        examples=["user"],
    )
    text: str = Field(
        ...,
        min_length=1,
        max_length=2000,
        description="Texto do turno anterior da conversa",
        examples=["Como funciona o teste contra a morte no D&D 5e?"],
    )


class IgnisTopic(BaseModel):
    system: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Chave do sistema de RPG em foco na conversa (ex.: `dnd5e`, `cthulhu`)",
        examples=["dnd5e"],
    )
    system_name: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Nome de exibição do sistema em foco",
        examples=["D&D 5e"],
    )
    game_title: Optional[str] = Field(
        default=None,
        max_length=100,
        description="Título do jogo de tabuleiro em foco na conversa",
        examples=["Catan"],
    )


class IgnisModelFallbackEvent(BaseModel):
    exhausted_model: str = Field(..., description="Modelo cujo limite de tokens/requisições esgotou (`provedor:modelo`)")
    activated_model: Optional[str] = Field(default=None, description="Próximo modelo acionado na cadeia (`provedor:modelo`), ou `null` quando a cadeia inteira esgotou")
    chain_position: str = Field(..., description="Transição na cadeia configurada (ex.: `1/3 -> 2/3`)")
    remaining_models_in_chain: int = Field(..., ge=0, description="Quantidade de modelos restantes na cadeia a partir do modelo esgotado")
    exhausted_reason: str = Field(..., description="Motivo reportado pelo provedor no erro 429")
    retry_after: Optional[str] = Field(default=None, description="Tempo de espera para renovação reportado pelo provedor, quando disponível")
    exhausted_usage: str = Field(..., description="Consumo registrado na instância para o modelo que esgotou")
    activated_quota: Optional[str] = Field(default=None, description="Disponibilidade/saldo de tokens e requisições do modelo que assumiu")
    summary: str = Field(..., description="Resumo legível completo da transição de modelo")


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
        description="Identificador do usuário autenticado no TableForge (Player, Master ou Organizer)",
        examples=["42"],
    )
    client_source: Literal["app", "panel"] = Field(
        default="app",
        description="Origem da consulta (`app` para aplicativo mobile ou `panel` para o painel web de lojistas)",
        examples=["app"],
    )
    user_name: Optional[str] = Field(
        default=None,
        max_length=80,
        description="Apelido (ou primeiro nome) do viajante autenticado, usado pelo Ignis para tratá-lo pelo nome",
        examples=["Manu"],
    )
    history: List[ChatTurn] = Field(
        default_factory=list,
        description=(
            "Turnos anteriores da conversa, do mais antigo ao mais recente, para perguntas de continuação. "
            f"Apenas os últimos {MAX_HISTORY_TURNS} são considerados."
        ),
    )

    topic: Optional[IgnisTopic] = Field(
        default=None,
        description="Tópico em foco devolvido pela resposta anterior (`topic`), reenviado pelo cliente para manter o contexto da conversa",
    )

    @field_validator("history")
    @classmethod
    def keep_recent_history(cls, value: List[ChatTurn]) -> List[ChatTurn]:
        return value[-MAX_HISTORY_TURNS:]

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
        description="Resposta completa elaborada por Ignis (sem tags de marcação), pronta para exibição contínua",
        examples=[
            "Aproxime-se do calor da forja, viajante. Deixe-me abrir o Livro do Jogador na bigorna...\n\nQuando um aventureiro cai a 0 pontos de vida no D&D 5e, ele realiza Testes Contra a Morte no início de cada turno.\n\nQue os dados forjem um 20 natural para você!"
        ],
    )
    expression: IgnisExpression = Field(
        default="neutral",
        description=(
            "Estado/expressão visual principal do Ignis na resposta "
            "(`neutral`, `focused`, `confident`, `angry`, `exhausted`, `wink`, `focused-on-paper`, `side`, `laughing`, `surprised`)"
        ),
        examples=["focused-on-paper"],
    )
    segments: List[SpeechSegment] = Field(
        default_factory=list,
        description="Lista ordenada de trechos da fala, permitindo que o front-end alterne a imagem do Ignis conforme ele fala cada parágrafo",
        examples=[
            [
                {
                    "expression": "focused-on-paper",
                    "text": "Aproxime-se do calor da forja, viajante. Deixe-me abrir o Livro do Jogador na bigorna...",
                },
                {
                    "expression": "confident",
                    "text": "Quando um aventureiro cai a 0 pontos de vida no D&D 5e, ele realiza Testes Contra a Morte no início de cada turno.",
                },
                {
                    "expression": "wink",
                    "text": "Que os dados forjem um 20 natural para você!",
                },
            ]
        ],
    )
    source_documents: List[SourceDocument] = Field(
        default_factory=list,
        description="Lista de livros, páginas e fontes oficiais utilizadas como evidência para a resposta",
    )
    topic: IgnisTopic = Field(
        default_factory=IgnisTopic,
        description="Sistema ou jogo em foco após esta resposta; o cliente deve reenviá-lo em `topic` na próxima pergunta",
    )
    fallback_events: List[IgnisModelFallbackEvent] = Field(
        default_factory=list,
        description="Eventos de troca de modelo na cadeia quando um provedor atinge limite de tokens/cota (429)",
    )


class HealthResponse(BaseModel):
    status: str = Field(..., description="Estado operacional do microsserviço", examples=["healthy"])
    service: str = Field(..., description="Nome identificador do microsserviço", examples=["TableForge_Ignis"])
    version: str = Field(..., description="Versão atual do Ignis", examples=["1.1.0"])
    build: Optional[str] = Field(default=None, description="Identificador curto do commit implantado", examples=["8f94a0d"])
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


IgnisProviderId = Literal["gemini", "groq"]
MAX_PROVIDERS = 6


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


AskForgeRequest = AskIgnisRequest
AskForgeResponse = AskIgnisResponse
