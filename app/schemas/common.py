from pydantic import BaseModel, Field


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
