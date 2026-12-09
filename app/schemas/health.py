from typing import Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str = Field(..., description="Estado operacional do microsserviço", examples=["healthy"])
    service: str = Field(..., description="Nome identificador do microsserviço", examples=["TableForge_Ignis"])
    version: str = Field(..., description="Versão atual do Ignis", examples=["1.1.0"])
    build: Optional[str] = Field(default=None, description="Identificador curto do commit implantado", examples=["8f94a0d"])
    chroma_connected: bool = Field(..., description="Indica se o banco vetorial ChromaDB está conectado", examples=[True])
