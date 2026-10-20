import os
import logging
from contextlib import asynccontextmanager
from typing import AsyncGenerator

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from models.schemas import AskIgnisRequest, AskIgnisResponse
from services.ai_service import get_ai_service

load_dotenv()

logging.basicConfig(
    level=os.getenv("LOG_LEVEL", "INFO").upper(),
    format="%(asctime)s [%(levelname)s] [%(name)s]: %(message)s",
)
logger = logging.getLogger("ignis.main")


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None, None]:
    logger.info("🔥 Inicializando o microsserviço TableForge_Ignis...")
    try:
        service = get_ai_service()
        logger.info(
            "Mestre da Forja (Ignis) pronto. Vetores em: %s",
            service.chroma_dir.resolve(),
        )
    except Exception as error:
        logger.warning("Inicialização preliminar da IA com aviso: %s", error)
    yield
    logger.info("Encerrando o microsserviço TableForge_Ignis.")


app = FastAPI(
    title="TableForge Ignis AI",
    version="1.0.0",
    description="Microsserviço de IA / RAG (Ignis) para consulta de regras de TTRPG e apoio a mestres e jogadores.",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health", tags=["Health"])
async def health_check() -> dict:
    service = get_ai_service()
    chroma_ready = service.vector_store is not None
    return {
        "status": "healthy",
        "service": "TableForge_Ignis",
        "version": "1.0.0",
        "chroma_connected": chroma_ready,
    }


@app.post(
    "/ask-ignis",
    response_model=AskIgnisResponse,
    status_code=status.HTTP_200_OK,
    tags=["Ignis"],
    summary="Consulta ao Mestre da Forja (Ignis)",
    description="Envia uma dúvida de regras mecânicas ou criação de campanha para o oráculo de IA RAG (Ignis).",
)
async def ask_ignis(request: AskIgnisRequest) -> AskIgnisResponse:
    user_identifier = str(request.user_id) if request.user_id is not None else None
    logger.info(
        "Recebida requisição /ask-ignis | user_id: %s | question: %s",
        user_identifier,
        request.question,
    )

    try:
        service = get_ai_service()
        response = service.query(
            question=request.question,
            user_id=user_identifier,
        )
        return response
    except Exception as exc:
        logger.error(
            "Falha catastrófica ao processar requisição no Ignis: %s",
            exc,
            exc_info=True,
        )
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"As chamas da forja vacilaram ao consultar os compêndios: {str(exc)}",
        ) from exc


@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc: HTTPException):
    return JSONResponse(
        status_code=exc.status_code,
        content={
            "error": True,
            "code": exc.status_code,
            "message": exc.detail,
        },
    )


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("main:app", host=host, port=port, reload=True)
