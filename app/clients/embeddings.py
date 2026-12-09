import os
import re
from typing import Optional

from langchain_core.embeddings import Embeddings

LOCAL_EMBEDDING_MODEL = "all-MiniLM-L6-v2"
E5_MODEL_PATTERN = re.compile(r"(^|[/-])e5([-/]|$)", re.IGNORECASE)
E5_PASSAGE_PROMPT = "passage: "
E5_QUERY_PROMPT = "query: "
GEMINI_EMBEDDING_MODEL = "gemini-embedding-001"
GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"


def resolve_embeddings_provider() -> str:
    return os.getenv("EMBEDDINGS_PROVIDER", "local").strip().lower()


def passage_prompt_for(model_name: str) -> Optional[str]:
    return E5_PASSAGE_PROMPT if E5_MODEL_PATTERN.search(model_name) else None


def query_prompt_for(model_name: str) -> Optional[str]:
    return E5_QUERY_PROMPT if E5_MODEL_PATTERN.search(model_name) else None


def build_embeddings() -> Embeddings:
    if resolve_embeddings_provider() == "gemini":
        from langchain_openai import OpenAIEmbeddings

        return OpenAIEmbeddings(
            model=os.getenv("EMBEDDINGS_MODEL", GEMINI_EMBEDDING_MODEL),
            dimensions=int(os.getenv("EMBEDDINGS_DIMENSIONS", "768")),
            api_key=os.getenv("GEMINI_API_KEY", ""),
            base_url=os.getenv("GEMINI_BASE_URL", GEMINI_OPENAI_BASE_URL),
            check_embedding_ctx_length=False,
            timeout=float(os.getenv("EMBEDDINGS_TIMEOUT_SECONDS", "10")),
            max_retries=1,
        )

    from langchain_huggingface import HuggingFaceEmbeddings

    model_name = os.getenv("EMBEDDINGS_MODEL", LOCAL_EMBEDDING_MODEL)
    encode_kwargs = {"normalize_embeddings": True}
    query_encode_kwargs = {"normalize_embeddings": True}
    if passage_prompt_for(model_name):
        encode_kwargs["prompt"] = passage_prompt_for(model_name)
        query_encode_kwargs["prompt"] = query_prompt_for(model_name)
    return HuggingFaceEmbeddings(
        model_name=model_name,
        model_kwargs={"device": "cpu"},
        encode_kwargs=encode_kwargs,
        query_encode_kwargs=query_encode_kwargs,
    )
