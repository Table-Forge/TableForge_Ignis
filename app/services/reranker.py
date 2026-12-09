import logging
import os
from typing import Dict, List, Optional

from langchain_core.documents import Document

logger = logging.getLogger("ignis.reranker")

DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"


class Reranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name, device="cpu", max_length=512)

    def rerank(self, query: str, documents: List[Document], top_k: int) -> List[Document]:
        if not documents:
            return []
        scores = self._model.predict([(query, document.page_content) for document in documents])
        ranked_indexes = sorted(range(len(documents)), key=lambda index: float(scores[index]), reverse=True)
        return [documents[index] for index in ranked_indexes[:top_k]]


def cap_per_source(documents: List[Document], max_per_source: int) -> List[Document]:
    seen: Dict[str, int] = {}
    capped: List[Document] = []
    for document in documents:
        source = str(document.metadata.get("source", ""))
        if seen.get(source, 0) >= max_per_source:
            continue
        seen[source] = seen.get(source, 0) + 1
        capped.append(document)
    return capped


def build_reranker() -> Optional[Reranker]:
    if os.getenv("ENABLE_RERANKER", "false").strip().lower() not in ("true", "1", "yes"):
        return None
    model_name = os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
    try:
        reranker = Reranker(model_name)
    except Exception as error:
        logger.error("Reranqueador %s indisponível; seguindo só com a busca vetorial: %s", model_name, error)
        return None
    logger.info("Reranqueador carregado: %s", model_name)
    return reranker
