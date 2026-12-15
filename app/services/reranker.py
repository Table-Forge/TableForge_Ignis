import logging
import os
import re
from typing import Dict, List, Optional, Sequence, Tuple
import unicodedata

from langchain_core.documents import Document

from app.clients.quota_tracker import estimate_tokens
from app.repositories.hybrid_search import extract_lexical_terms

logger = logging.getLogger("ignis.reranker")

DEFAULT_RERANKER_MODEL = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
HEADING_PATTERN = re.compile(r"^#{1,4}\s+(.+)$", re.MULTILINE)
MECHANIC_SIGNAL_PATTERN = re.compile(
    r"\b(?:\d+d\d+|cd\s*\d+|dc\s*\d+|ca\s*\d+|ac\s*\d+|\+\d+|nivel\s*\d+|level\s*\d+)\b",
    re.IGNORECASE,
)
PLATFORM_SECTION_SPLIT_PATTERN = re.compile(r"(?=\n\d+\.\s+[A-ZÀ-Ÿ])")


def _normalize_ascii(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch)).lower()


class Reranker:
    def __init__(self, model_name: str) -> None:
        from sentence_transformers import CrossEncoder

        self.model_name = model_name
        self._model = CrossEncoder(model_name, device="cpu", max_length=512)

    def rerank(self, query: str, documents: List[Document], top_k: int) -> List[Document]:
        if not documents:
            return []
        scores = self._model.predict([(query, document.page_content[:1600]) for document in documents])
        ranked_indexes = sorted(range(len(documents)), key=lambda index: float(scores[index]), reverse=True)
        return [documents[index] for index in ranked_indexes[:top_k]]


def score_document_relevance(query_terms: Sequence[str], doc: Document, initial_rank: int) -> float:
    content = doc.page_content or ""
    norm_content = _normalize_ascii(content)
    meta = doc.metadata or {}

    rrf_base = float(meta.get("_rrf_score") or (1.0 / (60.0 + initial_rank)))
    hybrid_bonus = 0.14 if meta.get("_hybrid_both") else 0.0

    if not query_terms:
        return rrf_base * 10.0 + hybrid_bonus

    headings = " ".join(HEADING_PATTERN.findall(content))
    section_title = str(meta.get("section_title") or "")
    book_title = str(meta.get("book_title") or "")
    norm_title_zone = _normalize_ascii(f"{headings} {section_title} {book_title} {content[:180]}")

    matched_terms = 0
    title_hits = 0
    for term in query_terms:
        norm_term = _normalize_ascii(term)
        if not norm_term:
            continue
        if norm_term in norm_content:
            matched_terms += 1
        if norm_term in norm_title_zone:
            title_hits += 1

    coverage = matched_terms / len(query_terms)
    title_coverage = title_hits / len(query_terms)
    mechanic_density = 0.04 if MECHANIC_SIGNAL_PATTERN.search(norm_content) else 0.0

    return (rrf_base * 12.0) + (0.42 * coverage) + (0.28 * title_coverage) + hybrid_bonus + mechanic_density


def lightweight_rerank(query: str, documents: Sequence[Document], top_k: Optional[int] = None) -> List[Document]:
    if len(documents) <= 1:
        return list(documents)
    terms = extract_lexical_terms(query, max_terms=10)
    scored: List[Tuple[float, int, Document]] = [
        (score_document_relevance(terms, doc, idx), -idx, doc)
        for idx, doc in enumerate(documents, start=1)
    ]
    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    ordered = [item[2] for item in scored]
    return ordered[:top_k] if top_k is not None else ordered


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


def enforce_context_token_budget(
    documents: Sequence[Document],
    max_tokens: int = 1800,
    min_doc_tokens: int = 70,
) -> List[Document]:
    if not documents or max_tokens <= 0:
        return list(documents)

    budgeted: List[Document] = []
    consumed_tokens = 0

    for idx, doc in enumerate(documents):
        cleaned_text = re.sub(r"\n{3,}", "\n\n", doc.page_content.strip())
        doc_tokens = estimate_tokens(cleaned_text) + 14

        if consumed_tokens + doc_tokens <= max_tokens:
            budgeted.append(Document(page_content=cleaned_text, metadata=doc.metadata))
            consumed_tokens += doc_tokens
            continue

        remaining_tokens = max_tokens - consumed_tokens
        if remaining_tokens >= min_doc_tokens or idx == 0:
            allowed_chars = max(240, (max(remaining_tokens, min_doc_tokens) - 14) * 4)
            truncated = cleaned_text[:allowed_chars]
            cut_pos = max(truncated.rfind("\n"), truncated.rfind(". "))
            if cut_pos > int(allowed_chars * 0.65):
                truncated = truncated[: cut_pos + 1].strip()
            else:
                truncated = truncated.rstrip() + "..."
            budgeted.append(Document(page_content=truncated, metadata=doc.metadata))
        break

    return budgeted


def compress_platform_guide(guide_text: str, question: str, max_sections: int = 3) -> str:
    parts = PLATFORM_SECTION_SPLIT_PATTERN.split(guide_text.strip())
    if len(parts) <= 2:
        return guide_text
    header = parts[0].strip()
    sections = [part.strip() for part in parts[1:] if part.strip()]
    terms = [_normalize_ascii(t) for t in extract_lexical_terms(question, max_terms=10)]
    if not terms:
        return guide_text

    scored_sections: List[Tuple[int, int, str]] = []
    for idx, sec in enumerate(sections):
        norm_sec = _normalize_ascii(sec)
        first_line = norm_sec.splitlines()[0] if norm_sec else ""
        hits = sum(3 if term in first_line else (1 if term in norm_sec else 0) for term in terms)
        scored_sections.append((hits, -idx, sec))

    scored_sections.sort(reverse=True)
    if not scored_sections or scored_sections[0][0] == 0:
        return guide_text

    chosen = [sec for hits, _, sec in scored_sections[:max_sections] if hits > 0]
    if not chosen:
        return guide_text
    return f"{header}\n\n" + "\n\n".join(chosen)


def build_reranker() -> Optional[Reranker]:
    if os.getenv("ENABLE_RERANKER", "false").strip().lower() not in ("true", "1", "yes"):
        return None
    model_name = os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
    try:
        reranker = Reranker(model_name)
    except Exception as error:
        logger.error("Reranqueador %s indisponível; seguindo com o reranqueador híbrido leve: %s", model_name, error)
        return None
    logger.info("Reranqueador carregado: %s", model_name)
    return reranker
