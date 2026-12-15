import hashlib
import logging
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, List, Optional, Sequence, Tuple
import unicodedata

from langchain_core.documents import Document

logger = logging.getLogger("ignis.hybrid_search")

LEXICAL_STOP_WORDS = {
    "como", "funciona", "funcionam", "qual", "quais", "quantos", "quantas", "onde", "quando",
    "quem", "porque", "para", "sobre", "pelo", "pela", "pelos", "pelas", "este", "esta",
    "esse", "essa", "isso", "aquele", "aquela", "aquilo", "dele", "dela", "deles", "delas",
    "desse", "dessa", "nesse", "nessa", "deste", "desta", "neste", "nesta", "voce", "ignis",
    "mestre", "forja", "regra", "regras", "sistema", "jogo", "jogos", "manual", "livro",
    "quero", "saber", "explica", "explique", "fala", "pode", "podem", "deve", "devem", "faz",
    "fazer", "tenho", "uma", "uns", "umas", "dos", "das", "nos", "nas", "com", "sem", "por",
    "mais", "menos", "muito", "contra", "entre", "antes", "depois", "durante", "cada",
    "todo", "toda", "todos", "todas", "outro", "outra", "mesmo", "mesma", "vez", "vezes",
    "what", "how", "does", "work", "the", "and", "for", "with", "from", "that", "this",
}

PARENTHETICAL_EXPANSION_PATTERN = re.compile(r"\(([^()]{2,80})\)")
QUOTED_PHRASE_PATTERN = re.compile(r'"([^"]{3,60})"')
TOKEN_PATTERN = re.compile(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9'\-]{1,40}")


def _strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in normalized if not unicodedata.combining(ch))


def extract_lexical_terms(query: str, max_terms: int = 8) -> List[str]:
    if not query or not query.strip():
        return []

    phrases: List[str] = []
    for quoted in QUOTED_PHRASE_PATTERN.findall(query):
        cleaned = re.sub(r'["\'\x00]', " ", quoted).strip()
        if len(cleaned) >= 3 and cleaned.lower() not in phrases:
            phrases.append(cleaned)

    main_query = PARENTHETICAL_EXPANSION_PATTERN.sub(" ", query)
    paren_text = " ".join(PARENTHETICAL_EXPANSION_PATTERN.findall(query))

    scored_tokens: List[Tuple[int, str]] = []
    seen_lower: set[str] = set()
    for is_paren, segment in ((False, main_query), (True, paren_text)):
        raw_tokens = TOKEN_PATTERN.findall(segment)
        for idx, tok in enumerate(raw_tokens):
            clean_tok = tok.strip("'-")
            if len(clean_tok) < 2:
                continue
            lower_ascii = _strip_accents(clean_tok.lower())
            if len(clean_tok) < 3 and not any(ch.isdigit() for ch in clean_tok) and clean_tok.upper() not in ("CA", "CD", "PV", "PM", "ND", "PE"):
                continue
            if lower_ascii in LEXICAL_STOP_WORDS or lower_ascii in seen_lower:
                continue
            seen_lower.add(lower_ascii)
            has_digit = any(ch.isdigit() for ch in clean_tok)
            is_capitalized = (idx > 0 or is_paren) and clean_tok[0].isupper()
            priority = (
                (0 if is_paren else 4)
                + (3 if has_digit else 0)
                + (2 if is_capitalized else 0)
                + min(len(clean_tok), 10)
            )
            scored_tokens.append((priority, clean_tok))

    scored_tokens.sort(key=lambda item: item[0], reverse=True)
    selected = list(phrases)
    for _, tok in scored_tokens:
        if len(selected) >= max_terms:
            break
        selected.append(tok)
    return selected[:max_terms]


def build_fts5_match_expression(terms: Sequence[str], require_all: bool = False) -> Optional[str]:
    escaped: List[str] = []
    for term in terms:
        safe = term.replace('"', '""').strip()
        if len(safe) >= 3:
            escaped.append(f'"{safe}"')
    if not escaped:
        return None
    top_terms = escaped[:3]
    operator = " AND " if require_all and len(top_terms) >= 2 else " OR "
    return operator.join(top_terms[:2] if operator == " OR " else top_terms)


def document_identity_key(doc: Document) -> str:
    meta = doc.metadata or {}
    emb_id = meta.get("_embedding_id")
    if isinstance(emb_id, str) and emb_id:
        return f"eid::{emb_id}"
    parent_id = meta.get("parent_id")
    chunk_idx = meta.get("chunk_index")
    source = str(meta.get("source", ""))
    if parent_id is not None and chunk_idx is not None:
        return f"pc::{source}::{parent_id}::{chunk_idx}"
    page = meta.get("page", "")
    digest = hashlib.md5(doc.page_content[:320].encode("utf-8")).hexdigest()[:16]
    return f"doc::{source}::{page}::{digest}"


def reciprocal_rank_fusion(
    vector_docs: Sequence[Document],
    lexical_docs: Sequence[Document],
    rrf_k: int = 60,
    vector_weight: float = 1.0,
    lexical_weight: float = 0.85,
    limit: int = 24,
) -> List[Document]:
    if not lexical_docs:
        return list(vector_docs[:limit])
    if not vector_docs:
        return list(lexical_docs[:limit])

    scores: Dict[str, float] = {}
    registry: Dict[str, Document] = {}

    for rank, doc in enumerate(vector_docs, start=1):
        key = document_identity_key(doc)
        scores[key] = scores.get(key, 0.0) + (vector_weight / (rrf_k + rank))
        registry[key] = doc

    for rank, doc in enumerate(lexical_docs, start=1):
        key = document_identity_key(doc)
        scores[key] = scores.get(key, 0.0) + (lexical_weight / (rrf_k + rank))
        if key in registry:
            existing_meta = dict(registry[key].metadata or {})
            for m_key, m_val in (doc.metadata or {}).items():
                existing_meta.setdefault(m_key, m_val)
            existing_meta["_hybrid_both"] = True
            registry[key] = Document(page_content=registry[key].page_content, metadata=existing_meta)
        else:
            registry[key] = doc

    ordered_keys = sorted(scores.keys(), key=lambda k: scores[k], reverse=True)
    fused: List[Document] = []
    for key in ordered_keys[:limit]:
        doc = registry[key]
        meta = dict(doc.metadata or {})
        meta["_rrf_score"] = round(scores[key], 6)
        fused.append(Document(page_content=doc.page_content, metadata=meta))
    return fused


def _parse_search_filter(search_filter: Optional[dict]) -> Tuple[Optional[List[str]], Optional[List[str]]]:
    if not search_filter or not isinstance(search_filter, dict):
        return None, None
    source_clause = search_filter.get("source")
    if isinstance(source_clause, dict) and "$in" in source_clause:
        return [str(s) for s in source_clause["$in"] if s], None
    if isinstance(source_clause, str):
        return [source_clause], None

    category_clause = search_filter.get("category")
    if isinstance(category_clause, dict) and "$in" in category_clause:
        return None, [str(c) for c in category_clause["$in"] if c]
    if isinstance(category_clause, str):
        return None, [category_clause]
    return None, None


class ChromaLexicalSearcher:
    def __init__(self, chroma_dir: Path) -> None:
        self._chroma_dir = chroma_dir
        self._fts_supported: Optional[bool] = None

    def _db_file(self) -> Path:
        return self._chroma_dir / "chroma.sqlite3"

    def _connect(self) -> Optional[sqlite3.Connection]:
        db_file = self._db_file()
        if not db_file.exists():
            return None
        return sqlite3.connect(db_file.resolve().as_uri() + "?mode=ro", uri=True)

    def _has_fts_table(self, conn: sqlite3.Connection) -> bool:
        if self._fts_supported is not None:
            return self._fts_supported
        row = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='embedding_fulltext_search' LIMIT 1"
        ).fetchone()
        self._fts_supported = row is not None
        return self._fts_supported

    @staticmethod
    def _hydrate_documents(conn: sqlite3.Connection, row_ids: Sequence[int]) -> List[Document]:
        if not row_ids:
            return []
        placeholders = ",".join("?" * len(row_ids))
        emb_rows = conn.execute(
            f"SELECT id, embedding_id FROM embeddings WHERE id IN ({placeholders})",
            list(row_ids),
        ).fetchall()
        eid_by_id = {int(rid): str(eid) for rid, eid in emb_rows}

        meta_rows = conn.execute(
            f"""
            SELECT id, key, string_value, int_value, float_value, bool_value
            FROM embedding_metadata
            WHERE id IN ({placeholders})
            """,
            list(row_ids),
        ).fetchall()

        grouped: Dict[int, Dict[str, Any]] = {int(rid): {} for rid in row_ids}
        for rid, key, s_val, i_val, f_val, b_val in meta_rows:
            val: Any = (
                s_val
                if s_val is not None
                else (bool(b_val) if b_val is not None else (i_val if i_val is not None else f_val))
            )
            if val is not None and int(rid) in grouped:
                grouped[int(rid)][str(key)] = val

        documents: List[Document] = []
        for rid in row_ids:
            meta = grouped.get(int(rid))
            if not meta:
                continue
            text = meta.pop("chroma:document", None)
            if not isinstance(text, str) or not text.strip():
                continue
            meta["_sqlite_rowid"] = int(rid)
            if int(rid) in eid_by_id:
                meta["_embedding_id"] = eid_by_id[int(rid)]
            documents.append(Document(page_content=text, metadata=meta))
        return documents

    def search(
        self,
        query: str,
        search_filter: Optional[dict] = None,
        k: int = 16,
        fts_candidate_pool: int = 220,
    ) -> List[Document]:
        terms = extract_lexical_terms(query)
        if not terms:
            return []

        conn = self._connect()
        if conn is None:
            return []

        try:
            if not self._has_fts_table(conn):
                return []

            allowed_sources, allowed_categories = _parse_search_filter(search_filter)
            matched_row_ids: List[int] = []
            fts_terms = [t for t in terms if len(t) >= 3][:3]
            if not fts_terms:
                return []

            passes = (True, False) if len(fts_terms) >= 2 else (False,)
            for require_all in passes:
                match_expr = build_fts5_match_expression(fts_terms, require_all=require_all)
                if not match_expr:
                    continue

                if allowed_sources is not None:
                    src_placeholders = ",".join("?" * len(allowed_sources))
                    sql = f"""
                        SELECT top_fts.rowid
                        FROM (
                            SELECT rowid, bm25(embedding_fulltext_search) AS rank_score
                            FROM embedding_fulltext_search
                            WHERE embedding_fulltext_search MATCH ?
                            ORDER BY rank_score
                            LIMIT ?
                        ) AS top_fts
                        JOIN embedding_metadata m_src
                          ON m_src.id = top_fts.rowid
                         AND m_src.key = 'source'
                         AND m_src.string_value IN ({src_placeholders})
                        ORDER BY top_fts.rank_score
                        LIMIT ?
                    """
                    params: List[Any] = [match_expr, fts_candidate_pool, *allowed_sources, k]
                    rows = conn.execute(sql, params).fetchall()
                elif allowed_categories is not None:
                    cat_placeholders = ",".join("?" * len(allowed_categories))
                    sql = f"""
                        SELECT top_fts.rowid
                        FROM (
                            SELECT rowid, bm25(embedding_fulltext_search) AS rank_score
                            FROM embedding_fulltext_search
                            WHERE embedding_fulltext_search MATCH ?
                            ORDER BY rank_score
                            LIMIT ?
                        ) AS top_fts
                        JOIN embedding_metadata m_cat
                          ON m_cat.id = top_fts.rowid
                         AND m_cat.key = 'category'
                         AND m_cat.string_value IN ({cat_placeholders})
                        ORDER BY top_fts.rank_score
                        LIMIT ?
                    """
                    params = [match_expr, fts_candidate_pool, *allowed_categories, k]
                    rows = conn.execute(sql, params).fetchall()
                else:
                    sql = """
                        SELECT rowid
                        FROM embedding_fulltext_search
                        WHERE embedding_fulltext_search MATCH ?
                        ORDER BY bm25(embedding_fulltext_search)
                        LIMIT ?
                    """
                    rows = conn.execute(sql, [match_expr, k]).fetchall()

                for (rid,) in rows:
                    int_rid = int(rid)
                    if int_rid not in matched_row_ids:
                        matched_row_ids.append(int_rid)
                    if len(matched_row_ids) >= k:
                        break
                if matched_row_ids:
                    break

            return self._hydrate_documents(conn, matched_row_ids[:k])
        except Exception as error:
            logger.debug("Busca lexical FTS5 ignorada para '%s': %s", query, error)
            return []
        finally:
            conn.close()
