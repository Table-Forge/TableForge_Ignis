from dataclasses import dataclass
import hashlib
from pathlib import Path
import re
import sqlite3
from typing import Dict, List, Optional, Sequence, Set, Tuple

from langchain_core.documents import Document

SEMANTIC_SEPARATORS: Tuple[str, ...] = (
    "\n# ",
    "\n## ",
    "\n### ",
    "\n#### ",
    "\n\n",
    "\n",
    ". ",
    "; ",
    ", ",
    " ",
)

HEADER_PREFIX_PATTERN = re.compile(r"^\[[^\n\]]+\]\n")
HEADING_LINE_PATTERN = re.compile(r"^(#{1,4})\s+(.+)$", re.MULTILINE)
CHUNK_ID_SUFFIX_PATTERN = re.compile(r"^(?P<prefix>.+::chunk_)(?P<idx>\d+)$")


@dataclass(frozen=True)
class HierarchicalChunk:
    child_id: str
    child_text: str
    parent_id: str
    parent_text: str
    section_title: Optional[str]
    parent_index: int
    child_index: int


def extract_section_title(text: str) -> Optional[str]:
    match = HEADING_LINE_PATTERN.search(text)
    if match:
        title = match.group(2).strip()
        return title[:120] if title else None
    first_line = text.strip().splitlines()[0].strip() if text.strip() else ""
    if 3 <= len(first_line) <= 90 and not first_line.endswith((".", ",", ";")) and first_line == first_line.title():
        return first_line
    return None


def _find_semantic_split_point(text: str, start: int, max_end: int) -> int:
    if max_end >= len(text):
        return len(text)
    min_cut = start + max(1, int((max_end - start) * 0.55))
    window = text[min_cut:max_end]
    for sep in SEMANTIC_SEPARATORS:
        pos = window.rfind(sep)
        if pos != -1:
            candidate = min_cut + pos + (0 if sep.startswith("\n#") else len(sep))
            if candidate > start:
                return candidate
    return max_end


def split_semantic_units(
    text: str,
    chunk_size: int = 1000,
    overlap: int = 150,
) -> List[str]:
    normalized = re.sub(r"\r\n?", "\n", text).strip()
    if not normalized:
        return []
    if chunk_size <= overlap:
        raise ValueError("chunk_size must be greater than overlap")
    if len(normalized) <= chunk_size:
        return [normalized]

    chunks: List[str] = []
    start = 0
    total_len = len(normalized)
    while start < total_len:
        max_end = min(total_len, start + chunk_size)
        end = _find_semantic_split_point(normalized, start, max_end)
        if end <= start:
            end = max_end
        piece = normalized[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= total_len:
            break
        raw_next = max(start + 1, end - overlap)
        space_adjust = normalized.find(" ", raw_next, min(total_len, raw_next + 40))
        newline_adjust = normalized.find("\n", raw_next, min(total_len, raw_next + 40))
        if newline_adjust != -1:
            start = newline_adjust + 1
        elif space_adjust != -1:
            start = space_adjust + 1
        else:
            start = raw_next
    return chunks


def build_hierarchical_chunks(
    source: str,
    text: str,
    parent_size: int = 1800,
    parent_overlap: int = 200,
    child_size: int = 480,
    child_overlap: int = 80,
    header_prefix: str = "",
) -> List[HierarchicalChunk]:
    parents = split_semantic_units(text, chunk_size=parent_size, overlap=parent_overlap)
    results: List[HierarchicalChunk] = []
    global_child_idx = 0

    for p_idx, parent_body in enumerate(parents):
        section_title = extract_section_title(parent_body)
        parent_digest = hashlib.sha256(f"{source}:parent:{p_idx}:{parent_body[:240]}".encode("utf-8")).hexdigest()[:20]
        parent_id = f"{source}::parent_{p_idx}_{parent_digest}"
        decorated_parent = f"{header_prefix}{parent_body}".strip() if header_prefix else parent_body

        children = split_semantic_units(parent_body, chunk_size=child_size, overlap=child_overlap)
        if not children:
            continue

        for child_body in children:
            if section_title and section_title.lower() not in child_body[:140].lower():
                focused_body = f"### {section_title}\n{child_body}"
            else:
                focused_body = child_body
            decorated_child = f"{header_prefix}{focused_body}".strip() if header_prefix else focused_body
            child_digest = hashlib.sha256(
                f"{source}:child:{global_child_idx}:{decorated_child}".encode("utf-8")
            ).hexdigest()[:24]
            results.append(
                HierarchicalChunk(
                    child_id=child_digest,
                    child_text=decorated_child,
                    parent_id=parent_id,
                    parent_text=decorated_parent,
                    section_title=section_title,
                    parent_index=p_idx,
                    child_index=global_child_idx,
                )
            )
            global_child_idx += 1

    return results


def strip_chunk_header(text: str) -> Tuple[str, str]:
    match = HEADER_PREFIX_PATTERN.match(text)
    if not match:
        return "", text.strip()
    return match.group(0), text[match.end() :].strip()


def merge_overlapping_texts(left: str, right: str, max_overlap: int = 260) -> str:
    left_clean = left.rstrip()
    right_clean = right.lstrip()
    if not left_clean:
        return right_clean
    if not right_clean:
        return left_clean
    if right_clean in left_clean:
        return left_clean
    if left_clean in right_clean:
        return right_clean

    limit = min(len(left_clean), len(right_clean), max_overlap)
    for size in range(limit, 9, -1):
        if left_clean.endswith(right_clean[:size]):
            if size >= 20 or (
                (len(left_clean) == size or left_clean[-size - 1].isspace())
                and (len(right_clean) == size or right_clean[size].isspace())
            ):
                return f"{left_clean}{right_clean[size:]}"
    return f"{left_clean}\n{right_clean}"


class ParentDocumentResolver:
    def __init__(self, chroma_dir: Optional[Path] = None, max_parent_chars: int = 2200) -> None:
        self._chroma_dir = chroma_dir
        self._max_parent_chars = max_parent_chars

    def _sqlite_uri(self) -> Optional[str]:
        if self._chroma_dir is None:
            return None
        db_file = self._chroma_dir / "chroma.sqlite3"
        if not db_file.exists():
            return None
        return db_file.resolve().as_uri() + "?mode=ro"

    def _fetch_legacy_neighbors(self, documents: Sequence[Document]) -> Dict[int, str]:
        uri = self._sqlite_uri()
        if not uri:
            return {}

        target_row_ids: List[int] = []
        target_embedding_ids: List[str] = []
        for doc in documents:
            meta = doc.metadata or {}
            if meta.get("parent_id") or meta.get("parent_text"):
                continue
            row_id = meta.get("_sqlite_rowid")
            emb_id = meta.get("_embedding_id")
            if isinstance(row_id, int):
                target_row_ids.extend([row_id - 1, row_id, row_id + 1])
            elif isinstance(emb_id, str):
                match = CHUNK_ID_SUFFIX_PATTERN.match(emb_id)
                if match:
                    prefix = match.group("prefix")
                    idx = int(match.group("idx"))
                    for neighbor_idx in (idx - 1, idx, idx + 1):
                        if neighbor_idx >= 0:
                            target_embedding_ids.append(f"{prefix}{neighbor_idx}")

        if not target_row_ids and not target_embedding_ids:
            return {}

        neighbor_texts: Dict[int, Tuple[str, Optional[int], str]] = {}
        try:
            conn = sqlite3.connect(uri, uri=True)
            try:
                resolved_ids: Set[int] = {rid for rid in target_row_ids if rid > 0}
                if target_embedding_ids:
                    unique_eids = list(dict.fromkeys(target_embedding_ids))[:48]
                    placeholders = ",".join("?" * len(unique_eids))
                    rows = conn.execute(
                        f"SELECT id, embedding_id FROM embeddings WHERE embedding_id IN ({placeholders})",
                        unique_eids,
                    ).fetchall()
                    for rid, _ in rows:
                        resolved_ids.update((rid - 1, rid, rid + 1))

                valid_ids = sorted(rid for rid in resolved_ids if rid > 0)[:72]
                if not valid_ids:
                    return {}
                id_placeholders = ",".join("?" * len(valid_ids))
                meta_rows = conn.execute(
                    f"""
                    SELECT id, key, string_value, int_value
                    FROM embedding_metadata
                    WHERE id IN ({id_placeholders})
                      AND key IN ('source', 'page', 'chroma:document')
                    """,
                    valid_ids,
                ).fetchall()
                grouped: Dict[int, Dict[str, object]] = {}
                for rid, key, str_val, int_val in meta_rows:
                    bucket = grouped.setdefault(rid, {})
                    bucket[key] = str_val if str_val is not None else int_val
                for rid, data in grouped.items():
                    doc_text = data.get("chroma:document")
                    src = data.get("source")
                    page_val = data.get("page")
                    if isinstance(doc_text, str) and isinstance(src, str):
                        neighbor_texts[rid] = (
                            src,
                            int(page_val) if isinstance(page_val, int) else None,
                            doc_text,
                        )
            finally:
                conn.close()
        except Exception:
            return {}

        expanded_by_rowid: Dict[int, str] = {}
        for doc in documents:
            meta = doc.metadata or {}
            row_id = meta.get("_sqlite_rowid")
            if not isinstance(row_id, int) or row_id not in neighbor_texts:
                continue
            base_src, base_page, base_text = neighbor_texts[row_id]
            header, merged_body = strip_chunk_header(base_text)

            prev_entry = neighbor_texts.get(row_id - 1)
            if prev_entry and prev_entry[0] == base_src and prev_entry[1] == base_page:
                _, prev_body = strip_chunk_header(prev_entry[2])
                candidate = merge_overlapping_texts(prev_body, merged_body)
                if len(candidate) <= self._max_parent_chars:
                    merged_body = candidate

            next_entry = neighbor_texts.get(row_id + 1)
            if next_entry and next_entry[0] == base_src and next_entry[1] == base_page:
                _, next_body = strip_chunk_header(next_entry[2])
                candidate = merge_overlapping_texts(merged_body, next_body)
                if len(candidate) <= self._max_parent_chars:
                    merged_body = candidate

            expanded_by_rowid[row_id] = f"{header}{merged_body}".strip() if header else merged_body

        return expanded_by_rowid

    def resolve_and_deduplicate(
        self,
        documents: Sequence[Document],
        top_k: int,
        max_per_source: int,
    ) -> List[Document]:
        if not documents:
            return []

        expanded_neighbors = self._fetch_legacy_neighbors(documents)
        seen_parents: Dict[str, int] = {}
        source_counts: Dict[str, int] = {}
        resolved: List[Document] = []

        for idx, doc in enumerate(documents):
            meta = dict(doc.metadata or {})
            source = str(meta.get("source", ""))
            parent_id = meta.get("parent_id")
            parent_text = meta.get("parent_text")
            row_id = meta.get("_sqlite_rowid")
            emb_id = meta.get("_embedding_id")

            if isinstance(parent_id, str) and parent_id:
                dedup_key = f"parent::{parent_id}"
                effective_text = str(parent_text).strip() if isinstance(parent_text, str) and parent_text.strip() else doc.page_content
            elif self._chroma_dir is None and row_id is None and emb_id is None:
                dedup_key = f"raw::{idx}"
                effective_text = doc.page_content
            else:
                if isinstance(row_id, int) and row_id in expanded_neighbors:
                    effective_text = expanded_neighbors[row_id]
                else:
                    effective_text = doc.page_content
                page = meta.get("page")
                if source and page is not None and not source.startswith(("http://", "https://", "api:", "5etools:", "pf2etools:", "lancer:")):
                    dedup_key = f"page::{source}::{page}"
                else:
                    _, clean_body = strip_chunk_header(effective_text)
                    fingerprint = hashlib.md5(clean_body[:280].lower().encode("utf-8")).hexdigest()[:12]
                    dedup_key = f"body::{source}::{fingerprint}"

            if dedup_key in seen_parents:
                existing_idx = seen_parents[dedup_key]
                existing_doc = resolved[existing_idx]
                if not meta.get("parent_id") and len(existing_doc.page_content) < self._max_parent_chars:
                    ex_header, ex_body = strip_chunk_header(existing_doc.page_content)
                    _, cur_body = strip_chunk_header(effective_text)
                    merged = merge_overlapping_texts(ex_body, cur_body)
                    if len(merged) <= self._max_parent_chars and merged != ex_body:
                        new_content = f"{ex_header}{merged}".strip() if ex_header else merged
                        resolved[existing_idx] = Document(page_content=new_content, metadata=existing_doc.metadata)
                continue

            if source_counts.get(source, 0) >= max_per_source:
                continue

            clean_meta = {k: v for k, v in meta.items() if not k.startswith("_") and k != "parent_text"}
            seen_parents[dedup_key] = len(resolved)
            source_counts[source] = source_counts.get(source, 0) + 1
            resolved.append(Document(page_content=effective_text, metadata=clean_meta))

            if len(resolved) >= top_k:
                break

        return resolved
