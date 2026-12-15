from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import re
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.embeddings import Embeddings
import numpy as np

from app.schemas import AskIgnisResponse
from app.services.semantic_nlp import normalize_colloquial_pt

NON_CACHEABLE_CUE_PATTERN = re.compile(
    r"\b(?:aleatori[oa]s?|random|sorteia|sortear|rola|rolar|cara\s+ou\s+coroa|flip\s+a\s+coin|ordem\s+de\s+turno|surpreenda)\b",
    re.IGNORECASE,
)
NUMERIC_SIGNATURE_PATTERN = re.compile(r"\b\d+(?:d\d+)?\b", re.IGNORECASE)


def extract_numeric_signature(text: str) -> Tuple[str, ...]:
    return tuple(sorted(m.lower() for m in NUMERIC_SIGNATURE_PATTERN.findall(text)))


def is_cacheable_question(question: str) -> bool:
    colloquial = normalize_colloquial_pt(question)
    if len(colloquial) < 4:
        return False
    return NON_CACHEABLE_CUE_PATTERN.search(colloquial) is None


class CachedEmbeddings(Embeddings):
    def __init__(self, inner: Embeddings, max_entries: int = 512) -> None:
        self._inner = inner
        self._max_entries = max_entries
        self._cache: "OrderedDict[str, List[float]]" = OrderedDict()
        self._lock = threading.Lock()
        self.cache_hits = 0
        self.cache_misses = 0

    @property
    def inner(self) -> Embeddings:
        return self._inner

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return self._inner.embed_documents(texts)

    def embed_query(self, text: str) -> List[float]:
        key = text.strip()
        with self._lock:
            cached = self._cache.get(key)
            if cached is not None:
                self._cache.move_to_end(key)
                self.cache_hits += 1
                return list(cached)

        vector = self._inner.embed_query(text)
        with self._lock:
            self.cache_misses += 1
            self._cache[key] = list(vector)
            self._cache.move_to_end(key)
            while len(self._cache) > self._max_entries:
                self._cache.popitem(last=False)
        return vector


@dataclass
class _CacheRecord:
    scope_key: str
    normalized_question: str
    numeric_signature: Tuple[str, ...]
    response: AskIgnisResponse
    created_at: float
    vector: Optional[np.ndarray] = None


def build_cache_scope_key(
    client_source: str,
    active_system: Optional[str],
    active_game: Optional[str],
    context_turn: Optional[str],
    config_version: str,
    knowledge_version: str,
) -> str:
    turn_hash = (
        hashlib.sha256(normalize_colloquial_pt(context_turn).encode("utf-8")).hexdigest()[:12]
        if context_turn
        else "standalone"
    )
    raw = "|".join(
        [
            client_source.strip().lower(),
            (active_system or "-").strip().lower(),
            normalize_colloquial_pt(active_game or "-"),
            turn_hash,
            config_version,
            knowledge_version,
        ]
    )
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:24]


def compute_config_version(
    personality_prompt: str,
    temperature: float,
    model: str,
    enable_web_search: bool,
) -> str:
    payload = f"{personality_prompt}|{temperature:.3f}|{model}|{int(bool(enable_web_search))}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


class ScopedResponseCache:
    def __init__(
        self,
        max_entries: int = 256,
        ttl_seconds: float = 1800.0,
        semantic_threshold: float = 0.965,
    ) -> None:
        self._max_entries = max_entries
        self._ttl_seconds = ttl_seconds
        self._semantic_threshold = semantic_threshold
        self._exact: "OrderedDict[str, _CacheRecord]" = OrderedDict()
        self._lock = threading.Lock()
        self.exact_hits = 0
        self.semantic_hits = 0
        self.misses = 0

    @staticmethod
    def _exact_key(scope_key: str, normalized_question: str) -> str:
        return hashlib.sha256(f"{scope_key}::{normalized_question}".encode("utf-8")).hexdigest()

    @staticmethod
    def _normalize_vector(raw_vec: Optional[Any]) -> Optional[np.ndarray]:
        if raw_vec is None:
            return None
        arr = np.asarray(raw_vec, dtype=np.float32)
        if arr.ndim != 1 or arr.size == 0:
            return None
        norm = float(np.linalg.norm(arr))
        if norm <= 0:
            return None
        return arr / norm

    def _is_expired(self, record: _CacheRecord, now: float) -> bool:
        return (now - record.created_at) > self._ttl_seconds

    def _purge_expired_locked(self, now: float) -> None:
        expired_keys = [k for k, rec in self._exact.items() if self._is_expired(rec, now)]
        for k in expired_keys:
            self._exact.pop(k, None)

    def lookup(
        self,
        scope_key: str,
        question: str,
        query_vector: Optional[Any] = None,
    ) -> Tuple[Optional[AskIgnisResponse], str]:
        if self._max_entries <= 0 or not is_cacheable_question(question):
            return None, "bypass"

        normalized_q = normalize_colloquial_pt(question)
        num_sig = extract_numeric_signature(normalized_q)
        exact_key = self._exact_key(scope_key, normalized_q)
        now = time.monotonic()

        with self._lock:
            record = self._exact.get(exact_key)
            if record is not None:
                if not self._is_expired(record, now):
                    self._exact.move_to_end(exact_key)
                    self.exact_hits += 1
                    return record.response.model_copy(deep=True), "hit_exact"
                self._exact.pop(exact_key, None)

            norm_q_vec = self._normalize_vector(query_vector)
            if norm_q_vec is not None and self._semantic_threshold < 1.0:
                self._purge_expired_locked(now)
                best_key: Optional[str] = None
                best_score = 0.0
                for key, candidate in self._exact.items():
                    if candidate.scope_key != scope_key or candidate.vector is None:
                        continue
                    if candidate.vector.shape != norm_q_vec.shape:
                        continue
                    if candidate.numeric_signature != num_sig:
                        continue
                    sim = float(np.dot(candidate.vector, norm_q_vec))
                    if sim >= self._semantic_threshold and sim > best_score:
                        best_score = sim
                        best_key = key

                if best_key is not None:
                    matched = self._exact[best_key]
                    self._exact.move_to_end(best_key)
                    self.semantic_hits += 1
                    return matched.response.model_copy(deep=True), "hit_semantic"

            self.misses += 1
            return None, "miss"

    def store(
        self,
        scope_key: str,
        question: str,
        response: AskIgnisResponse,
        query_vector: Optional[Any] = None,
    ) -> None:
        if self._max_entries <= 0 or not is_cacheable_question(question):
            return
        if response.expression == "exhausted" and not response.source_documents:
            return

        normalized_q = normalize_colloquial_pt(question)
        exact_key = self._exact_key(scope_key, normalized_q)
        clean_response = response.model_copy(update={"fallback_events": []}, deep=True)
        record = _CacheRecord(
            scope_key=scope_key,
            normalized_question=normalized_q,
            numeric_signature=extract_numeric_signature(normalized_q),
            response=clean_response,
            created_at=time.monotonic(),
            vector=self._normalize_vector(query_vector),
        )

        with self._lock:
            self._exact[exact_key] = record
            self._exact.move_to_end(exact_key)
            while len(self._exact) > self._max_entries:
                self._exact.popitem(last=False)

    def clear(self) -> None:
        with self._lock:
            self._exact.clear()
