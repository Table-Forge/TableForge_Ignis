import asyncio
import logging
import os
import time
from typing import Awaitable, Callable, Dict, List, Optional, Tuple

import httpx
import re
from langchain_core.documents import Document

from app.clients.bgg_search import search_bgg

logger = logging.getLogger("ignis.external_search")

OPEN5E_SEARCH_URL = "https://api.open5e.com/v1/search/"

OPEN5E_TERM_MAP = {
    "descanso longo": "long rest",
    "descanso curto": "short rest",
    "descanso": "rest",
    "combate": "combat",
    "regras de combate": "combat",
    "morte": "death",
    "iniciativa": "initiative",
    "ataque": "attack",
    "magia": "spell",
    "magias": "spells",
    "vantagem": "advantage",
    "desvantagem": "disadvantage",
    "condicao": "condition",
    "condicoes": "conditions",
    "armadura": "armor",
    "cura": "healing",
}


def _prepare_open5e_query(question: str) -> str:
    normalized = question.lower()
    for pt, en in OPEN5E_TERM_MAP.items():
        if pt in normalized:
            return en
    cleaned = re.sub(r"\b(como|funciona|o|a|os|as|no|na|de|do|da|em|para|que|e|dnd|5e)\b", "", normalized)
    return cleaned.strip() or question


Searcher = Callable[[str, float], Awaitable[List[Document]]]


def resolve_timeout_seconds() -> float:
    return float(os.getenv("EXTERNAL_SEARCH_TIMEOUT_SECONDS", "3"))


class CircuitBreaker:
    def __init__(self, failure_threshold: int, cooldown_seconds: float) -> None:
        self._failure_threshold = failure_threshold
        self._cooldown_seconds = cooldown_seconds
        self._failures: Dict[str, int] = {}
        self._opened_at: Dict[str, float] = {}

    def is_open(self, source: str) -> bool:
        opened_at = self._opened_at.get(source)
        if opened_at is None:
            return False
        if time.monotonic() - opened_at >= self._cooldown_seconds:
            del self._opened_at[source]
            self._failures[source] = 0
            return False
        return True

    def record_success(self, source: str) -> None:
        self._failures[source] = 0

    def record_failure(self, source: str) -> None:
        self._failures[source] = self._failures.get(source, 0) + 1
        if self._failures[source] >= self._failure_threshold:
            self._opened_at[source] = time.monotonic()
            logger.warning(
                "Fonte externa %s desativada por %.0fs após %d falhas consecutivas.",
                source,
                self._cooldown_seconds,
                self._failures[source],
            )

    def status_label(self, source: str, enabled: bool = True) -> str:
        if not enabled:
            return "desativado"
        if self.is_open(source):
            return "pausado (circuit breaker aberto)"
        return "ativo"


breaker = CircuitBreaker(
    failure_threshold=int(os.getenv("EXTERNAL_SEARCH_FAILURE_THRESHOLD", "2")),
    cooldown_seconds=float(os.getenv("EXTERNAL_SEARCH_COOLDOWN_SECONDS", "300")),
)


async def search_open5e(question: str, timeout_seconds: float) -> List[Document]:
    search_query = _prepare_open5e_query(question)
    async with httpx.AsyncClient(timeout=timeout_seconds) as client:
        response = await client.get(OPEN5E_SEARCH_URL, params={"text": search_query, "limit": 3})
    response.raise_for_status()

    docs: List[Document] = []
    for item in (response.json().get("results") or [])[:3]:
        text = (item.get("text") or item.get("desc") or "").strip()
        if len(text) <= 20:
            continue
        name = item.get("name", "D&D 5e SRD")
        route = item.get("route", "")
        docs.append(
            Document(
                page_content=f"[Fonte API Oficial D&D 5e (Open5e): {name}]\n{text}",
                metadata={"source": f"https://open5e.com/{route}".rstrip("/"), "page": None},
            )
        )
    return docs


def _search_duckduckgo_sync(question: str, timeout_seconds: float) -> List[Document]:
    from duckduckgo_search import DDGS

    docs: List[Document] = []
    with DDGS(timeout=max(1, int(timeout_seconds))) as ddgs:
        for item in ddgs.text(f"{question} RPG regras rules SRD", max_results=3):
            body = (item.get("body") or "").strip()
            if len(body) <= 20:
                continue
            title = item.get("title", "Fonte Web RPG")
            href = item.get("href", "Web")
            docs.append(
                Document(
                    page_content=f"[Fonte Web RPG: {title} | URL: {href}]\n{body}",
                    metadata={"source": href, "page": None},
                )
            )
    return docs


async def search_duckduckgo(question: str, timeout_seconds: float) -> List[Document]:
    return await asyncio.to_thread(_search_duckduckgo_sync, question, timeout_seconds)


async def _guarded_search(source: str, searcher: Searcher, question: str, timeout_seconds: float) -> List[Document]:
    if breaker.is_open(source):
        logger.info("Busca externa [%s] ignorada (circuit breaker aberto) para: %s", source, question)
        return []
    try:
        docs = await asyncio.wait_for(searcher(question, timeout_seconds), timeout=timeout_seconds)
    except Exception as error:
        breaker.record_failure(source)
        logger.warning("Fonte externa [%s] indisponível para '%s': %s", source, question, error)
        return []
    breaker.record_success(source)
    logger.info("Busca externa [%s] retornou %d resultado(s) para: %s", source, len(docs), question)
    return docs


async def fetch_external_docs(
    question: str,
    include_duckduckgo: bool,
    game_title: Optional[str] = None,
    include_bgg: bool = True,
) -> List[Document]:
    timeout_seconds = resolve_timeout_seconds()
    searchers: List[Tuple[str, Searcher]] = [("open5e", search_open5e)]
    if include_bgg:
        async def _bgg_searcher(q: str, t: float) -> List[Document]:
            return await search_bgg(q, t, game_title=game_title, include_rules_forum=True)

        searchers.append(("bgg", _bgg_searcher))
    if include_duckduckgo:
        searchers.append(("duckduckgo", search_duckduckgo))

    results = await asyncio.gather(
        *(_guarded_search(name, searcher, question, timeout_seconds) for name, searcher in searchers)
    )
    return [doc for docs in results for doc in docs]
