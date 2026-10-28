from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
import re
import sqlite3
from typing import Dict, Iterable, List, Optional
import unicodedata

BOARDGAME_SOURCE_PREFIX = "ludopedia_"
BOARDGAME_CATEGORIES = ["Regras", "Regras Traduzidas"]
MIN_TITLE_LENGTH = 4
MIN_ALIAS_LENGTH = 5
FUZZY_TITLE_CUTOFF = 0.86

GENERIC_TITLE_WORDS = {
    "regras", "regra", "manual", "jogo", "jogos", "cartas", "carta", "dados", "dado", "guerra", "aventura",
    "aventuras", "mesa", "rpg", "monstros", "monstro", "dragoes", "dragao", "magia", "magias", "combate",
    "batalha", "heroi", "herois", "reino", "reinos", "cidade", "castelo", "floresta", "mundo", "tempo",
    "turno", "rodada", "pontos", "vitoria", "expansao", "edicao", "classico", "familia", "party", "quiz",
}

GAME_CUE_PATTERN = re.compile(
    r"\b(?:jogo|jogos|boardgame|boardgames|board\s*games?|tabuleiro|manual|regras|joga|jogar|jogamos|cartas|partida|expansao)\b"
)


def normalize_title(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(char for char in decomposed if not unicodedata.combining(char)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text)).strip()


@dataclass(frozen=True)
class SourceRecord:
    source: str
    book_title: Optional[str]
    category: Optional[str]


def load_source_records(chroma_dir: Path) -> List[SourceRecord]:
    database = chroma_dir / "chroma.sqlite3"
    if not database.exists():
        return []
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            """
            SELECT s.string_value, MIN(t.string_value), MIN(c.string_value)
            FROM embedding_metadata s
            LEFT JOIN embedding_metadata t ON t.id = s.id AND t.key = 'book_title'
            LEFT JOIN embedding_metadata c ON c.id = s.id AND c.key = 'category'
            WHERE s.key = 'source' AND s.string_value IS NOT NULL
            GROUP BY s.string_value
            """
        )
        return [SourceRecord(source=row[0], book_title=row[1], category=row[2]) for row in rows]
    finally:
        connection.close()


def boardgame_filter() -> dict:
    return {"category": {"$in": BOARDGAME_CATEGORIES}}


class GameTitleIndex:
    def __init__(self, records: Iterable[SourceRecord]) -> None:
        self._sources_by_key: Dict[str, List[str]] = {}
        self._display_by_key: Dict[str, str] = {}
        for record in records:
            if not record.source.startswith(BOARDGAME_SOURCE_PREFIX) or not record.book_title:
                continue
            display = record.book_title.split(" - ")[0].strip()
            for name in self._title_variants(display):
                key = normalize_title(name)
                if not self._is_indexable(key) or (name != display and len(key) < MIN_ALIAS_LENGTH):
                    continue
                self._sources_by_key.setdefault(key, []).append(record.source)
                self._display_by_key.setdefault(key, name)
        self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)

    @staticmethod
    def _title_variants(display: str) -> List[str]:
        variants = [display]
        for separator in (":", "(", " – ", " — "):
            prefix = display.split(separator)[0].strip()
            if prefix and prefix != display and prefix not in variants:
                variants.append(prefix)
        return variants

    @staticmethod
    def _is_indexable(key: str) -> bool:
        if len(key) < MIN_TITLE_LENGTH:
            return False
        words = key.split()
        if not any(len(word) >= 4 for word in words):
            return False
        return not all(word in GENERIC_TITLE_WORDS for word in words)

    @property
    def title_count(self) -> int:
        return len(self._sources_by_key)

    def find_in_text(self, text: str) -> Optional[str]:
        normalized = f" {normalize_title(text)} "
        has_cue = GAME_CUE_PATTERN.search(normalized) is not None
        for key in self._keys_by_length:
            if f" {key} " not in normalized:
                continue
            if " " in key or has_cue:
                return self._display_by_key[key]
        return None

    def resolve(self, title: str) -> Optional[str]:
        key = normalize_title(title)
        if key in self._display_by_key:
            return self._display_by_key[key]
        matches = get_close_matches(key, self._keys_by_length, n=1, cutoff=FUZZY_TITLE_CUTOFF)
        return self._display_by_key[matches[0]] if matches else None

    def sources_for(self, title: Optional[str]) -> List[str]:
        if not title:
            return []
        return list(self._sources_by_key.get(normalize_title(title), []))

    def filter_for(self, title: Optional[str]) -> Optional[dict]:
        resolved = self.resolve(title) if title else None
        sources = self.sources_for(resolved)
        return {"source": {"$in": sources}} if sources else None
