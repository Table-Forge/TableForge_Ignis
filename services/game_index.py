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
MIN_PARTIAL_WORD_LENGTH = 5
MAX_PARTIAL_MATCHES = 12
FUZZY_TITLE_CUTOFF = 0.86

GENERIC_TITLE_WORDS = {
    "regras", "regra", "manual", "jogo", "jogos", "cartas", "carta", "dados", "dado", "guerra", "aventura",
    "aventuras", "mesa", "rpg", "monstros", "monstro", "dragoes", "dragao", "magia", "magias", "combate",
    "batalha", "heroi", "herois", "reino", "reinos", "cidade", "castelo", "floresta", "mundo", "tempo",
    "turno", "rodada", "pontos", "vitoria", "expansao", "edicao", "classico", "familia", "party", "quiz",
    "quando", "nada", "acho", "terra", "historia", "masmorra", "portal", "chaves", "ritual", "talento",
}

PARTIAL_STOP_WORDS = GENERIC_TITLE_WORDS | {
    "quais", "quantos", "sobre", "tabuleiro", "boardgame", "boardgames", "games", "board", "manuais", "livro",
    "livros", "partida", "jogar", "jogamos", "conhece", "existe", "existem", "ignis", "forja", "mestre",
    "personagem", "personagens", "ficha", "fichas", "funciona", "preparacao", "pontuacao", "versao", "ingles",
    "vamos", "quero", "queria", "esquece", "manter", "basico", "basica", "desse", "dessa", "deste", "desta",
    "nesse", "nessa", "neste", "nesta", "daquele", "daquela", "naquele", "naquela", "aquele", "aquela",
    "outro", "outra", "outros", "outras", "mesmo", "mesma", "agora", "antes", "depois", "ainda", "tambem",
    "muito", "pouco", "todos", "todas", "algum", "alguma", "nenhum", "nenhuma", "preciso", "ajuda", "explica",
    "explicar", "mostrar", "mostra", "saber", "sabem", "tenho", "tinha", "estou", "estava", "fazer", "feito",
    "posso", "podem", "falar", "falando", "entao", "porque", "onde", "quem", "qual", "como", "necromancia",
    "atributo", "atributos", "pericia", "pericias", "habilidade", "habilidades", "classe", "classes",
    "iniciativa", "movimento", "descanso", "ataque", "defesa",
}

GAME_CUE_PATTERN = re.compile(
    r"\b(?:jogo|jogos|jogadores|boardgame|boardgames|board\s*games?|tabuleiro|manual|regras|joga|jogar|jogamos|cartas|partida|expansao)\b"
)

PARTIAL_CANDIDATE_PATTERN = re.compile(
    r"\b(?:board\s*games?|boardgames?|jogos?(?:\s+de\s+tabuleiro)?|manua(?:l|is)|regras|joga|jogar|jogamos|sobre|conhece|partida)\s+"
    r"(?:(?:o|a|os|as|do|da|dos|das|de|no|na|nos|nas|sobre|para|pro|pra)\s+)*"
    r"([a-z0-9]+(?:\s+[a-z0-9]+){0,4})"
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
        self._full_title_keys: List[str] = []
        for record in records:
            if not record.source.startswith(BOARDGAME_SOURCE_PREFIX) or not record.book_title:
                continue
            display = record.book_title.split(" - ")[0].strip()
            for name in self._title_variants(display):
                key = normalize_title(name)
                if not self._is_indexable(key) or (name != display and len(key) < MIN_ALIAS_LENGTH):
                    continue
                if key not in self._sources_by_key and name == display:
                    self._full_title_keys.append(key)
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

    def search(self, term: str, limit: int = MAX_PARTIAL_MATCHES) -> List[str]:
        needle = normalize_title(term)
        if len(needle) < MIN_PARTIAL_WORD_LENGTH or needle in PARTIAL_STOP_WORDS:
            return []
        matches = [key for key in self._full_title_keys if f" {needle} " in f" {key} "]
        matches.sort(key=lambda key: (len(key), key))
        return [self._display_by_key[key] for key in matches[:limit]]

    def find_in_text(self, text: str) -> Optional[str]:
        normalized = f" {normalize_title(text)} "
        has_cue = GAME_CUE_PATTERN.search(normalized) is not None
        for key in self._keys_by_length:
            if f" {key} " not in normalized:
                continue
            if " " in key or has_cue:
                return self._display_by_key[key]
        if has_cue:
            return self._find_partial_in_text(normalized)
        return None

    def _find_partial_in_text(self, normalized: str) -> Optional[str]:
        for match in PARTIAL_CANDIDATE_PATTERN.finditer(normalized):
            for word in match.group(1).split():
                if len(word) < MIN_PARTIAL_WORD_LENGTH or word in PARTIAL_STOP_WORDS:
                    continue
                matches = self.search(word, limit=MAX_PARTIAL_MATCHES + 1)
                if 0 < len(matches) <= MAX_PARTIAL_MATCHES:
                    return word.capitalize()
        return None

    def resolve(self, title: str) -> Optional[str]:
        key = normalize_title(title)
        if key in self._display_by_key:
            return self._display_by_key[key]
        matches = get_close_matches(key, self._keys_by_length, n=1, cutoff=FUZZY_TITLE_CUTOFF)
        if matches:
            return self._display_by_key[matches[0]]
        return title if self.search(title) else None

    def sources_for(self, title: Optional[str]) -> List[str]:
        if not title:
            return []
        key = normalize_title(title)
        if key in self._sources_by_key:
            return list(self._sources_by_key[key])
        sources: List[str] = []
        for match in self.search(title):
            sources.extend(self._sources_by_key[normalize_title(match)])
        return sources

    def filter_for(self, title: Optional[str]) -> Optional[dict]:
        resolved = self.resolve(title) if title else None
        sources = self.sources_for(resolved)
        return {"source": {"$in": sources}} if sources else None

    def resolve_any(self, candidates: Iterable[str]) -> Optional[str]:
        for candidate in candidates:
            if not candidate:
                continue
            for variant in self._title_variants(candidate):
                key = normalize_title(variant)
                if key in self._display_by_key:
                    return self._display_by_key[key]
        for candidate in candidates:
            if not candidate:
                continue
            resolved = self.resolve(candidate)
            if resolved and self.sources_for(resolved):
                return resolved
        return None

    def register_aliases(self, candidates: Iterable[str]) -> Optional[str]:
        candidate_list = [c.strip() for c in candidates if c and c.strip()]
        canonical = self.resolve_any(candidate_list)
        if not canonical:
            return None
        sources = self.sources_for(canonical)
        if not sources:
            return None
        added = False
        for alias in candidate_list:
            for variant in self._title_variants(alias):
                key = normalize_title(variant)
                if not self._is_indexable(key) or key in self._sources_by_key:
                    continue
                self._sources_by_key[key] = list(sources)
                self._display_by_key[key] = canonical
                added = True
        if added:
            self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)
        return canonical
