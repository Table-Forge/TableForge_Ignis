from collections import Counter
from dataclasses import dataclass
from difflib import get_close_matches
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import unicodedata

from services.semantic_nlp import (
    char_ngrams,
    normalize_colloquial_pt,
    phonetic_key,
    rank_candidates_semantically,
    string_similarity,
)

BOARDGAME_SOURCE_PREFIX = "ludopedia_"
BOARDGAME_CATEGORIES = ["Regras", "Regras Traduzidas"]
MIN_TITLE_LENGTH = 4
MIN_ALIAS_LENGTH = 5
MIN_PARTIAL_WORD_LENGTH = 5
MAX_PARTIAL_MATCHES = 12
FUZZY_TITLE_CUTOFF = 0.76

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
    r"\b(?:jogo|jogos|jogadores|boardgame|boardgames|board\s*games?|tabuleiro|manual|manuais|regras?|joga|jogar|jogamos|cartas|partida|expansao)\b"
)

PARTIAL_CANDIDATE_PATTERN = re.compile(
    r"\b(?:board\s*games?|boardgames?|jogos?(?:\s+de\s+tabuleiro)?|manua(?:l|is)|regras?|joga|jogar|jogamos|sobre|conhece|partida)\s+"
    r"(?:(?:o|a|os|as|do|da|dos|das|de|no|na|nos|nas|sobre|para|pro|pra)\s+)*"
    r"([a-z0-9]+(?:\s+[a-z0-9]+){0,5})"
)

INVERTED_PARTIAL_CANDIDATE_PATTERN = re.compile(
    r"^([a-z0-9]+(?:\s+[a-z0-9]+){0,3})\s+(?:quais|que|quantos)\s+(?:board\s*games?|boardgames?|jogos?(?:\s+de\s+tabuleiro)?|manua(?:l|is))\b"
)


def normalize_title(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(char for char in decomposed if not unicodedata.combining(char)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text)).strip()


def token_order_invariant_similarity(left: str, right: str) -> float:
    left_tokens = sorted(tok for tok in left.split() if len(tok) >= 2)
    right_tokens = sorted(tok for tok in right.split() if len(tok) >= 2)
    if not left_tokens or not right_tokens:
        return 0.0
    return string_similarity(" ".join(left_tokens), " ".join(right_tokens))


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
        self._phonetic_to_key: Dict[str, str] = {}
        self._trigram_postings: Dict[str, List[str]] = {}
        for record in records:
            if not record.source.startswith(BOARDGAME_SOURCE_PREFIX) or not record.book_title:
                continue
            display = record.book_title.split(" - ")[0].strip()
            for name in self._title_variants(display):
                key = normalize_title(name)
                if not self._is_indexable(key) or (name != display and len(key) < MIN_ALIAS_LENGTH):
                    continue
                is_new_key = key not in self._sources_by_key
                if is_new_key and name == display:
                    self._full_title_keys.append(key)
                self._sources_by_key.setdefault(key, []).append(record.source)
                self._display_by_key.setdefault(key, name)
                if is_new_key:
                    self._index_key_features(key)
        self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)

    def _index_key_features(self, key: str) -> None:
        phon = phonetic_key(key)
        if len(phon) >= 4 and phon not in self._phonetic_to_key:
            self._phonetic_to_key[phon] = key
        seen_grams: Set[str] = set(char_ngrams(key, (3,)))
        for gram in seen_grams:
            self._trigram_postings.setdefault(gram, []).append(key)

    @staticmethod
    def _title_variants(display: str) -> List[str]:
        variants = [display]
        for separator in (":", "(", " – ", " — "):
            prefix = display.split(separator)[0].strip()
            if prefix and prefix != display and prefix not in variants:
                variants.append(prefix)
        paren_match = re.search(r"\(([^()]{4,60})\)", display)
        if paren_match:
            inner = paren_match.group(1).strip()
            if inner and inner not in variants:
                variants.append(inner)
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

    def _trigram_candidates(self, query_key: str, limit: int = 25) -> List[str]:
        grams = set(char_ngrams(query_key, (3,)))
        if not grams:
            return []
        counts: Counter[str] = Counter()
        for gram in grams:
            for candidate_key in self._trigram_postings.get(gram, ()):
                counts[candidate_key] += 1
        if not counts:
            return []
        return [key for key, _ in counts.most_common(limit)]

    def _fuzzy_match_key(self, raw_query: str, embeddings: Optional[Any] = None, cutoff: float = FUZZY_TITLE_CUTOFF) -> Optional[str]:
        key = normalize_title(raw_query)
        if len(key) < MIN_TITLE_LENGTH or all(w in PARTIAL_STOP_WORDS for w in key.split()):
            return None
        if key in self._display_by_key:
            return key
        phon = phonetic_key(key)
        if phon and phon in self._phonetic_to_key:
            return self._phonetic_to_key[phon]

        candidates = self._trigram_candidates(key, limit=25)
        if not candidates:
            close = get_close_matches(key, self._keys_by_length, n=3, cutoff=cutoff)
            return close[0] if close else None

        scored: List[Tuple[str, float]] = []
        for cand_key in candidates:
            direct_sim = string_similarity(key, cand_key)
            reordered_sim = token_order_invariant_similarity(key, cand_key) if " " in key and " " in cand_key else 0.0
            best_sim = max(direct_sim, 0.96 * reordered_sim)
            if best_sim >= cutoff:
                scored.append((cand_key, best_sim))

        if not scored:
            return None
        scored.sort(key=lambda pair: pair[1], reverse=True)
        if embeddings is not None and len(scored) > 1 and scored[0][1] < 0.91:
            reranked = rank_candidates_semantically(
                raw_query,
                [(cand_key, self._display_by_key[cand_key]) for cand_key, _ in scored[:8]],
                embeddings=embeddings,
            )
            if reranked:
                return reranked[0][0]
        return scored[0][0]

    def search(self, term: str, limit: int = MAX_PARTIAL_MATCHES) -> List[str]:
        needle = normalize_title(term)
        if len(needle) < MIN_PARTIAL_WORD_LENGTH or needle in PARTIAL_STOP_WORDS:
            return []
        matches = [key for key in self._full_title_keys if f" {needle} " in f" {key} "]
        if not matches:
            fuzzy_needle = self._fuzzy_match_key(needle, cutoff=0.82)
            if fuzzy_needle:
                matches = [key for key in self._full_title_keys if fuzzy_needle == key or f" {fuzzy_needle} " in f" {key} "]
        matches.sort(key=lambda key: (len(key), key))
        return [self._display_by_key[key] for key in matches[:limit]]

    def find_in_text(self, text: str, embeddings: Optional[Any] = None) -> Optional[str]:
        colloquial = normalize_colloquial_pt(text)
        for candidate_text in (normalize_title(text), normalize_title(colloquial)):
            normalized = f" {candidate_text} "
            has_cue = GAME_CUE_PATTERN.search(normalized) is not None
            for key in self._keys_by_length:
                if f" {key} " not in normalized:
                    continue
                if " " in key or has_cue:
                    return self._display_by_key[key]
            if has_cue:
                fuzzy_hit = self._find_fuzzy_span_in_text(normalized, embeddings=embeddings)
                if fuzzy_hit:
                    return fuzzy_hit
                partial_hit = self._find_partial_in_text(normalized)
                if partial_hit:
                    return partial_hit
        return None

    def _find_fuzzy_span_in_text(self, normalized: str, embeddings: Optional[Any] = None) -> Optional[str]:
        for match in PARTIAL_CANDIDATE_PATTERN.finditer(normalized):
            words = [w for w in match.group(1).split() if w]
            while words and words[0] in PARTIAL_STOP_WORDS:
                words.pop(0)
            if not words:
                continue
            for span_len in range(min(len(words), 5), 0, -1):
                span = " ".join(words[:span_len])
                if len(span) < MIN_TITLE_LENGTH or all(w in PARTIAL_STOP_WORDS for w in words[:span_len]):
                    continue
                cutoff = 0.78 if span_len >= 2 else 0.83
                matched_key = self._fuzzy_match_key(span, embeddings=embeddings, cutoff=cutoff)
                if matched_key:
                    return self._display_by_key[matched_key]
        return None

    def _find_partial_in_text(self, normalized: str) -> Optional[str]:
        stripped = normalized.strip()
        candidate_spans = [m.group(1) for m in PARTIAL_CANDIDATE_PATTERN.finditer(normalized)]
        inv_match = INVERTED_PARTIAL_CANDIDATE_PATTERN.search(stripped)
        if inv_match:
            candidate_spans.append(inv_match.group(1))
        for span in candidate_spans:
            for word in span.split():
                if len(word) < MIN_PARTIAL_WORD_LENGTH or word in PARTIAL_STOP_WORDS:
                    continue
                matches = self.search(word, limit=MAX_PARTIAL_MATCHES + 1)
                if 0 < len(matches) <= MAX_PARTIAL_MATCHES:
                    return word.capitalize()
        return None

    def resolve(self, title: str, embeddings: Optional[Any] = None) -> Optional[str]:
        matched_key = self._fuzzy_match_key(title, embeddings=embeddings, cutoff=FUZZY_TITLE_CUTOFF)
        if matched_key:
            return self._display_by_key[matched_key]
        return title if self.search(title) else None

    def sources_for(self, title: Optional[str]) -> List[str]:
        if not title:
            return []
        key = normalize_title(title)
        if key in self._sources_by_key:
            return list(self._sources_by_key[key])
        matched_key = self._fuzzy_match_key(title, cutoff=0.82)
        if matched_key and matched_key in self._sources_by_key:
            return list(self._sources_by_key[matched_key])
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
                self._index_key_features(key)
                added = True
        if added:
            self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)
        return canonical
