from collections import Counter
from dataclasses import dataclass
from difflib import get_close_matches
import json
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple
import unicodedata

from app.services.semantic_nlp import (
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

LUDOPEDIA_LOCAL_PDF_ID_PATTERN = re.compile(r"(?:_|^temp_)(\d{5,7})\.pdf$", re.IGNORECASE)
TES_LOCAL_PDF_PATTERN = re.compile(r"^tes_(?:rulebook|tutorial).*\.pdf$", re.IGNORECASE)
LEADING_ARTICLE_PATTERN = re.compile(r"^(?:the|o|a|os|as)\s+", re.IGNORECASE)

GENERIC_TITLE_WORDS = {
    "regras", "regra", "manual", "jogo", "jogos", "cartas", "carta", "dados", "dado", "guerra", "aventura",
    "aventuras", "mesa", "rpg", "monstros", "monstro", "dragoes", "dragao", "magia", "magias", "combate",
    "batalha", "heroi", "herois", "reino", "reinos", "cidade", "castelo", "floresta", "mundo", "tempo",
    "turno", "rodada", "pontos", "vitoria", "expansao", "edicao", "classico", "familia", "party", "quiz",
    "quando", "nada", "acho", "terra", "historia", "masmorra", "portal", "chaves", "ritual", "talento",
    "board", "game", "games", "boardgame", "boardgames", "tabuleiro", "tabulero", "the", "set",
}

PARTIAL_STOP_WORDS = GENERIC_TITLE_WORDS | {
    "o", "a", "os", "as", "do", "da", "dos", "das", "de", "d", "no", "na", "nos", "nas", "um", "uma", "uns", "umas",
    "of", "and", "in", "on", "at", "to", "for", "edition", "second", "first", "third",
    "quais", "quantos", "sobre", "manuais", "livro", "livros", "partida", "jogar", "jogamos", "joga",
    "conhece", "manja", "existe", "existem", "ignis", "forja", "mestre", "personagem", "personagens",
    "ficha", "fichas", "funciona", "preparacao", "pontuacao", "versao", "ingles", "vamos", "quero", "queria",
    "esquece", "manter", "basico", "basica", "desse", "dessa", "deste", "desta", "nesse", "nessa", "neste", "nesta",
    "daquele", "daquela", "naquele", "naquela", "aquele", "aquela", "esse", "essa", "este", "esta", "isso",
    "ele", "ela", "eles", "elas", "voce", "vc", "tu", "tem", "sabe", "chama", "chamado", "verdade", "nome",
    "outro", "outra", "outros", "outras", "mesmo", "mesma", "agora", "antes", "depois", "ainda", "tambem", "tbm", "tb",
    "muito", "pouco", "todos", "todas", "algum", "alguma", "nenhum", "nenhuma", "preciso", "ajuda", "explica",
    "explicar", "mostrar", "mostra", "saber", "sabem", "tenho", "tinha", "estou", "estava", "fazer", "feito",
    "posso", "podem", "falar", "fala", "falando", "entao", "porque", "onde", "quem", "qual", "como", "necromancia",
    "atributo", "atributos", "pericia", "pericias", "habilidade", "habilidades", "classe", "classes",
    "iniciativa", "movimento", "descanso", "ataque", "defesa", "para", "pra", "pro", "com", "sem", "por",
}

GAME_CUE_PATTERN = re.compile(
    r"\b(?:jogo|jogos|jogadores|boardgame|boardgames|board\s*games?|tabuleiro|manual|manuais|regras?|joga|jogar|jogamos|"
    r"cartas|partida|expansao|chama|chamado|verdade\s+e|nome\s+(?:dele\s+|do\s+jogo\s+)?e|quis\s+dizer|quero\s+dizer|falando\s+d[eo])\b"
)

PARTIAL_CANDIDATE_PATTERN = re.compile(
    r"\b(?:board\s*games?|boardgames?|jogos?(?:\s+de\s+tabuleiro)?|manua(?:l|is)|regras?|joga|jogar|jogamos|sobre|conhece|partida|"
    r"chama|chamado|verdade\s+e|nome\s+(?:dele\s+|do\s+jogo\s+)?e|quis\s+dizer|quero\s+dizer|falando)\s+"
    r"(?:(?:o|a|os|as|do|da|dos|das|de|no|na|nos|nas|sobre|para|pro|pra|um|uma)\s+)*"
    r"([a-z0-9]+(?:\s+[a-z0-9]+){0,6})"
)

INVERTED_PARTIAL_CANDIDATE_PATTERN = re.compile(
    r"^([a-z0-9]+(?:\s+[a-z0-9]+){0,3})\s+(?:quais|que|quantos)\s+(?:board\s*games?|boardgames?|jogos?(?:\s+de\s+tabuleiro)?|manua(?:l|is))\b"
)

_CACHED_LUDOPEDIA_GAMES_BY_ID: Optional[Dict[str, str]] = None


def load_ludopedia_games_by_id(catalog_path: Optional[Path] = None) -> Dict[str, str]:
    global _CACHED_LUDOPEDIA_GAMES_BY_ID
    if catalog_path is None and _CACHED_LUDOPEDIA_GAMES_BY_ID is not None:
        return _CACHED_LUDOPEDIA_GAMES_BY_ID
    target = catalog_path or (Path(__file__).resolve().parent.parent / "ludopedia_regras.json")
    mapping: Dict[str, str] = {}
    if target.exists():
        try:
            entries = json.loads(target.read_text(encoding="utf-8"))
            if isinstance(entries, list):
                for entry in entries:
                    if isinstance(entry, dict) and entry.get("id") and entry.get("game"):
                        mapping[str(entry["id"])] = str(entry["game"]).strip()
        except Exception:
            mapping = {}
    if catalog_path is None:
        _CACHED_LUDOPEDIA_GAMES_BY_ID = mapping
    return mapping


def normalize_title(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    ascii_text = "".join(char for char in decomposed if not unicodedata.combining(char)).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text)).strip()


def has_distinctive_title_word(words: Iterable[str]) -> bool:
    return any(len(word) >= 4 and word not in PARTIAL_STOP_WORDS for word in words)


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
    def __init__(
        self,
        records: Iterable[SourceRecord],
        ludopedia_games_by_id: Optional[Dict[str, str]] = None,
    ) -> None:
        record_list = list(records)
        self._sources_by_key: Dict[str, List[str]] = {}
        self._display_by_key: Dict[str, str] = {}
        self._full_title_keys: List[str] = []
        self._phonetic_to_key: Dict[str, str] = {}
        self._trigram_postings: Dict[str, List[str]] = {}

        needs_local_pdf_bridge = any(
            not rec.source.startswith(BOARDGAME_SOURCE_PREFIX)
            and (LUDOPEDIA_LOCAL_PDF_ID_PATTERN.search(rec.source) or TES_LOCAL_PDF_PATTERN.search(rec.source))
            for rec in record_list
        )
        catalog_map = (
            ludopedia_games_by_id
            if ludopedia_games_by_id is not None
            else (load_ludopedia_games_by_id() if needs_local_pdf_bridge else {})
        )

        for record in record_list:
            display = self._resolve_record_display_title(record, catalog_map)
            if not display:
                continue
            is_primary_pt_manual = bool(
                record.book_title and any(tag in record.book_title.lower() for tag in ("livro de regras", "manual", "tutorial"))
            )
            for variant_name, preferred_display in self._title_variants(display):
                key = normalize_title(variant_name)
                if not self._is_indexable(key) or (variant_name != display and len(key) < MIN_ALIAS_LENGTH):
                    continue
                is_new_key = key not in self._sources_by_key
                if is_new_key and variant_name == display:
                    self._full_title_keys.append(key)
                bucket = self._sources_by_key.setdefault(key, [])
                if record.source not in bucket:
                    if is_primary_pt_manual and not record.source.startswith(BOARDGAME_SOURCE_PREFIX):
                        bucket.insert(0, record.source)
                    else:
                        bucket.append(record.source)
                if key not in self._display_by_key or (
                    len(preferred_display) > len(self._display_by_key[key]) and variant_name != display and " " in variant_name
                ):
                    self._display_by_key.setdefault(key, preferred_display)
                if is_new_key:
                    self._index_key_features(key)
        self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)

    @staticmethod
    def _resolve_record_display_title(record: SourceRecord, catalog_map: Dict[str, str]) -> Optional[str]:
        if record.source.startswith(BOARDGAME_SOURCE_PREFIX) and record.book_title:
            return record.book_title.split(" - ")[0].strip() or None
        id_match = LUDOPEDIA_LOCAL_PDF_ID_PATTERN.search(record.source)
        if id_match and catalog_map:
            mapped_game = catalog_map.get(id_match.group(1))
            if mapped_game:
                return mapped_game
        if TES_LOCAL_PDF_PATTERN.search(record.source):
            return "The Elder Scrolls: Betrayal of the Second Era"
        return None

    def _index_key_features(self, key: str) -> None:
        phon = phonetic_key(key)
        if len(phon) >= 4 and phon not in self._phonetic_to_key:
            self._phonetic_to_key[phon] = key
        seen_grams: Set[str] = set(char_ngrams(key, (3,)))
        for gram in seen_grams:
            self._trigram_postings.setdefault(gram, []).append(key)

    @staticmethod
    def _title_variants(display: str) -> List[Tuple[str, str]]:
        variants: List[Tuple[str, str]] = [(display, display)]
        seen = {display.lower()}

        def add_variant(name: str, canonical: str) -> None:
            cleaned = name.strip(" -–—:()")
            if not cleaned or cleaned.lower() in seen:
                return
            seen.add(cleaned.lower())
            variants.append((cleaned, canonical))

        for separator in (":", "(", " – ", " — "):
            if separator in display:
                parts = [part.strip() for part in display.split(separator) if part.strip()]
                if parts:
                    prefix = parts[0]
                    add_variant(prefix, prefix if " " not in prefix else display)
                for tail in parts[1:]:
                    tail_clean = tail.split(")")[0].strip()
                    tail_words = normalize_title(tail_clean).split()
                    if len(tail_words) >= 2 and has_distinctive_title_word(tail_words):
                        add_variant(tail_clean, display)

        paren_match = re.search(r"\(([^()]{4,60})\)", display)
        if paren_match:
            inner = paren_match.group(1).strip()
            add_variant(inner, inner)

        snapshot = list(variants)
        for variant_name, canonical in snapshot:
            stripped = LEADING_ARTICLE_PATTERN.sub("", variant_name).strip()
            if stripped and stripped != variant_name and len(normalize_title(stripped)) >= 6:
                add_variant(stripped, canonical)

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

    def _fuzzy_match_key(
        self,
        raw_query: str,
        embeddings: Optional[Any] = None,
        cutoff: float = FUZZY_TITLE_CUTOFF,
    ) -> Optional[str]:
        key = normalize_title(raw_query)
        words = key.split()
        if len(key) < MIN_TITLE_LENGTH or not has_distinctive_title_word(words):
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

        distinctive_query_words = [w for w in words if len(w) >= 4 and w not in PARTIAL_STOP_WORDS]
        scored: List[Tuple[str, float]] = []
        for cand_key in candidates:
            cand_distinctive = [w for w in cand_key.split() if len(w) >= 4 and w not in PARTIAL_STOP_WORDS]
            if distinctive_query_words and cand_distinctive:
                best_word_sim = max(
                    string_similarity(qw, cw) for qw in distinctive_query_words for cw in cand_distinctive
                )
                if best_word_sim < 0.72:
                    continue
            direct_sim = string_similarity(key, cand_key)
            reordered_sim = token_order_invariant_similarity(key, cand_key) if " " in key and " " in cand_key else 0.0
            best_sim = max(direct_sim, 0.96 * reordered_sim)
            if best_sim >= cutoff:
                scored.append((cand_key, best_sim))

        if not scored:
            return None
        scored.sort(key=lambda pair: (pair[1], len(self._sources_by_key.get(pair[0], ()))), reverse=True)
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
        seen_displays: List[str] = []
        for key in matches:
            disp = self._display_by_key[key]
            if disp not in seen_displays:
                seen_displays.append(disp)
            if len(seen_displays) >= limit:
                break
        return seen_displays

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
        best_key: Optional[str] = None
        best_score = 0.0
        for match in PARTIAL_CANDIDATE_PATTERN.finditer(normalized):
            raw_words = [w for w in match.group(1).split() if w]
            for start_idx in range(len(raw_words)):
                if raw_words[start_idx] in PARTIAL_STOP_WORDS:
                    continue
                sub_words = raw_words[start_idx:]
                for span_len in range(min(len(sub_words), 6), 0, -1):
                    window = sub_words[:span_len]
                    while window and window[-1] in {"o", "a", "os", "as", "do", "da", "de", "no", "na", "ai", "aqui"}:
                        window.pop()
                    if not window or not has_distinctive_title_word(window):
                        continue
                    span = " ".join(window)
                    if len(span) < MIN_TITLE_LENGTH:
                        continue
                    cutoff = 0.78 if len(window) >= 2 else 0.85
                    matched_key = self._fuzzy_match_key(span, embeddings=embeddings, cutoff=cutoff)
                    if matched_key:
                        score = max(
                            string_similarity(span, matched_key),
                            0.96 * token_order_invariant_similarity(span, matched_key) if " " in span else 0.0,
                        )
                        if score > best_score:
                            best_score = score
                            best_key = matched_key
        return self._display_by_key[best_key] if best_key else None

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
        matched_key = self._fuzzy_match_key(title, cutoff=0.80)
        if matched_key and matched_key in self._sources_by_key:
            return list(self._sources_by_key[matched_key])
        sources: List[str] = []
        for match in self.search(title):
            for src in self._sources_by_key.get(normalize_title(match), ()):
                if src not in sources:
                    sources.append(src)
        return sources

    def filter_for(self, title: Optional[str]) -> Optional[dict]:
        resolved = self.resolve(title) if title else None
        sources = self.sources_for(resolved)
        return {"source": {"$in": sources}} if sources else None

    def resolve_any(self, candidates: Iterable[str]) -> Optional[str]:
        for candidate in candidates:
            if not candidate:
                continue
            for variant_name, _ in self._title_variants(candidate):
                key = normalize_title(variant_name)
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
            for variant_name, _ in self._title_variants(alias):
                key = normalize_title(variant_name)
                if not self._is_indexable(key) or key in self._sources_by_key:
                    continue
                self._sources_by_key[key] = list(sources)
                self._display_by_key[key] = canonical
                self._index_key_features(key)
                added = True
        if added:
            self._keys_by_length = sorted(self._sources_by_key, key=len, reverse=True)
        return canonical
