from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from typing import Any, Dict, Iterable, List, Optional, Tuple
import unicodedata

from app.services.semantic_nlp import (
    normalize_colloquial_pt,
    phonetic_key,
    rank_candidates_semantically,
    string_similarity,
)


@dataclass(frozen=True)
class SystemRule:
    key: str
    question_pattern: "re.Pattern[str]"
    source_pattern: "re.Pattern[str]"


def _rule(key: str, question_regex: str, source_regex: str) -> SystemRule:
    return SystemRule(key, re.compile(question_regex, re.IGNORECASE), re.compile(source_regex, re.IGNORECASE))


SYSTEM_RULES: List[SystemRule] = [
    _rule(
        "dnd5e",
        r"\b(d ?& ?d|dnd|dungeons?\s*(&|and|e)\s*dragons?|5e|5\.5e|5\.24|one ?dnd|one ?d ?& ?d|quinta edicao|5a edicao|dnd ?2024|d ?& ?d ?2024|curse of strahd|maldicao de strahd|strahd|barovia|phandelver|waterdeep|icewind dale|avernus|baldur'?s gate|faerun|sword coast)\b",
        r"dnd|d&d|5etools|xanathar|tasha|open5e",
    ),
    _rule("dnd4e", r"\b(d ?& ?d ?4e|dnd ?4e|4e|quarta edicao|forgotten realms)\b", r"dd-4e"),
    _rule("pathfinder", r"\b(pathfinder|pf2e?|pf1|pathfinder 2|golarion)\b", r"pathfinder|pf2e"),
    _rule("starfinder", r"\bstarfinder\b", r"starfinder"),
    _rule("cthulhu", r"\b(cthulhu|cthullu|cutulu|ctulu|kthulu|coc|coc ?7e?|chamado de cthulhu|call of cthulhu|arkham|nyarlathotep)\b", r"cthulhu|cthullu|chamado"),
    _rule("tormenta", r"\b(tormenta|tormenta ?20|t20|trpg|arton)\b", r"tormenta|rpgmythos_trpg"),
    _rule("gurps", r"\bgurps\b", r"gurps"),
    _rule("warhammer", r"warhammer|\b40k\b|only war|\bwfrp\b", r"warhammer"),
    _rule("vampire", r"\b(vampir[oe]|masquerade|mascara|world of darkness|mundo das trevas|v5|vtm|camarilla)\b", r"rpgmythos_vam|rpgmythos_tmda|vampir"),
    _rule("werewolf", r"\b(lobisomem|werewolf|apocalypse|apocalipse|wta|garou)\b", r"rpgmythos_lob|lobisomem|werewolf"),
    _rule("cyberpunk", r"\b(cyberpunk|cyberpunk ?2020|cyberpunk ?red|cpred|night city)\b", r"cyberpunk"),
    _rule("cityofmist", r"city of mist", r"city.of.mist|city-of-mist"),
    _rule("avatar", r"avatar legends|\bavatar\b", r"avatar"),
    _rule("starwars", r"star ?wars", r"star.?wars"),
    _rule("witcher", r"witcher", r"witcher"),
    _rule("fallout", r"fallout", r"fallout"),
    _rule("alien", r"\balien\b", r"alien"),
    _rule("mutants", r"mutantes|mutants|malfeitores|masterminds", r"mutantes|mutants"),
    _rule("blades", r"blades in the dark|\bblades\b", r"blades"),
    _rule("dungeonworld", r"dungeon world", r"dungeon.?world"),
    _rule("lancer", r"\blancer\b", r"lancer"),
    _rule("warcraft", r"warcraft", r"warcraft"),
    _rule("besm", r"\bbesm\b", r"besm"),
    _rule("rpgquest", r"rpg ?quest", r"rpgquest"),
    _rule("13thage", r"13th age|13\s*age", r"13th_?age|combatrules|characterrules"),
    _rule("savage", r"\b(savage worlds?|swade)\b", r"savage"),
    _rule("morkborg", r"\b(mork borg|morkborg)\b", r"mork|borg"),
    _rule("fabula", r"\b(fabula ultima|fabula)\b", r"fabula"),
    _rule("fightingfantasy", r"\b(fighting fantasy|aventuras fantasticas)\b", r"fighting fantasy|aventuras fantasticas"),
    _rule("fate", r"\b(fate|fate core|fate acelerado|fate accelerated)\b", r"fate.core|fate-srd"),
    _rule("cairn", r"\bcairn\b", r"cairnrpg"),
    _rule("mouseguard", r"\bmouse ?guard\b", r"mouse.?guard"),
    _rule("kidsonbikes", r"\b(kids on bikes|kids on brooms)\b", r"kids.on.b"),
    _rule("horadeaventura", r"\b(hora de aventura|adventure time)\b", r"hora-de-aventura"),
]

FUZZY_ALIASES: Dict[str, List[str]] = {
    "dnd5e": ["dungeons and dragons", "dungeons e dragons", "dungeons dragons", "curse of strahd", "maldicao de strahd"],
    "pathfinder": ["pathfinder"],
    "starfinder": ["starfinder"],
    "cthulhu": ["cthulhu", "chamado de cthulhu", "call of cthulhu"],
    "tormenta": ["tormenta", "tormenta 20"],
    "warhammer": ["warhammer"],
    "vampire": ["vampiro a mascara", "vampire masquerade", "masquerade"],
    "werewolf": ["lobisomem", "werewolf"],
    "cyberpunk": ["cyberpunk"],
    "cityofmist": ["city of mist"],
    "avatar": ["avatar legends"],
    "starwars": ["star wars"],
    "witcher": ["the witcher", "witcher"],
    "fallout": ["fallout rpg"],
    "mutants": ["mutantes", "malfeitores", "mutantes e malfeitores"],
    "blades": ["blades in the dark"],
    "dungeonworld": ["dungeon world"],
    "warcraft": ["warcraft"],
    "rpgquest": ["rpgquest", "rpg quest"],
    "13thage": ["13th age"],
    "savage": ["savage worlds"],
    "morkborg": ["mork borg"],
    "fabula": ["fabula ultima"],
    "fightingfantasy": ["fighting fantasy", "aventuras fantasticas"],
    "fate": ["fate core", "fate acelerado"],
    "mouseguard": ["mouse guard"],
    "kidsonbikes": ["kids on bikes", "kids on brooms"],
    "horadeaventura": ["hora de aventura"],
}

COMMON_PT_FALSE_FRIENDS = {
    "aline",
    "fato",
    "fatos",
    "falou",
    "falar",
    "falei",
    "lancar",
    "lanca",
    "lancou",
    "lance",
    "ali",
    "fada",
    "fadas",
    "tormento",
    "vampiros",
    "mutante",
    "aventura",
    "aventuras",
    "fantastica",
    "fantasticas",
    "adventure game",
    "adventure games",
    "hora da aventura",
}

FUZZY_MIN_RATIO = 0.78

SYSTEM_DISPLAY_NAMES: Dict[str, str] = {
    "dnd5e": "D&D 5e",
    "pathfinder": "Pathfinder",
    "starfinder": "Starfinder",
    "cthulhu": "Call of Cthulhu",
    "tormenta": "Tormenta 20",
    "gurps": "GURPS",
    "warhammer": "Warhammer",
    "vampire": "Vampiro: A Máscara",
    "werewolf": "Lobisomem: O Apocalipse",
    "cyberpunk": "Cyberpunk",
    "cityofmist": "City of Mist",
    "avatar": "Avatar Legends",
    "starwars": "Star Wars RPG",
    "witcher": "The Witcher RPG",
    "fallout": "Fallout RPG",
    "alien": "Alien RPG",
    "mutants": "Mutantes & Malfeitores",
    "blades": "Blades in the Dark",
    "dungeonworld": "Dungeon World",
    "lancer": "Lancer",
    "warcraft": "Warcraft RPG",
    "besm": "BESM",
    "rpgquest": "RPGQuest",
    "13thage": "13th Age",
    "savage": "Savage Worlds",
    "morkborg": "Mörk Borg",
    "fabula": "Fabula Ultima",
    "fightingfantasy": "Fighting Fantasy",
    "dnd4e": "D&D 4e",
    "fate": "Fate",
    "cairn": "Cairn",
    "mouseguard": "Mouse Guard",
    "kidsonbikes": "Kids on Bikes",
    "horadeaventura": "Hora de Aventura RPG",
}

NEGATION_CLAUSE_PATTERN = re.compile(
    r"\b(nao\s+e|nao\s+era|nao\s+seria|nao\s+estou\s+falando|nao\s+to\s+falando|nao\s+quero|esquece\s+o|esquece\s+a|tira\s+o|sem\s+ser|alem\s+de|fora|nem|nada\s+de|ao\s+inves\s+de)\b",
    re.IGNORECASE,
)


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def load_distinct_sources(chroma_dir: Path) -> List[str]:
    database = chroma_dir / "chroma.sqlite3"
    if not database.exists():
        return []
    connection = sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True)
    try:
        rows = connection.execute(
            "SELECT DISTINCT string_value FROM embedding_metadata WHERE key = 'source' AND string_value IS NOT NULL"
        )
        return [row[0] for row in rows]
    finally:
        connection.close()


class SystemCatalog:
    def __init__(self, sources: Iterable[str]) -> None:
        source_list = list(sources)
        self._sources_by_system: Dict[str, List[str]] = {
            rule.key: [source for source in source_list if rule.source_pattern.search(source)]
            for rule in SYSTEM_RULES
        }
        self._phonetic_aliases: List[Tuple[str, str, str, int]] = []
        for system_key, aliases in FUZZY_ALIASES.items():
            for alias in aliases:
                self._phonetic_aliases.append((system_key, alias, phonetic_key(alias), len(alias.split())))

    @property
    def system_count(self) -> int:
        return sum(1 for sources in self._sources_by_system.values() if sources)

    def _is_match_negated(self, text: str, match_start: int) -> bool:
        prefix = text[:match_start]
        clause = re.split(r"[,;.\n]|\b(mas\s+tambem|e\s+sim|mas\s+sim|mas|porem|contudo|todavia)\b", prefix)[-1]
        if NEGATION_CLAUSE_PATTERN.search(clause) is not None:
            return True
        return NEGATION_CLAUSE_PATTERN.search(normalize_colloquial_pt(clause)) is not None

    def _prepare_texts(self, question: str) -> Tuple[str, str]:
        raw_norm = strip_accents(question.lower())
        colloquial_norm = normalize_colloquial_pt(question)
        return raw_norm, colloquial_norm

    def detect(self, question: str, embeddings: Optional[Any] = None) -> Optional[str]:
        raw_norm, colloquial_norm = self._prepare_texts(question)
        for text in (raw_norm, colloquial_norm):
            for rule in SYSTEM_RULES:
                for match in rule.question_pattern.finditer(text):
                    if not self._is_match_negated(text, match.start()):
                        return rule.key
        return self._detect_fuzzy(colloquial_norm, negated=False, embeddings=embeddings)

    def _detect_fuzzy(self, normalized: str, negated: bool = False, embeddings: Optional[Any] = None) -> Optional[str]:
        words = [(match.group(0), match.start()) for match in re.finditer(r"[a-z0-9&]+", normalized)]
        if not words:
            return None
        scored_hits: List[Tuple[str, float, str]] = []
        for system_key, alias, alias_phon, alias_words in self._phonetic_aliases:
            min_win = max(1, alias_words - 1) if alias_words >= 3 else alias_words
            max_win = alias_words + 1 if alias_words >= 2 else 1
            for size in range(min_win, max_win + 1):
                if size > len(words):
                    continue
                for index in range(len(words) - size + 1):
                    window = words[index : index + size]
                    candidate = " ".join(word for word, _ in window)
                    if candidate in COMMON_PT_FALSE_FRIENDS:
                        continue
                    if size == 1 and len(candidate) < 6:
                        continue
                    if abs(len(candidate) - len(alias)) > max(4, len(alias) // 3):
                        continue
                    is_neg = self._is_match_negated(normalized, window[0][1])
                    if is_neg != negated:
                        continue
                    cand_phon = phonetic_key(candidate)
                    if cand_phon and cand_phon == alias_phon and len(cand_phon) >= 5:
                        score = 0.97
                    else:
                        score = string_similarity(candidate, alias)
                    min_threshold = FUZZY_MIN_RATIO if alias_words == 1 else 0.75
                    if score >= min_threshold:
                        scored_hits.append((system_key, score, candidate))
        if not scored_hits:
            return None
        scored_hits.sort(key=lambda item: item[1], reverse=True)
        top_system, top_score, top_span = scored_hits[0]
        if embeddings is not None and len(scored_hits) > 1 and top_score < 0.92:
            distinct_candidates = [(sys_key, SYSTEM_DISPLAY_NAMES.get(sys_key, sys_key)) for sys_key, _, _ in scored_hits[:6]]
            reranked = rank_candidates_semantically(top_span, distinct_candidates, embeddings=embeddings)
            if reranked:
                return reranked[0][0]
        return top_system

    def system_keys(self) -> List[str]:
        return [rule.key for rule in SYSTEM_RULES if self._sources_by_system.get(rule.key)]

    def available_systems(self) -> List[str]:
        return [SYSTEM_DISPLAY_NAMES.get(rule.key, rule.key) for rule in SYSTEM_RULES if self._sources_by_system.get(rule.key)]

    def detect_negated(self, question: str) -> Optional[str]:
        raw_norm, colloquial_norm = self._prepare_texts(question)
        for text in (raw_norm, colloquial_norm):
            for rule in SYSTEM_RULES:
                for match in rule.question_pattern.finditer(text):
                    if self._is_match_negated(text, match.start()):
                        return rule.key
        return self._detect_fuzzy(colloquial_norm, negated=True)

    def display_name(self, system_key: str) -> str:
        return SYSTEM_DISPLAY_NAMES.get(system_key, system_key)

    def sources_for(self, system_key: str) -> List[str]:
        return self._sources_by_system.get(system_key, [])

    def filter_for(self, question: str) -> Optional[dict]:
        system_key = self.detect(question)
        if system_key is None:
            return None
        sources = self.sources_for(system_key)
        if not sources:
            return None
        return {"source": {"$in": sources}}
