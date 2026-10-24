import re
import sqlite3
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional


@dataclass(frozen=True)
class SystemRule:
    key: str
    question_pattern: "re.Pattern[str]"
    source_pattern: "re.Pattern[str]"


def _rule(key: str, question_regex: str, source_regex: str) -> SystemRule:
    return SystemRule(key, re.compile(question_regex, re.IGNORECASE), re.compile(source_regex, re.IGNORECASE))


SYSTEM_RULES: List[SystemRule] = [
    _rule("dnd5e", r"\b(d ?& ?d|dnd|dungeons?\s*(&|and|e)\s*dragons?|5e|5\.5e|5\.24|one ?dnd|one ?d ?& ?d|quinta edicao|5a edicao|dnd ?2024|d ?& ?d ?2024)\b", r"dnd|d&d|5etools|xanathar|tasha"),
    _rule("pathfinder", r"\b(pathfinder|pf2e?|pf1|pathfinder 2)\b", r"pathfinder|pf2e"),
    _rule("starfinder", r"\bstarfinder\b", r"starfinder"),
    _rule("cthulhu", r"\b(cthulhu|cthullu|coc|coc ?7e?|chamado de cthulhu|call of cthulhu)\b", r"cthulhu|cthullu|chamado"),
    _rule("tormenta", r"\b(tormenta|tormenta ?20|t20|trpg)\b", r"tormenta|rpgmythos_trpg"),
    _rule("gurps", r"\bgurps\b", r"gurps"),
    _rule("warhammer", r"warhammer|\b40k\b|only war|\bwfrp\b", r"warhammer"),
    _rule("vampire", r"\b(vampir[oe]|masquerade|mascara|world of darkness|mundo das trevas|v5|vtm)\b", r"rpgmythos_vam|vampir"),
    _rule("werewolf", r"\b(lobisomem|werewolf|apocalypse|apocalipse|wta)\b", r"rpgmythos_lob|lobisomem|werewolf"),
    _rule("cyberpunk", r"\b(cyberpunk|cyberpunk ?2020|cyberpunk ?red|cpred)\b", r"cyberpunk"),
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
]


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

    @property
    def system_count(self) -> int:
        return sum(1 for sources in self._sources_by_system.values() if sources)

    def detect(self, question: str) -> Optional[str]:
        normalized = strip_accents(question.lower())
        for rule in SYSTEM_RULES:
            if rule.question_pattern.search(normalized):
                return rule.key
        return None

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
