import json
from pathlib import Path
import unittest

from app.schemas import ChatTurn, IgnisTopic
from app.services.ai_service import (
    AMBIGUOUS_OPENER,
    BOARDGAME_OPENER,
    CHARACTER_CREATION_OPENER,
    DICE_ROLL_OPENER,
    GAME_LOOKUP_OPENER,
    NEGATION_OPENER,
    SYSTEM_LIST_OPENER,
    IgnisAIService,
    build_retrieval_query,
    is_reply_to_ignis_question,
)
from app.repositories.game_index import GameTitleIndex, SourceRecord
from app.repositories.system_catalog import SystemCatalog

FIXTURE = Path(__file__).parent / "fixtures" / "routing_eval.json"

INTERCEPT_NAMES = {
    AMBIGUOUS_OPENER: "ambiguous",
    NEGATION_OPENER: "negation",
    BOARDGAME_OPENER: "boardgame",
    CHARACTER_CREATION_OPENER: "character_creation",
    SYSTEM_LIST_OPENER: "system_list",
    GAME_LOOKUP_OPENER: "game_lookup",
    DICE_ROLL_OPENER: "dice_roll",
}

CATALOG_SOURCES = [
    "DnD Livro do Jogador 5e.pdf",
    "chamado-de-cthulhu-livro-basico.pdf",
    "Tormenta20-Edicao-Jogo-do-Ano.pdf",
    "pathfinder-rpg-livro-basico.pdf",
    "outros---alien-rpg---livro-basico.pdf",
    "Fate_Core_Electronic.pdf",
    "Kids on Brooms_Core Rulebook.pdf",
]

GAME_RECORDS = [
    SourceRecord("ludopedia_1", "CATAN (The Settlers of Catan) - Regras oficiais", "Regras"),
    SourceRecord("ludopedia_2", "Terraforming Mars - Manual em português", "Regras"),
    SourceRecord("ludopedia_3", "Alien: Fate of the Nostromo - Manual em Português", "Regras"),
    SourceRecord("ludopedia_4", "The Elder Scrolls V: Skyrim – The Adventure Game - Livro de Regras - INGLES", "Regras"),
    SourceRecord("ludopedia_5", "The Elder Scrolls V: Skyrim – The Adventure Game - Tutorial PT-BR", "Regras"),
    SourceRecord("ludopedia_6", "Vamos Dia - Manual de regras.", "Regras"),
    SourceRecord("ludopedia_7", "The Elder Scrolls: Betrayal of the Second Era - Livro de Regras - Asmodee - PT-BR", "Regras"),
]

DEFAULT_EXPECTATION = {"casual": False, "intercept": None, "system": None, "game": None, "negated": None, "platform": False}


def build_service() -> IgnisAIService:
    service = IgnisAIService.__new__(IgnisAIService)
    service.system_catalog = SystemCatalog(CATALOG_SOURCES)
    service.game_index = GameTitleIndex(GAME_RECORDS)
    return service


def route(service: IgnisAIService, case: dict) -> dict:
    question = case["question"]
    history = [ChatTurn(role=role, text=text) for role, text in case.get("history", [])] or None
    topic = IgnisTopic(**case["topic"]) if "topic" in case else None

    casual = service._is_greeting_or_casual(question) and not is_reply_to_ignis_question(question, history)
    intercept = service._intercept_with_topic(question, history, topic)
    intercept_name = next((name for opener, name in INTERCEPT_NAMES.items() if intercept and intercept.answer.startswith(opener)), None)
    system, game, negated = service._resolve_active_topic(question, history, topic)
    handled_before_retrieval = casual or intercept is not None
    platform = (not handled_before_retrieval) and service._is_platform_question(question) and service.system_catalog.detect(question) is None
    query = "" if handled_before_retrieval or platform else build_retrieval_query(
        question,
        history=history,
        active_system_name=service.system_catalog.display_name(system) if system else None,
        active_game_title=game,
    )
    return {
        "casual": casual,
        "intercept": intercept_name,
        "system": system,
        "game": game,
        "negated": negated,
        "platform": platform,
        "query": query,
    }


class RoutingEvalTests(unittest.TestCase):
    def test_every_case_in_the_fixture_routes_as_expected(self):
        service = build_service()
        cases = json.loads(FIXTURE.read_text(encoding="utf-8"))
        failures = []
        for case in cases:
            result = route(service, case)
            expected = {**DEFAULT_EXPECTATION, **{key: value for key, value in case["expect"].items() if key != "query_contains"}}
            mismatches = {key: (result[key], value) for key, value in expected.items() if result[key] != value}
            query_fragment = case["expect"].get("query_contains")
            if query_fragment and query_fragment not in result["query"]:
                mismatches["query_contains"] = (result["query"], query_fragment)
            if mismatches:
                failures.append(f"{case['question']!r}: {mismatches}")
        self.assertEqual(failures, [], "\n".join(failures))


if __name__ == "__main__":
    unittest.main()
