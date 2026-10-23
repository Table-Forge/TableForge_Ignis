import asyncio
import unittest

from models.schemas import ChatTurn, IgnisConfig
from services.ai_service import (
    IGNIS_PROMPT_TEMPLATE,
    IgnisAIService,
    build_retrieval_query,
    format_history,
    iter_expression_deltas,
    normalize_personality_prompt,
)
from services.system_catalog import SystemCatalog


def bare_service() -> IgnisAIService:
    return IgnisAIService.__new__(IgnisAIService)


async def collect(parts):
    async def chunks():
        for part in parts:
            yield part

    return [event async for event in iter_expression_deltas(chunks())]


class PlatformRoutingTests(unittest.TestCase):
    def test_platform_keywords_match_whole_words_only(self):
        service = bare_service()
        self.assertTrue(service._is_platform_question("Como criar uma campanha no app?"))
        self.assertTrue(service._is_platform_question("Onde fica o menu de configurações?"))
        self.assertFalse(service._is_platform_question("No sistema Pathfinder 2e, como funciona o descanso?"))
        self.assertFalse(service._is_platform_question("Quais as regras de combate e descanso longo?"))

    def test_greeting_detection(self):
        service = bare_service()
        self.assertTrue(service._is_greeting_or_casual("Olá Ignis, tudo bem?"))
        self.assertFalse(service._is_greeting_or_casual("Como funciona o teste contra a morte?"))


class ExpressionStreamTests(unittest.TestCase):
    def test_tags_split_across_chunks_become_expression_events(self):
        events = asyncio.run(collect(["[focu", "sed] A regra ", "é 1d6 [1d6+2].\n\n[wi", "nk] Boa sorte, [Fonte] viajante", " [su"]))
        expressions = [data["expression"] for name, data in events if name == "expression"]
        text = "".join(data["text"] for name, data in events if name == "delta")
        self.assertEqual(expressions, ["focused", "wink"])
        self.assertEqual(text, " A regra é 1d6 [1d6+2].\n\n Boa sorte, [Fonte] viajante [su")


class HistoryTests(unittest.TestCase):
    def test_format_history_renders_roles(self):
        history = [ChatTurn(role="user", text="Como funciona o teste contra a morte?"), ChatTurn(role="ignis", text="Três sucessos...")]
        self.assertEqual(format_history(history), "Viajante: Como funciona o teste contra a morte?\nIgnis: Três sucessos...")
        self.assertEqual(format_history([]), "(sem conversa anterior)")

    def test_short_follow_up_reuses_last_user_turn_for_retrieval(self):
        history = [ChatTurn(role="user", text="Como funciona o teste contra a morte no D&D 5e?"), ChatTurn(role="ignis", text="...")]
        self.assertEqual(build_retrieval_query("E na versão 2024?", history), "Como funciona o teste contra a morte no D&D 5e? E na versão 2024?")
        self.assertEqual(build_retrieval_query("Quais as regras de combate e descanso longo?", history), "Quais as regras de combate e descanso longo?")
        self.assertEqual(build_retrieval_query("E na versão 2024?", None), "E na versão 2024?")


class PersonalityPromptTests(unittest.TestCase):
    def test_legacy_template_with_context_section_is_trimmed(self):
        legacy = "Você é Ignis.\n\n---------------------\nCONTEXTO DOS COMPÊNDIOS DA FORJA:\n{context}\n---------------------\n\nDÚVIDA DO VIAJANTE:\n{question}\n\nRESPOSTA DE IGNIS:"
        self.assertEqual(normalize_personality_prompt(legacy), "Você é Ignis.")
        self.assertEqual(normalize_personality_prompt(IGNIS_PROMPT_TEMPLATE), IGNIS_PROMPT_TEMPLATE)

    def test_config_rejects_too_short_prompt(self):
        with self.assertRaises(ValueError):
            IgnisConfig(personality_prompt="curto demais")


class SystemCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = SystemCatalog(
            ["DnD Livro do Jogador 5e.pdf", "5etools:spells", "pathfinder-rpg-livro-basico.pdf", "chamado-de-cthulhu-livro-basico.pdf"]
        )

    def test_detects_system_and_builds_chroma_filter(self):
        self.assertEqual(self.catalog.detect("Como funciona o teste contra a morte no D&D 5e?"), "dnd5e")
        self.assertEqual(
            self.catalog.filter_for("regras de descanso no pathfinder"),
            {"source": {"$in": ["pathfinder-rpg-livro-basico.pdf"]}},
        )
        self.assertEqual(self.catalog.filter_for("dungeons and dragons")["source"]["$in"], ["DnD Livro do Jogador 5e.pdf", "5etools:spells"])

    def test_no_filter_without_system_or_sources(self):
        self.assertIsNone(self.catalog.filter_for("como funciona o descanso longo?"))
        self.assertIsNone(self.catalog.filter_for("regras de tormenta 20"))


if __name__ == "__main__":
    unittest.main()
