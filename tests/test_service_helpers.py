import asyncio
import os
import unittest
from unittest.mock import patch

import httpx
import openai
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from models.schemas import ChatTurn, IgnisConfig
from services.ai_service import (
    GEMINI_BASE_URL,
    GROQ_BASE_URL,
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


class FallbackLlmTests(unittest.TestCase):
    @staticmethod
    def rate_limit_error():
        return openai.RateLimitError(
            "quota",
            response=httpx.Response(429, request=httpx.Request("POST", "https://example")),
            body=None,
        )

    def failing_llm(self):
        def fail(_):
            raise self.rate_limit_error()

        return RunnableLambda(fail)

    def service_with(self, llm, fallback_llm) -> IgnisAIService:
        service = bare_service()
        service.prompt = ChatPromptTemplate.from_template("{question}")
        service.output_parser = StrOutputParser()
        service.llm = llm
        service.fallback_llm = fallback_llm
        return service

    def test_generation_switches_to_fallback_on_rate_limit(self):
        service = self.service_with(self.failing_llm(), RunnableLambda(lambda _: "[confident] Resposta da contingência"))
        answer = asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertEqual(answer, "[confident] Resposta da contingência")

    def test_generation_without_fallback_keeps_rate_limit_as_cause(self):
        service = self.service_with(self.failing_llm(), None)
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertIsInstance(raised.exception.__cause__, openai.RateLimitError)

    def test_generation_reports_quota_when_fallback_also_fails(self):
        service = self.service_with(self.failing_llm(), RunnableLambda(lambda _: 1 / 0))
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertIsInstance(raised.exception.__cause__, openai.RateLimitError)

    def test_stream_switches_to_fallback_before_first_chunk(self):
        service = self.service_with(self.failing_llm(), RunnableLambda(lambda _: "[wink] Pela contingência"))
        service.expression_images = {}

        async def fake_context(*args, **kwargs):
            return "ctx", []

        service._abuild_context = fake_context

        async def run():
            return [event async for event in service.astream("Como funciona?")]

        events = asyncio.run(run())
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["answer"], "Pela contingência")

    def test_fallback_model_comes_from_env_and_reuses_primary_key(self):
        service = bare_service()
        service.temperature = 0.2
        service.llm_timeout_seconds = 30
        service.llm_max_retries = 1
        service.llm_max_tokens = 900
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-key", "LLM_FALLBACK_MODEL": "", "LLM_FALLBACK_API_KEY": "", "LLM_FALLBACK_BASE_URL": ""}):
            self.assertIsNone(service._init_fallback_llm())
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-key", "LLM_FALLBACK_MODEL": "gemini-3.5-flash-lite", "LLM_FALLBACK_API_KEY": "", "LLM_FALLBACK_BASE_URL": ""}):
            fallback = service._init_fallback_llm()
            self.assertEqual(fallback.model_name, "gemini-3.5-flash-lite")
            self.assertEqual(fallback.openai_api_base, GEMINI_BASE_URL)
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gemini-key", "LLM_FALLBACK_MODEL": "llama-3.3-70b-versatile", "LLM_FALLBACK_API_KEY": "gsk_groq", "LLM_FALLBACK_BASE_URL": ""}):
            fallback = service._init_fallback_llm()
            self.assertEqual(fallback.openai_api_base, GROQ_BASE_URL)
