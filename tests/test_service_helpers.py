import asyncio
import os
import unittest
from unittest.mock import patch

import httpx
import openai
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from models.schemas import ChatTurn, IgnisConfig, IgnisProviderEntry
from services.ai_service import (
    GEMINI_BASE_URL,
    GROQ_BASE_URL,
    IGNIS_PROMPT_TEMPLATE,
    IgnisAIService,
    LlmCandidate,
    LlmChainEntry,
    NoProviderConfiguredError,
    build_retrieval_query,
    expand_mechanical_terms,
    format_history,
    iter_expression_deltas,
    normalize_personality_prompt,
    parse_llm_chain,
)
from services.external_search import _prepare_open5e_query
from services.secret_box import ENCRYPTED_PREFIX, SecretBox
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
        history = [ChatTurn(role="user", text="Como funciona a magia Bola de Fogo no D&D 5e?"), ChatTurn(role="ignis", text="...")]
        self.assertEqual(build_retrieval_query("E na versão 2024?", history), "Como funciona a magia Bola de Fogo no D&D 5e? E na versão 2024?")
        self.assertIn("Bola de Fogo", build_retrieval_query("E qual é o dano e alcance dela?", history))
        self.assertEqual(build_retrieval_query("E na versão 2024?", None), "E na versão 2024?")

    def test_mechanical_terms_expansion(self):
        self.assertEqual(expand_mechanical_terms("Como calcular CA e PV?"), "Como calcular CA (Classe de Armadura / Armor Class) e PV (Pontos de Vida / Hit Points HP)?")
        self.assertEqual(expand_mechanical_terms("Qual a CD de magia?"), "Qual a CD (Classe de Dificuldade / Difficulty Class DC) de magia?")


class ExternalSearchTests(unittest.TestCase):
    def test_prepare_open5e_query_maps_portuguese_terms(self):
        self.assertEqual(_prepare_open5e_query("Regras de combate no D&D 5e"), "combat")
        self.assertEqual(_prepare_open5e_query("como funciona o descanso longo?"), "long rest")
        self.assertEqual(_prepare_open5e_query("teste contra a morte"), "death")
        self.assertEqual(_prepare_open5e_query("grapple"), "grapple")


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
        self.assertEqual(self.catalog.detect("Regras no T20"), "tormenta")
        self.assertEqual(self.catalog.detect("Regras no D&D 2024"), "dnd5e")
        self.assertEqual(self.catalog.detect("Mecânica no PF2e"), "pathfinder")
        self.assertEqual(self.catalog.detect("Combate no SWADE"), "savage")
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


class LlmChainTests(unittest.TestCase):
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

    @staticmethod
    def answering_llm(text):
        return RunnableLambda(lambda _: text)

    @staticmethod
    def service_with(*llms) -> IgnisAIService:
        service = bare_service()
        service.prompt = ChatPromptTemplate.from_template("{question}")
        service.output_parser = StrOutputParser()
        service.llm_chain = [LlmCandidate(LlmChainEntry("test", f"model-{index}"), llm) for index, llm in enumerate(llms)]
        service.llm = service.llm_chain[0].llm
        return service

    def test_parse_accepts_comma_semicolon_and_space_separators(self):
        entries = parse_llm_chain("gemini:gemini-3.8-flash; Groq:llama-3.3-70b-versatile ,openai:gpt-5")
        self.assertEqual([entry.label for entry in entries], ["gemini:gemini-3.8-flash", "groq:llama-3.3-70b-versatile", "openai:gpt-5"])
        self.assertEqual(parse_llm_chain(""), [])
        self.assertEqual(parse_llm_chain(None), [])

    def test_parse_rejects_unknown_provider_or_missing_model(self):
        with self.assertRaises(ValueError):
            parse_llm_chain("gemini-3.8-flash")
        with self.assertRaises(ValueError):
            parse_llm_chain("mistral:small")
        with self.assertRaises(ValueError):
            parse_llm_chain("groq:")

    def test_generation_walks_the_chain_until_a_model_answers(self):
        service = self.service_with(self.failing_llm(), self.failing_llm(), self.answering_llm("[confident] Terceiro modelo"))
        answer = asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertEqual(answer, "[confident] Terceiro modelo")

    def test_generation_without_fallback_keeps_rate_limit_as_cause(self):
        service = self.service_with(self.failing_llm())
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertIsInstance(raised.exception.__cause__, openai.RateLimitError)

    def test_generation_reports_quota_when_every_fallback_fails(self):
        service = self.service_with(self.failing_llm(), RunnableLambda(lambda _: 1 / 0))
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertIsInstance(raised.exception.__cause__, openai.RateLimitError)

    def test_primary_non_quota_error_does_not_trigger_fallback(self):
        service = self.service_with(RunnableLambda(lambda _: 1 / 0), self.answering_llm("nunca"))
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(service._agenerate("ctx", "Como funciona?", None))
        self.assertIsInstance(raised.exception.__cause__, ZeroDivisionError)

    def test_stream_switches_to_fallback_before_first_chunk(self):
        service = self.service_with(self.failing_llm(), self.answering_llm("[wink] Pela contingência"))
        service.expression_images = {}

        async def fake_context(*args, **kwargs):
            return "ctx", []

        service._abuild_context = fake_context

        async def run():
            return [event async for event in service.astream("Como funciona?")]

        events = asyncio.run(run())
        self.assertEqual(events[-1][0], "done")
        self.assertEqual(events[-1][1]["answer"], "Pela contingência")

    def test_chain_is_built_per_provider_and_skips_entries_without_key(self):
        service = bare_service()
        service.providers = []
        service.temperature = 0.2
        service.llm_timeout_seconds = 30
        service.llm_max_retries = 1
        service.llm_max_tokens = 900
        env = {
            "GEMINI_API_KEY": "gemini-key",
            "GROQ_API_KEY": "gsk_groq",
            "OPENAI_API_KEY": "",
            "GEMINI_BASE_URL": "",
            "GROQ_BASE_URL": "",
            "OPENAI_BASE_URL": "",
        }
        with patch.dict(os.environ, env):
            service.llm_chain_spec = parse_llm_chain("gemini:gemini-3.8-flash,groq:llama-3.3-70b-versatile,openai:gpt-5")
            service.model = "gemini-3.8-flash"
            chain = service._init_llm_chain()
            self.assertEqual([candidate.label for candidate in chain], ["gemini:gemini-3.8-flash", "groq:llama-3.3-70b-versatile"])
            self.assertEqual(chain[0].llm.openai_api_base, GEMINI_BASE_URL)
            self.assertEqual(chain[1].llm.openai_api_base, GROQ_BASE_URL)

            service.model = "gemini-2.5-flash"
            self.assertEqual(service._init_llm_chain()[0].label, "gemini:gemini-2.5-flash")

            service.llm_chain_spec = []
            service.model = "gemini-3.8-flash"
            with patch.dict(os.environ, {"GROQ_API_KEY": ""}):
                legacy = service._init_llm_chain()
            self.assertEqual([candidate.label for candidate in legacy], ["gemini:gemini-3.8-flash"])

            with patch.dict(os.environ, {"GEMINI_API_KEY": "", "GROQ_API_KEY": "", "OPENAI_API_KEY": ""}):
                self.assertEqual(service._init_llm_chain(), [])

    def test_query_without_any_provider_fails_with_setup_message(self):
        service = bare_service()
        service.llm_chain = []
        with self.assertRaises(NoProviderConfiguredError):
            asyncio.run(service.aquery("Como funciona?"))


class SecretBoxTests(unittest.TestCase):
    def test_round_trip_with_secret(self):
        box = SecretBox("segredo-forte")
        sealed = box.seal("gsk_abc123")
        self.assertTrue(sealed.startswith(ENCRYPTED_PREFIX))
        self.assertEqual(box.open(sealed), "gsk_abc123")
        self.assertIsNone(SecretBox("outro-segredo").open(sealed))

    def test_without_secret_keeps_plain_text_and_refuses_encrypted(self):
        box = SecretBox("")
        self.assertEqual(box.seal("chave"), "chave")
        self.assertEqual(box.open("chave"), "chave")
        self.assertIsNone(box.open(ENCRYPTED_PREFIX + "qualquer"))
        self.assertIsNone(box.open(None))


class ProviderConfigTests(unittest.TestCase):
    @staticmethod
    def service_with_secret() -> IgnisAIService:
        service = bare_service()
        service.secret_box = SecretBox("segredo")
        service.providers = []
        service.model = "gemini-3.8-flash"
        service.temperature = 0.2
        service.llm_timeout_seconds = 30
        service.llm_max_retries = 1
        service.llm_max_tokens = 900
        service.llm_chain_spec = []
        return service

    def test_merge_keeps_existing_key_when_blank_and_requires_key_for_new_entries(self):
        service = self.service_with_secret()
        service.providers = [{"id": "a", "provider": "gemini", "model": "gemini-3.8-flash", "api_key": "AIza-old"}]
        merged = service._merge_providers(
            [
                IgnisProviderEntry(id="b", provider="groq", model="llama-3.1-8b-instant", api_key="gsk_new"),
                IgnisProviderEntry(id="a", provider="gemini", model="gemini-3.5-flash-lite", api_key=""),
            ]
        )
        self.assertEqual([(entry["id"], entry["model"], entry["api_key"]) for entry in merged], [("b", "llama-3.1-8b-instant", "gsk_new"), ("a", "gemini-3.5-flash-lite", "AIza-old")])
        with self.assertRaises(ValueError):
            service._merge_providers([IgnisProviderEntry(id="c", provider="groq", model="llama-3.1-8b-instant")])

    def test_views_never_expose_the_key(self):
        service = self.service_with_secret()
        service.providers = [{"id": "a", "provider": "gemini", "model": "gemini-3.8-flash", "api_key": "AIza-1234"}]
        view = service._provider_views()[0]
        self.assertTrue(view.has_api_key)
        self.assertEqual(view.api_key_hint, "1234")
        self.assertNotIn("api_key", view.model_dump())
        self.assertNotIn("AIza", view.model_dump_json())

    def test_stored_payload_is_encrypted_and_restored(self):
        service = self.service_with_secret()
        service.providers = [{"id": "a", "provider": "gemini", "model": "gemini-3.8-flash", "api_key": "AIza-1234"}]
        service.custom_prompt_template = "x" * 40
        service.enable_web_search = True
        service.expression_images = {}
        saved = {}
        service.config_store = type("Store", (), {"save": lambda self, payload: saved.update(payload), "location": "mem"})()
        service._save_config()
        stored = saved["providers"][0]
        self.assertTrue(stored["api_key_encrypted"].startswith(ENCRYPTED_PREFIX))
        self.assertNotIn("AIza", stored["api_key_encrypted"])
        restored = service._restore_providers(saved["providers"])
        self.assertEqual(restored[0]["api_key"], "AIza-1234")

    def test_chain_prefers_configured_providers_over_env(self):
        service = self.service_with_secret()
        service.providers = [
            {"id": "a", "provider": "gemini", "model": "gemini-3.8-flash", "api_key": "AIza"},
            {"id": "b", "provider": "groq", "model": "llama-3.1-8b-instant", "api_key": None},
            {"id": "c", "provider": "groq", "model": "llama-3.3-70b-versatile", "api_key": "gsk_x"},
        ]
        service.model = "gemini-3.8-flash"
        with patch.dict(os.environ, {"GEMINI_API_KEY": "env-key", "LLM_CHAIN": "", "GEMINI_BASE_URL": "", "GROQ_BASE_URL": ""}):
            service.llm_chain_spec = parse_llm_chain("gemini:gemini-2.5-flash")
            chain = service._init_llm_chain()
        self.assertEqual([candidate.label for candidate in chain], ["gemini:gemini-3.8-flash", "groq:llama-3.3-70b-versatile"])
        self.assertEqual(chain[1].llm.openai_api_base, GROQ_BASE_URL)


class ConversationalIntelligenceTests(unittest.TestCase):
    def test_system_negation_detection(self):
        catalog = SystemCatalog([])
        self.assertEqual(catalog.detect_negated("mas não é do dnd 5e que eu to falando"), "dnd5e")
        self.assertIsNone(catalog.detect("mas não é do dnd 5e que eu to falando"))
        self.assertEqual(catalog.detect("não é dnd 5e, é tormenta 20"), "tormenta")
        self.assertEqual(catalog.detect_negated("não é dnd 5e, é tormenta 20"), "dnd5e")

    def test_topic_persistence_rewrites_query_with_game_in_focus(self):
        history = [
            ChatTurn(role="user", text="me fala como joga rebel princess?"),
            ChatTurn(role="ignis", text="Deixe-me abrir os pergaminhos de Rebel Princess na bigorna..."),
            ChatTurn(role="user", text="e a rodada como funciona?"),
            ChatTurn(role="ignis", text="A rodada de Rebel Princess possui 5 etapas..."),
        ]
        service = bare_service()
        query = build_retrieval_query("como funciona a princesa mulan?", history=history, active_game_title="Rebel Princess")
        self.assertEqual(query, "Rebel Princess como funciona a princesa mulan?")

    def test_ambiguous_mechanics_interception(self):
        service = bare_service()
        response = service._check_conversational_intercept("teste de morte", None)
        self.assertIsNotNone(response)
        self.assertIn("teste de morte", response.answer)
        self.assertEqual(response.expression, "focused")

    def test_boardgame_capability_interception(self):
        service = bare_service()
        response = service._check_conversational_intercept("vc sabe algo sobre regras de boardgames?", None)
        self.assertIsNotNone(response)
        self.assertIn("22 mil manuais", response.answer)
        self.assertEqual(response.expression, "confident")

    def test_negation_correction_interception(self):
        service = bare_service()
        response = service._check_conversational_intercept("mas não é do dnd 5e que eu to falando", None)
        self.assertIsNotNone(response)
        self.assertIn("D&D 5e", response.answer)
        self.assertEqual(response.expression, "focused")
