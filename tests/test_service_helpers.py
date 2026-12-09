import asyncio
import os
import unittest
from unittest.mock import AsyncMock, patch

import httpx
import openai
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda
from langchain_openai import ChatOpenAI

from app.schemas import ChatTurn, IgnisConfig, IgnisProviderEntry, IgnisTopic
from app.services.ai_service import (
    CASUAL_CONTEXT,
    DEPTH_DIRECTIVES,
    DiceRollSpec,
    GEMINI_BASE_URL,
    GROQ_BASE_URL,
    IGNIS_PROMPT_TEMPLATE,
    IgnisAIService,
    LlmCandidate,
    LlmChainEntry,
    NoProviderConfiguredError,
    USER_GAME_PATTERNS,
    build_ambiguous_clarification_response,
    build_coin_flip_response,
    build_dice_roll_response,
    build_generated_name_response,
    build_pick_option_response,
    build_retrieval_query,
    build_system_list_response,
    build_turn_order_response,
    clean_user_name,
    format_traveler,
    parse_dice_roll_request,
    personalize_response,
    resolve_response_depth,
    resolve_tabletop_tool_response,
    expand_mechanical_terms,
    extract_game_from_text,
    format_history,
    is_reply_to_ignis_question,
    iter_expression_deltas,
    normalize_personality_prompt,
    parse_llm_chain,
)
from app.clients.external_search import _prepare_open5e_query
from app.repositories.game_index import GameTitleIndex, SourceRecord, boardgame_filter
from app.services.query_router import RouteDecision, parse_route_decision
from app.services.reranker import cap_per_source
from app.repositories.secret_box import ENCRYPTED_PREFIX, SecretBox
from app.repositories.system_catalog import SystemCatalog
from app.services.version import IGNIS_VERSION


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
        self.assertFalse(service._is_platform_question("Eu queria criar um personagem de Chamado de Cthulhu, me ajuda?"))

    def test_retrieval_prefers_rpg_system_over_platform_keywords(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["chamado-de-cthulhu-livro-basico.pdf"])
        service.enable_web_search = False
        rule_docs = [Document(page_content="Criação de investigador", metadata={"source": "chamado-de-cthulhu-livro-basico.pdf", "page": 30})] * 3
        with patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=rule_docs)) as search:
            documents, topic = asyncio.run(service._aretrieve("Como criar um personagem em Chamado de Cthulhu?", True, None))
            guide_docs, _ = asyncio.run(service._aretrieve("Como criar uma campanha no app?", True, None))
        self.assertEqual(documents, rule_docs)
        self.assertEqual(topic.system, "cthulhu")
        self.assertEqual(search.call_args.args[1], {"source": {"$in": ["chamado-de-cthulhu-livro-basico.pdf"]}})
        self.assertEqual(guide_docs[0].metadata["source"], "5etools:guia_oficial_painel_tableforge")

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

    def test_retrieve_calls_external_search_when_system_is_not_indexed_locally(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        service.enable_web_search = True
        service.enable_duckduckgo = True
        fallback_docs = [Document(page_content="x", metadata={"source": f"doc_{i}.pdf"}) for i in range(5)]
        web_doc = Document(page_content="[Fonte Web RPG: Tormenta | URL: https://exemplo.com]\nRegras", metadata={"source": "https://exemplo.com"})
        with patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=fallback_docs)), patch(
            "app.services.ai_service.fetch_external_docs",
            new=AsyncMock(return_value=[web_doc]),
        ) as ext_mock:
            docs, topic = asyncio.run(service._aretrieve("Como funciona a magia em Tormenta 20?", False, None))
        ext_mock.assert_awaited_once()
        self.assertIn(web_doc, docs)
        self.assertEqual(topic.system, "tormenta")


class PersonalityPromptTests(unittest.TestCase):
    def test_legacy_template_with_context_section_is_trimmed(self):
        legacy = "Você é Ignis.\n\n---------------------\nCONTEXTO DOS COMPÊNDIOS DA FORJA:\n{context}\n---------------------\n\nDÚVIDA DO VIAJANTE:\n{question}\n\nRESPOSTA DE IGNIS:"
        self.assertEqual(normalize_personality_prompt(legacy), "Você é Ignis.")
        self.assertEqual(normalize_personality_prompt(IGNIS_PROMPT_TEMPLATE), IGNIS_PROMPT_TEMPLATE)
        old_gcs_poetic = "Você é Ignis.\nDIRETRIZES FUNDAMENTAIS DE COMPORTAMENTO E PERSONA:\nVocê é um artesão ancestral e sábio que abriga viajantes exaustos após uma longa jornada."
        self.assertEqual(normalize_personality_prompt(old_gcs_poetic), IGNIS_PROMPT_TEMPLATE)
        previous_concise_default = "Você é Ignis.\nDIRETRIZES DE COMPORTAMENTO, PERSONA E CONCISÃO:\n1. CONCISÃO E OBJETIVIDADE"
        self.assertEqual(normalize_personality_prompt(previous_concise_default), IGNIS_PROMPT_TEMPLATE)

    def test_config_rejects_too_short_prompt(self):
        with self.assertRaises(ValueError):
            IgnisConfig(personality_prompt="curto demais")


class GameTitleIndexTests(unittest.TestCase):
    def setUp(self):
        self.index = GameTitleIndex(
            [
                SourceRecord("ludopedia_1", "CATAN (The Settlers of Catan) - Regras oficiais", "Regras"),
                SourceRecord("ludopedia_2", "Catan: Seafarers - Manual Devir", "Regras Traduzidas"),
                SourceRecord("ludopedia_3", "Terraforming Mars - Manual em português", "Regras"),
                SourceRecord("ludopedia_4", "Magia - Manual de regras", "Regras"),
                SourceRecord("ludopedia_5", "Vamos Dia - Manual de regras", "Regras"),
                SourceRecord("DnD Livro do Jogador 5e.pdf", "DnD Livro do Jogador 5e", None),
            ]
        )

    def test_finds_titles_and_aliases_in_text(self):
        self.assertEqual(self.index.find_in_text("como joga terraforming mars?"), "Terraforming Mars")
        self.assertEqual(self.index.find_in_text("regras do catan"), "CATAN")
        self.assertIsNone(self.index.find_in_text("como funciona a magia?"))
        self.assertIsNone(self.index.find_in_text("terraforming"))
        self.assertIsNone(
            self.index.find_in_text("esquece, vamos manter no basico. quero as regras de necromancia desse jogo")
        )

    def test_resolves_typos_and_builds_source_filter(self):
        self.assertEqual(self.index.resolve("terraformin mars"), "Terraforming Mars")
        self.assertEqual(self.index.filter_for("catan"), {"source": {"$in": ["ludopedia_1", "ludopedia_2"]}})
        self.assertIsNone(self.index.filter_for("xadrez"))
        self.assertEqual(boardgame_filter(), {"category": {"$in": ["Regras", "Regras Traduzidas"]}})


class QueryRouterTests(unittest.TestCase):
    def test_parses_decision_and_rejects_unknown_systems(self):
        raw = '```json\n{"intent": "rules", "system": "DND5E", "game_title": null, "search_query": "D&D 5e regras do bardo"}\n```'
        decision = parse_route_decision(raw, ["dnd5e", "cthulhu"])
        self.assertEqual(decision, RouteDecision("rules", "dnd5e", None, "D&D 5e regras do bardo"))
        self.assertEqual(parse_route_decision('{"intent": "magic", "system": "gurps"}', ["dnd5e"]), RouteDecision("other", None, None, ""))
        self.assertIsNone(parse_route_decision("sem json", ["dnd5e"]))

    def test_retrieval_uses_router_decision_when_heuristics_find_nothing(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["chamado-de-cthulhu-livro-basico.pdf"])
        service.enable_web_search = False
        docs = [Document(page_content="x", metadata={"source": "chamado-de-cthulhu-livro-basico.pdf", "page": 1})] * 3
        decision = RouteDecision("rules", "cthulhu", None, "Chamado de Cthulhu criação de investigador")
        with patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=docs)) as search:
            documents, topic = asyncio.run(service._aretrieve("como faço um investigador?", False, None, None, decision))
        self.assertEqual(len(documents), 3)
        self.assertEqual(topic.system, "cthulhu")
        self.assertEqual(search.call_args.args[0], "Chamado de Cthulhu criação de investigador")
        self.assertEqual(search.call_args.args[1], {"source": {"$in": ["chamado-de-cthulhu-livro-basico.pdf"]}})


class FakeRouterLlm:
    def __init__(self, content=None, delay=0.0):
        self.content = content
        self.delay = delay

    async def ainvoke(self, messages):
        await asyncio.sleep(self.delay)
        if self.content is None:
            raise RuntimeError("provider down")
        return type("Reply", (), {"content": self.content})()


class QueryRouterRuntimeTests(unittest.TestCase):
    def test_router_returns_decision_and_degrades_to_none_on_failure_or_timeout(self):
        from app.services.query_router import QueryRouter

        good = QueryRouter(FakeRouterLlm('{"intent":"rules","system":"cthulhu","game_title":null,"search_query":"Call of Cthulhu ficha"}'), timeout_seconds=1)
        self.assertEqual(asyncio.run(good.aroute("cuthulu ficha", None, ["cthulhu"])), RouteDecision("rules", "cthulhu", None, "Call of Cthulhu ficha"))
        self.assertIsNone(asyncio.run(QueryRouter(FakeRouterLlm(None), timeout_seconds=1).aroute("x", None, [])))
        self.assertIsNone(asyncio.run(QueryRouter(FakeRouterLlm("{}", delay=0.2), timeout_seconds=0.05).aroute("x", None, [])))

    def test_router_model_is_the_cheapest_in_the_chain_and_can_be_disabled(self):
        service = bare_service()
        service.llm_chain = [
            LlmCandidate(LlmChainEntry("groq", "llama-3.3-70b-versatile"), ChatOpenAI(model="llama-3.3-70b-versatile", api_key="gsk_x", base_url=GROQ_BASE_URL)),
            LlmCandidate(LlmChainEntry("groq", "llama-3.1-8b-instant"), ChatOpenAI(model="llama-3.1-8b-instant", api_key="gsk_x", base_url=GROQ_BASE_URL)),
        ]
        with patch.dict(os.environ, {"ENABLE_QUERY_ROUTER": "true", "ROUTER_MODEL": ""}):
            router = service._init_query_router()
        self.assertIsNotNone(router)
        self.assertEqual(router._llm.model_name, "llama-3.1-8b-instant")
        self.assertEqual(router._llm.model_kwargs["response_format"], {"type": "json_object"})
        with patch.dict(os.environ, {"ENABLE_QUERY_ROUTER": "false"}):
            self.assertIsNone(service._init_query_router())


class RetrievalShapingTests(unittest.TestCase):
    def test_cap_per_source_keeps_order_and_limits_each_source(self):
        docs = [Document(page_content=str(i), metadata={"source": "a" if i < 5 else "b"}) for i in range(8)]
        capped = cap_per_source(docs, 2)
        self.assertEqual([d.metadata["source"] for d in capped], ["a", "a", "b", "b"])
        self.assertEqual([d.page_content for d in capped], ["0", "1", "5", "6"])

    def test_boardgame_questions_filter_by_title_or_category(self):
        service = bare_service()
        service.game_index = GameTitleIndex([SourceRecord("ludopedia_9", "Zombicide - Manual", "Regras")])
        self.assertEqual(service._build_search_filter("como joga zombicide", None, "Zombicide"), {"source": {"$in": ["ludopedia_9"]}})
        self.assertEqual(service._build_search_filter("regras do boardgame do alien", None, None), boardgame_filter())
        self.assertIsNone(service._build_search_filter("como funciona o combate?", None, None))


class ConversationTopicTests(unittest.TestCase):
    def test_explicit_topic_beats_history_and_yields_to_the_question(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf", "chamado-de-cthulhu-livro-basico.pdf"])
        history = [ChatTurn(role="user", text="regras de cthulhu"), ChatTurn(role="ignis", text="...")]
        topic = IgnisTopic(system="dnd5e", system_name="D&D 5e")
        self.assertEqual(service._resolve_active_topic("e o descanso?", history, topic), ("dnd5e", None, None))
        self.assertEqual(service._resolve_active_topic("e no pathfinder?", history, topic), ("pathfinder", None, None))
        self.assertEqual(service._resolve_active_topic("não seria do rpg, seria do boardgame", None, topic), (None, None, "dnd5e"))
        self.assertEqual(service._resolve_active_topic("e as cartas?", None, IgnisTopic(game_title="Catan")), (None, "Catan", None))
        service.game_index = GameTitleIndex([SourceRecord("ludopedia_5", "Vamos Dia - Manual de regras", "Regras")])
        elder_scrolls_topic = IgnisTopic(game_title="The Elder Scrolls: Betrayal of the Second Era")
        self.assertEqual(
            service._resolve_active_topic(
                "esquece, vamos manter no basico. quero as regras de necromancia desse jogo",
                None,
                elder_scrolls_topic,
            ),
            (None, "The Elder Scrolls: Betrayal of the Second Era", None),
        )

    def test_intercepts_and_fallback_carry_the_topic(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        response = service._intercept_with_topic("teste de morte no d&d", None, None)
        self.assertIsNone(response)
        clarification = service._intercept_with_topic("me ajuda a criar um personagem", None, None)
        self.assertEqual(clarification.topic, IgnisTopic())
        fallback = service._no_sources_response("regras de d&d", None, None)
        self.assertEqual(fallback.topic.system, "dnd5e")
        self.assertEqual(fallback.topic.system_name, "D&D 5e")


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

    def test_fuzzy_detection_tolerates_typos_without_false_positives(self):
        self.assertEqual(self.catalog.detect("regras do call of cuthulu"), "cthulhu")
        self.assertEqual(self.catalog.detect("como criar ficha no pathfaider?"), "pathfinder")
        self.assertEqual(self.catalog.detect("tormneta 20 magias"), "tormenta")
        for text in ("falou que o mago morreu", "aline e pedro jogam", "qual a melhor espada?", "o fato é que perdi", "vamos lançar os dados"):
            self.assertIsNone(self.catalog.detect(text), text)

    def test_indexed_systems_have_rules_and_are_listed(self):
        catalog = SystemCatalog(["Fate_Core_Electronic.pdf", "mouse guard rpg pt-br.pdf", "api:open5e.com/srd-5e", "dd-4e-guia-do-jogador-de-forgotten-realms.pdf"])
        self.assertEqual(catalog.detect("regras do fate core"), "fate")
        self.assertEqual(catalog.detect("como joga kids on bikes"), "kidsonbikes")
        self.assertEqual(catalog.filter_for("regras de d&d")["source"]["$in"], ["api:open5e.com/srd-5e"])
        self.assertEqual(catalog.available_systems(), ["D&D 5e", "D&D 4e", "Fate", "Mouse Guard"])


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
            return "ctx", [], IgnisTopic()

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

    def test_generic_character_creation_asks_for_clarification(self):
        service = bare_service()
        response = service._check_conversational_intercept("me ajuda a criar um personagem", None)
        self.assertIsNotNone(response)
        self.assertIn("TableForge", response.answer)
        self.assertIsNone(service._check_conversational_intercept("me ajuda a criar um personagem de chamado de cthulhu", None))
        self.assertIsNone(service._check_conversational_intercept("como criar um personagem no app?", None))
        history = [ChatTurn(role="user", text="me ajuda a criar um personagem"), ChatTurn(role="ignis", text=response.answer)]
        self.assertEqual(service._resolve_active_topic("um genérico mesmo", history), (None, None, None))
        self.assertEqual(build_retrieval_query("D&D 5e", history, active_system_name="D&D 5e"), "me ajuda a criar um personagem D&D 5e")

    def test_game_titles_keep_accents_and_skip_connectors(self):
        self.assertEqual(extract_game_from_text("como se joga Coração de Dragão?", USER_GAME_PATTERNS), "Coração de Dragão")
        self.assertIsNone(extract_game_from_text("ok, vamos mudar pra outro jogo então, me ajuda a criar uma ficha", USER_GAME_PATTERNS))

    def test_switch_from_rpg_to_boardgame_drops_inherited_system(self):
        service = bare_service()
        history = [ChatTurn(role="user", text="me passa as regras do jogo do alien"), ChatTurn(role="ignis", text="As plantas de Alien RPG...")]
        self.assertEqual(service._resolve_active_topic("não seria do rpg, seria do boargame", history), (None, None, "alien"))
        response = service._check_conversational_intercept("não seria do rpg, seria do boargame", history)
        self.assertIsNotNone(response)
        self.assertIn("Alien RPG", response.answer)
        self.assertEqual(service._resolve_active_topic("e como funciona o estresse?", history), ("alien", None, None))

    def test_system_list_is_answered_from_catalog(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf", "chamado-de-cthulhu-livro-basico.pdf"])
        response = service._check_conversational_intercept("quais rpgs vc tem regra ai?", None)
        self.assertIsNotNone(response)
        self.assertIn("D&D 5e, Call of Cthulhu", response.answer)
        self.assertIsNone(service._check_conversational_intercept("quais as classes de D&D 5e?", None))
        self.assertIsNone(service._check_conversational_intercept("quais as classes?", None))

    def test_clarification_turns_do_not_leak_systems_into_topic(self):
        service = bare_service()
        history = [ChatTurn(role="user", text="como funciona o combate?"), ChatTurn(role="ignis", text=build_ambiguous_clarification_response("combate").answer)]
        self.assertEqual(service._resolve_active_topic("um genérico mesmo", history), (None, None, None))

    def test_follow_up_chain_keeps_the_original_question(self):
        history = [
            ChatTurn(role="user", text="como funciona o ladino no D&D 5e?"),
            ChatTurn(role="ignis", text="..."),
            ChatTurn(role="user", text="e o mago?"),
            ChatTurn(role="ignis", text="..."),
        ]
        self.assertEqual(build_retrieval_query("e o bardo?", history, active_system_name="D&D 5e"), "como funciona o ladino no D&D 5e? e o bardo?")

    def test_short_confirmation_answers_ignis_question(self):
        history = [ChatTurn(role="user", text="como funciona o combate no D&D 5e?"), ChatTurn(role="ignis", text="Quer que eu detalhe as ações de combate?")]
        self.assertTrue(is_reply_to_ignis_question("sim", history))
        self.assertTrue(is_reply_to_ignis_question("a segunda opção", history))
        self.assertFalse(is_reply_to_ignis_question("oi", history))
        self.assertFalse(is_reply_to_ignis_question("sim", [ChatTurn(role="ignis", text="Três sucessos encerram o teste.")]))
        self.assertEqual(build_retrieval_query("sim", history, active_system_name="D&D 5e"), "como funciona o combate no D&D 5e? sim")

    def test_no_sources_response_names_the_system_and_offers_a_way_out(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["chamado-de-cthulhu-livro-basico.pdf", "DnD Livro do Jogador 5e.pdf"])
        response = service._no_sources_response("regras de cthulhu", None)
        self.assertEqual(response.expression, "exhausted")
        self.assertIn("pergaminhos de Call of Cthulhu", response.answer)
        self.assertIn("D&D 5e, Call of Cthulhu", response.answer)
        self.assertIn("outro sistema", response.answer)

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


class VersionInterceptTests(unittest.TestCase):
    def service(self) -> IgnisAIService:
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf", "chamado-de-cthulhu-livro-basico.pdf"])
        service.llm_chain_spec = []
        service.model = "gemini-2.5-flash"
        return service

    def test_panel_gets_version_build_and_catalog_counts(self):
        service = self.service()
        with patch.dict(os.environ, {"GIT_SHA": "8f94a0d1234567", "EMBEDDINGS_MODEL": "intfloat/multilingual-e5-small"}):
            response = service._check_conversational_intercept("qual a sua versão, Ignis?", None, is_panel=True)
        self.assertIsNotNone(response)
        self.assertIn(f"versão {IGNIS_VERSION} (build 8f94a0d)", response.answer)
        self.assertIn("multilingual-e5-small", response.answer)
        self.assertIn("2 sistemas de RPG", response.answer)
        self.assertIn("Busca web (DuckDuckGo): ativo", response.answer)

    def test_version_question_is_not_intercepted_outside_the_panel(self):
        service = self.service()
        self.assertIsNone(service._check_conversational_intercept("qual a sua versão?", None))
        self.assertIsNone(service._check_conversational_intercept("qual a sua versão?", None, is_panel=False))

    def test_rule_edition_questions_are_not_mistaken_for_version_requests(self):
        service = self.service()
        for question in (
            "qual a diferença da versão 2014 para a versão 2024 do D&D?",
            "na versão 2024 como funciona o descanso?",
            "qual a versão mais nova de Tormenta?",
        ):
            response = service._check_conversational_intercept(question, None, is_panel=True)
            self.assertNotIn(f"versão {IGNIS_VERSION}", response.answer if response else "", question)


class TravelerNameTests(unittest.TestCase):
    def test_user_name_is_cleaned_and_bounded(self):
        self.assertIsNone(clean_user_name(None))
        self.assertIsNone(clean_user_name("   "))
        self.assertEqual(clean_user_name("  Manu \n Ferraz  "), "Manu Ferraz")
        self.assertEqual(clean_user_name("{x}" + "a" * 60), "x" + "a" * 39)

    def test_traveler_block_only_appears_with_a_name(self):
        self.assertEqual(format_traveler(None), "")
        self.assertIn("NOME DO VIAJANTE: Manu", format_traveler("Manu"))

    def test_ready_responses_greet_the_traveler_by_name_once(self):
        response = personalize_response(build_system_list_response(["D&D 5e"]), "Manu")
        self.assertIn("vários sistemas de RPG, Manu!", response.answer)
        self.assertEqual(response.answer.count("Manu"), 1)
        self.assertIn("Manu", response.segments[0].text)
        self.assertNotIn("viajante", response.segments[0].text)
        untouched = build_system_list_response(["D&D 5e"])
        self.assertEqual(personalize_response(untouched, None), untouched)


class DiceRollTests(unittest.TestCase):
    def test_parses_direct_dice_notation_and_modifiers(self):
        self.assertEqual(parse_dice_roll_request("d4"), DiceRollSpec(count=1, sides=4, modifier=0))
        self.assertEqual(parse_dice_roll_request("d10"), DiceRollSpec(count=1, sides=10, modifier=0))
        self.assertEqual(parse_dice_roll_request("d100"), DiceRollSpec(count=1, sides=100, modifier=0))
        self.assertEqual(parse_dice_roll_request("d37"), DiceRollSpec(count=1, sides=37, modifier=0))
        self.assertEqual(parse_dice_roll_request("2d6"), DiceRollSpec(count=2, sides=6, modifier=0))
        self.assertEqual(parse_dice_roll_request("1d20+5"), DiceRollSpec(count=1, sides=20, modifier=5))
        self.assertEqual(parse_dice_roll_request("2d8 - 2"), DiceRollSpec(count=2, sides=8, modifier=-2))

    def test_parses_natural_language_roll_requests(self):
        self.assertEqual(parse_dice_roll_request("rola um d20 pra mim"), DiceRollSpec(count=1, sides=20, modifier=0))
        self.assertEqual(parse_dice_roll_request("rola um dado de 15 pra mim"), DiceRollSpec(count=1, sides=15, modifier=0))
        self.assertEqual(parse_dice_roll_request("Ignis, joga 2 dados de 6 lados"), DiceRollSpec(count=2, sides=6, modifier=0))
        self.assertEqual(parse_dice_roll_request("rola dois d6 + 3"), DiceRollSpec(count=2, sides=6, modifier=3))
        self.assertEqual(parse_dice_roll_request("rola um dado pra mim"), DiceRollSpec(count=1, sides=20, modifier=0))
        self.assertEqual(parse_dice_roll_request("sorteia um número de 1 a 50"), DiceRollSpec(count=1, sides=50, modifier=0))

    def test_ignores_rules_and_platform_questions(self):
        self.assertIsNone(parse_dice_roll_request("Como funciona a bandeja de dados 3d?"))
        self.assertIsNone(parse_dice_roll_request("Qual o dano da Bola de Fogo? É 8d6?"))
        self.assertIsNone(parse_dice_roll_request("Quando eu rolo 1d20 no D&D 5e?"))
        self.assertIsNone(parse_dice_roll_request("quero jogar war"))

    def test_formats_dice_roll_responses_and_expressions(self):
        single = build_dice_roll_response(DiceRollSpec(count=1, sides=20, modifier=0), rolls=[14])
        self.assertEqual(single.answer, "Resultado do d20: 14")
        self.assertEqual(single.expression, "confident")

        crit = build_dice_roll_response(DiceRollSpec(count=1, sides=20, modifier=0), rolls=[20])
        self.assertEqual(crit.answer, "Resultado do d20: 20")
        self.assertEqual(crit.expression, "surprised")

        fumble = build_dice_roll_response(DiceRollSpec(count=1, sides=20, modifier=0), rolls=[1])
        self.assertEqual(fumble.answer, "Resultado do d20: 1")
        self.assertEqual(fumble.expression, "laughing")

        single_mod = build_dice_roll_response(DiceRollSpec(count=1, sides=20, modifier=5), rolls=[14])
        self.assertEqual(single_mod.answer, "Resultado do d20+5: 19 (14 + 5)")

        multi_mod = build_dice_roll_response(DiceRollSpec(count=2, sides=6, modifier=3), rolls=[4, 5])
        self.assertEqual(multi_mod.answer, "Resultado de 2d6+3: 12 (4, 5 + 3)")

    def test_intercept_returns_random_roll_within_bounds(self):
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        response = service._intercept_with_topic("d42", None, IgnisTopic(system="dnd5e", system_name="D&D 5e"))
        self.assertIsNotNone(response)
        self.assertTrue(response.answer.startswith("Resultado do d42: "))
        rolled = int(response.answer.removeprefix("Resultado do d42: "))
        self.assertGreaterEqual(rolled, 1)
        self.assertLessEqual(rolled, 42)
        self.assertEqual(response.topic.system, "dnd5e")

    def test_advantage_disadvantage_keep_and_attributes(self):
        self.assertEqual(
            parse_dice_roll_request("rola d20 com vantagem"),
            DiceRollSpec(count=2, sides=20, modifier=0, mode="advantage", keep=1),
        )
        self.assertEqual(
            parse_dice_roll_request("d20+3 com desvantagem"),
            DiceRollSpec(count=2, sides=20, modifier=3, mode="disadvantage", keep=1),
        )
        self.assertEqual(
            parse_dice_roll_request("4d6kh3"),
            DiceRollSpec(count=4, sides=6, modifier=0, mode="keep_highest", keep=3),
        )
        self.assertEqual(
            parse_dice_roll_request("rola 4d6 descartando o menor"),
            DiceRollSpec(count=4, sides=6, modifier=0, mode="keep_highest", keep=3),
        )
        self.assertEqual(
            parse_dice_roll_request("rola atributos"),
            DiceRollSpec(count=4, sides=6, modifier=0, mode="attributes", keep=3),
        )

        adv = build_dice_roll_response(
            DiceRollSpec(count=2, sides=20, modifier=0, mode="advantage", keep=1),
            rolls=[7, 18],
        )
        self.assertEqual(adv.answer, "Resultado do d20 (vantagem): 18 (7, 18)")

        dis = build_dice_roll_response(
            DiceRollSpec(count=2, sides=20, modifier=2, mode="disadvantage", keep=1),
            rolls=[4, 15],
        )
        self.assertEqual(dis.answer, "Resultado do d20+2 (desvantagem): 6 (4, 15 + 2)")

        kh = build_dice_roll_response(
            DiceRollSpec(count=4, sides=6, modifier=0, mode="keep_highest", keep=3),
            rolls=[6, 4, 3, 1],
        )
        self.assertEqual(kh.answer, "Resultado de 4d6 (3 maiores): 13 (6, 4, 3, 1)")

        attrs = build_dice_roll_response(
            DiceRollSpec(count=4, sides=6, modifier=0, mode="attributes", keep=3),
            rolls=[16, 14, 13, 12, 11, 9],
        )
        self.assertEqual(attrs.answer, "Resultado dos atributos (4d6): 16, 14, 13, 12, 11, 9")

    def test_coin_flip_choice_turn_order_and_name_generator(self):
        with patch.dict(os.environ, {"ENABLE_FIVETOOLS_REMOTE_NAMES": "false"}):
            coin = resolve_tabletop_tool_response("cara ou coroa")
            self.assertIsNotNone(coin)
            self.assertIn(coin.answer, ("Resultado da moeda: Cara", "Resultado da moeda: Coroa"))
            self.assertEqual(build_coin_flip_response("Cara").answer, "Resultado da moeda: Cara")

            picked = resolve_tabletop_tool_response("quem começa: Ana, Bruno, Carlos")
            self.assertIsNotNone(picked)
            self.assertIn(picked.answer, ("Resultado do sorteio: Ana", "Resultado do sorteio: Bruno", "Resultado do sorteio: Carlos"))
            self.assertEqual(build_pick_option_response(["Ana", "Bruno"], chosen="Bruno").answer, "Resultado do sorteio: Bruno")

            order = resolve_tabletop_tool_response("ordem de turno: Ana, Bruno e Carlos")
            self.assertIsNotNone(order)
            self.assertTrue(order.answer.startswith("Resultado da ordem: 1º "))
            for name in ("Ana", "Bruno", "Carlos"):
                self.assertIn(name, order.answer)

            tavern = resolve_tabletop_tool_response("gera um nome de taverna")
            self.assertIsNotNone(tavern)
            self.assertTrue(tavern.answer.startswith("Resultado (nome de taverna): "))

            dwarf = build_generated_name_response("anão")
            self.assertTrue(dwarf.answer.startswith("Resultado (nome de anão): "))

            elfa = resolve_tabletop_tool_response("gera um nome de elfa")
            self.assertIsNotNone(elfa)
            self.assertTrue(elfa.answer.startswith("Resultado (nome de elfo): "))

            goliath = resolve_tabletop_tool_response("gera um nome de golias")
            self.assertIsNotNone(goliath)
            self.assertTrue(goliath.answer.startswith("Resultado (nome de golias): "))
            self.assertIn('"', goliath.answer)

            tiefling = resolve_tabletop_tool_response("sugere um nome de tiefling")
            self.assertIsNotNone(tiefling)
            self.assertTrue(tiefling.answer.startswith("Resultado (nome de tiefling): "))
            self.assertIn("(", tiefling.answer)

            tabaxi = resolve_tabletop_tool_response("me dá um nome de tabaxi")
            self.assertIsNotNone(tabaxi)
            self.assertTrue(tabaxi.answer.startswith("Resultado (nome de tabaxi): "))

            for natural_prompt, expected_prefix in (
                ("ignis, me da uma ideia de nome de tabaxi", "Resultado (nome de tabaxi): "),
                ("preciso de uma sugestão de nome para o meu personagem elfo", "Resultado (nome de elfo): "),
                ("que nome eu coloco no meu anão?", "Resultado (nome de anão): "),
                ("me dá ideias de nomes de tavernas", "Resultado (nome de taverna): "),
            ):
                res = resolve_tabletop_tool_response(natural_prompt)
                self.assertIsNotNone(res, natural_prompt)
                self.assertTrue(res.answer.startswith(expected_prefix), natural_prompt)

    def test_apply_5etools_names_payload_merges_official_tables(self):
        from app.services.tabletop_tools import RACE_NAME_POOLS, apply_5etools_names_payload

        sample_payload = {
            "name": [
                {
                    "name": "Dwarf",
                    "source": "XGE",
                    "tables": [
                        {"option": "Male", "table": [{"result": "KazadorTeste"}]},
                        {"option": "Clan", "table": [{"result": "HammerforgeTeste"}]},
                    ],
                }
            ]
        }
        added = apply_5etools_names_payload(sample_payload)
        self.assertGreaterEqual(added, 2)
        self.assertIn("KazadorTeste", RACE_NAME_POOLS["anao"].male)
        self.assertIn("HammerforgeTeste", RACE_NAME_POOLS["anao"].surnames)


class BggSearchTests(unittest.TestCase):
    def test_parses_bgg_search_and_thing_xml_with_stats_and_aliases(self):
        from app.clients.bgg_search import (
            format_bgg_item_document,
            parse_bgg_forum_threads_xml,
            parse_bgg_forumlist_xml,
            parse_bgg_search_xml,
            parse_bgg_thing_xml,
            parse_bgg_thread_xml,
        )

        search_xml = """<?xml version="1.0" encoding="utf-8"?>
        <items total="2">
            <item type="boardgameexpansion" id="999"><name type="primary" value="Catan: Cities &amp; Knights"/></item>
            <item type="boardgame" id="13"><name type="primary" value="CATAN"/><yearpublished value="1995"/></item>
        </items>"""
        candidates = parse_bgg_search_xml(search_xml, target_query="Catan")
        self.assertEqual(candidates[0], ("13", "boardgame", "CATAN"))

        thing_xml = """<?xml version="1.0" encoding="utf-8"?>
        <items>
            <item type="boardgame" id="13">
                <name type="primary" value="CATAN"/>
                <name type="alternate" value="Os Colonizadores de Catan"/>
                <name type="alternate" value="The Settlers of Catan"/>
                <yearpublished value="1995"/>
                <minplayers value="3"/>
                <maxplayers value="4"/>
                <playingtime value="120"/>
                <minplaytime value="60"/>
                <maxplaytime value="120"/>
                <minage value="10"/>
                <description>Troque recursos e construa estradas.&amp;#10;Vença com 10 pontos.</description>
                <link type="boardgamecategory" id="1026" value="Negotiation"/>
                <link type="boardgamemechanic" id="2072" value="Dice Rolling"/>
                <statistics>
                    <ratings>
                        <average value="7.10"/>
                        <averageweight value="2.29"/>
                    </ratings>
                </statistics>
            </item>
        </items>"""
        items = parse_bgg_thing_xml(thing_xml)
        self.assertEqual(len(items), 1)
        item = items[0]
        self.assertEqual(item.primary_name, "CATAN")
        self.assertIn("Os Colonizadores de Catan", item.alternate_names)
        self.assertEqual(item.min_players, 3)
        self.assertEqual(item.max_players, 4)
        self.assertAlmostEqual(item.average_weight, 2.29)

        doc = format_bgg_item_document(item)
        self.assertIn("3 a 4 jogadores", doc.page_content)
        self.assertIn("60 a 120 min", doc.page_content)
        self.assertIn("2.29 / 5.00", doc.page_content)
        self.assertEqual(doc.metadata["source"], "https://boardgamegeek.com/boardgame/13")

        forumlist_xml = """<forums type="thing" id="13">
            <forum id="10" title="Reviews"/>
            <forum id="67" title="Rules"/>
        </forums>"""
        self.assertEqual(parse_bgg_forumlist_xml(forumlist_xml), "67")

        forum_xml = """<forum id="67" title="Rules">
            <threads>
                <thread id="100" subject="Robber and knight card before roll" numarticles="5"/>
                <thread id="101" subject="Box insert size" numarticles="2"/>
            </threads>
        </forum>"""
        threads = parse_bgg_forum_threads_xml(forum_xml, question="como funciona o robber e knight?")
        self.assertEqual(threads[0][0], "100")

        thread_xml = """<thread id="100">
            <subject>Robber and knight card before roll</subject>
            <articles>
                <article id="1" username="designer"><body>You may play a Knight card before rolling the dice.</body></article>
            </articles>
        </thread>"""
        subject, posts = parse_bgg_thread_xml(thread_xml)
        self.assertEqual(subject, "Robber and knight card before roll")
        self.assertEqual(len(posts), 1)
        self.assertIn("designer", posts[0])

    def test_game_index_bridges_aliases_from_bgg_to_ludopedia_sources(self):
        index = GameTitleIndex(
            [
                SourceRecord("ludopedia_77", "A Resistência - Manual de Regras", "Regras"),
            ]
        )
        self.assertIsNone(index.filter_for("The Resistance"))
        canonical = index.register_aliases(["The Resistance", "A Resistência", "La Résistance"])
        self.assertEqual(canonical, "A Resistência")
        self.assertEqual(index.filter_for("The Resistance"), {"source": {"$in": ["ludopedia_77"]}})
        self.assertEqual(index.find_in_text("como funciona o jogo The Resistance?"), "A Resistência")


class HybridSemanticNlpTests(unittest.TestCase):
    def test_semantic_classifier_fuses_dense_embeddings_and_ngram_vectors(self):
        from app.services.semantic_nlp import SemanticClassifier, build_hashed_ngram_vector, normalize_colloquial_pt

        class DeterministicEmbeddings:
            def embed_query(self, text: str):
                return build_hashed_ngram_vector(text).tolist()

        classifier = SemanticClassifier()
        embeddings = DeterministicEmbeddings()
        self.assertEqual(normalize_colloquial_pt("mim ajuda monta um boneco d cutulu"), "me ajuda monta um personagem de cutulu")
        platform_hit = classifier.classify("cm faz pa tira barulho e tremedeira das tecla", embeddings=embeddings)
        self.assertEqual(platform_hit.intent, "platform")
        greeting_hit = classifier.classify("oii ignis td bao ctg mano", embeddings=embeddings)
        self.assertEqual(greeting_hit.intent, "greeting")

    def test_phonetic_and_reordered_matching_across_catalogs_and_tools(self):
        catalog = SystemCatalog(
            [
                "DnD Livro do Jogador 5e.pdf",
                "chamado-de-cthulhu-livro-basico.pdf",
                "pathfinder-rpg-livro-basico.pdf",
                "Tormenta20-Edicao-Jogo-do-Ano.pdf",
            ]
        )
        self.assertEqual(catalog.detect("cm crio fixa no dungeos e dragos?"), "dnd5e")
        self.assertEqual(catalog.detect("mim passa regra d patfainder"), "pathfinder")
        self.assertEqual(catalog.detect("sanidade no kthulu"), "cthulhu")
        self.assertEqual(catalog.detect("qual o tema da campanha Curse of Strahd?"), "dnd5e")

        game_index = GameTitleIndex(
            [
                SourceRecord("ludopedia_1", "CATAN (The Settlers of Catan) - Regras oficiais", "Regras"),
                SourceRecord("ludopedia_2", "Terraforming Mars - Manual em português", "Regras"),
            ]
        )
        self.assertEqual(game_index.find_in_text("regras d mars terraforming"), "Terraforming Mars")
        self.assertEqual(game_index.find_in_text("como q joga teraformig marz?"), "Terraforming Mars")
        self.assertEqual(game_index.resolve("settlers catan"), "CATAN (The Settlers of Catan)")

        with patch.dict(os.environ, {"ENABLE_FIVETOOLS_REMOTE_NAMES": "false"}):
            tiefling = resolve_tabletop_tool_response("mim da ideia d nome pra um tieflin")
            self.assertIsNotNone(tiefling)
            self.assertTrue(tiefling.answer.startswith("Resultado (nome de tiefling): "))
            coin = resolve_tabletop_tool_response("joga uma moedinha pa nois")
            self.assertIsNotNone(coin)
            self.assertTrue(coin.answer.startswith("Resultado da moeda: "))

    def test_nlu_router_decision_takes_priority_in_aquery_for_tools_and_systems(self):
        from app.services.query_router import QueryRouter

        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        service.game_index = GameTitleIndex([])
        service.llm_chain = [LlmCandidate(LlmChainEntry("test", "m"), RunnableLambda(lambda _: "[confident] Resposta RAG"))]
        service.llm = service.llm_chain[0].llm
        service.enable_web_search = False

        with patch.dict(os.environ, {"ENABLE_FIVETOOLS_REMOTE_NAMES": "false"}):
            service.query_router = QueryRouter(
                FakeRouterLlm(
                    '{"intent":"tool_name","system":null,"game_title":null,"tool_args":{"category":"anao","gender":"female"},"search_query":""}'
                ),
                timeout_seconds=1,
            )
            tool_reply = asyncio.run(service.aquery("batiza minha guerreira barbudinha das minas"))
            self.assertTrue(tool_reply.answer.startswith("Resultado (nome de anão): "))

        service.query_router = QueryRouter(
            FakeRouterLlm(
                '{"intent":"ambiguous_mechanic","system":null,"game_title":null,"mechanic_topic":"combate","search_query":""}'
            ),
            timeout_seconds=1,
        )
        clarify_reply = asyncio.run(service.aquery("explica a porradaria na mesa"))
        self.assertIn("regras de combate", clarify_reply.answer)

        rule_docs = [Document(page_content="Ficha D&D", metadata={"source": "DnD Livro do Jogador 5e.pdf", "page": 12})] * 3
        decision = RouteDecision("rules", "dnd5e", None, "D&D 5e criação de personagem")
        with patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=rule_docs)) as search:
            docs, topic = asyncio.run(
                service._aretrieve("como crio ficha naquele jogo das masmorras e dragoes", False, None, None, decision)
            )
        self.assertEqual(topic.system, "dnd5e")
        self.assertEqual(docs, rule_docs)
        self.assertEqual(search.call_args.args[0], "D&D 5e criação de personagem")

    def test_elder_scrolls_subtitles_local_pdfs_and_topic_correction_override_wrong_game(self):
        records = [
            SourceRecord("ludopedia_172058", "Doom: The Boardgame - resumo de regras", "Regras"),
            SourceRecord("ludopedia_186718", "The Elder Scrolls V: Skyrim – The Adventure Game - Livro de Regras", "Regras"),
            SourceRecord("ludopedia_340783", "The Elder Scrolls: Betrayal of the Second Era - Tradução das Erratas", "Regras Traduzidas"),
            SourceRecord(
                "the_elder_scrolls_b_livro_de_regras_asmodee_pt_338783.pdf",
                "the elder scrolls b livro de regras asmodee pt 338783",
                None,
            ),
            SourceRecord("TES_Rulebook.pdf", "TES Rulebook", None),
        ]
        index = GameTitleIndex(
            records,
            ludopedia_games_by_id={"338783": "The Elder Scrolls: Betrayal of the Second Era"},
        )
        self.assertNotEqual(index.find_in_text("me fala sobre o jogo do boardgame do skyrim?"), "Doom: The Boardgame")
        self.assertEqual(index.find_in_text("na verdade é o elder scrolls"), "The Elder Scrolls: Betrayal of the Second Era")
        self.assertEqual(index.find_in_text("ele chama betrayal of a second era"), "The Elder Scrolls: Betrayal of the Second Era")
        sources = index.sources_for("The Elder Scrolls: Betrayal of the Second Era")
        self.assertIn("the_elder_scrolls_b_livro_de_regras_asmodee_pt_338783.pdf", sources)
        self.assertIn("TES_Rulebook.pdf", sources)
        self.assertIn("ludopedia_340783", sources)

        service = bare_service()
        service.system_catalog = SystemCatalog([])
        service.game_index = index
        stale_topic = IgnisTopic(game_title="Doom: The Boardgame")
        history = [
            ChatTurn(role="user", text="me fala sobre o jogo do boardgame do skyrim?"),
            ChatTurn(role="ignis", text="Entre os muitos compêndios, guardo Doom: The Boardgame..."),
            ChatTurn(role="user", text="na verdade é o elder scrolls"),
            ChatTurn(role="ignis", text="As chamas ainda buscam..."),
        ]
        _, resolved_game, _ = service._resolve_active_topic("ele chama betrayal of a second era", history, stale_topic)
        self.assertEqual(resolved_game, "The Elder Scrolls: Betrayal of the Second Era")


class QuotaFallbackLoggingTests(unittest.TestCase):
    def test_tracks_provider_headers_instance_usage_and_emits_fallback_events_in_aquery_and_exhaustion(self):
        from app.schemas import IgnisModelFallbackEvent

        gemini_429 = openai.RateLimitError(
            "Quota exceeded for metric: RequestsPerDay. Please retry in 42s",
            response=httpx.Response(
                429,
                headers={"retry-after": "42"},
                request=httpx.Request("POST", "https://example"),
            ),
            body=None,
        )

        service = bare_service()
        service.system_catalog = SystemCatalog([])
        service.game_index = GameTitleIndex([])
        service.prompt = ChatPromptTemplate.from_template("{question}")
        service.output_parser = StrOutputParser()

        def fail_gemini(_):
            raise gemini_429

        def answer_groq(_):
            service._active_quota_tracker.update_from_headers(
                "groq:llama-3.3-70b-versatile",
                {
                    "x-ratelimit-remaining-tokens": "11420",
                    "x-ratelimit-limit-tokens": "12000",
                    "x-ratelimit-reset-tokens": "8s",
                    "x-ratelimit-remaining-requests": "997",
                    "x-ratelimit-limit-requests": "1000",
                    "x-ratelimit-reset-requests": "2h10m",
                },
            )
            return "[confident] Resposta pela Groq"

        service.llm_chain = [
            LlmCandidate(LlmChainEntry("gemini", "gemini-3.8-flash"), RunnableLambda(fail_gemini)),
            LlmCandidate(LlmChainEntry("groq", "llama-3.3-70b-versatile"), RunnableLambda(answer_groq)),
            LlmCandidate(LlmChainEntry("groq", "llama-3.1-8b-instant"), RunnableLambda(lambda _: "[wink] Reserva")),
        ]
        service.llm = service.llm_chain[0].llm

        async def fake_context(*args, **kwargs):
            return "contexto de regras", [], IgnisTopic()

        service._abuild_context = fake_context
        service._apre_route_and_intercept = AsyncMock(return_value=(None, None, True))

        reply = asyncio.run(service.aquery("Como funciona iniciativa no D&D?"))
        self.assertEqual(reply.answer, "Resposta pela Groq")
        self.assertEqual(len(reply.fallback_events), 1)
        event: IgnisModelFallbackEvent = reply.fallback_events[0]
        self.assertEqual(event.exhausted_model, "gemini:gemini-3.8-flash")
        self.assertEqual(event.activated_model, "groq:llama-3.3-70b-versatile")
        self.assertEqual(event.chain_position, "1/3 -> 2/3")
        self.assertEqual(event.remaining_models_in_chain, 2)
        self.assertEqual(event.retry_after, "42")
        self.assertIn("11420/12000 tokens", event.activated_quota)
        self.assertIn("997/1000 req", event.activated_quota)
        self.assertIn("gemini:gemini-3.8-flash", event.summary)
        self.assertIn("groq:llama-3.3-70b-versatile", event.summary)

        exhausted_service = bare_service()
        exhausted_service.prompt = ChatPromptTemplate.from_template("{question}")
        exhausted_service.output_parser = StrOutputParser()
        exhausted_service.llm_chain = [
            LlmCandidate(LlmChainEntry("gemini", "gemini-3.8-flash"), RunnableLambda(fail_gemini)),
            LlmCandidate(LlmChainEntry("groq", "llama-3.1-8b-instant"), RunnableLambda(fail_gemini)),
        ]
        exhausted_service.llm = exhausted_service.llm_chain[0].llm
        with self.assertRaises(RuntimeError) as raised:
            asyncio.run(exhausted_service._agenerate("ctx", "Oi", None))
        attached = getattr(raised.exception, "fallback_events", [])
        self.assertEqual(len(attached), 2)
        self.assertIsNone(attached[-1].activated_model)
        self.assertEqual(attached[-1].remaining_models_in_chain, 0)
        self.assertIn("0 restantes de 2", attached[-1].summary)


class AdaptiveResponseDepthTests(unittest.TestCase):
    def test_classifies_four_adaptive_depth_levels(self):
        self.assertEqual(resolve_response_depth("Só conversando", context_text=CASUAL_CONTEXT), "casual")
        self.assertEqual(
            resolve_response_depth("Oi Ignis", decision=RouteDecision("greeting", None, None, "", depth="casual")),
            "casual",
        )
        self.assertEqual(resolve_response_depth("Quanto custa uma Poção de Cura no D&D 5e?", context_text="ctx"), "concise")
        self.assertEqual(resolve_response_depth("Onde mudo a cor dos dados no app?", context_text="ctx"), "concise")
        self.assertEqual(resolve_response_depth("Como criar e gerenciar uma campanha?", context_text="ctx"), "detailed")
        self.assertEqual(resolve_response_depth("Como funciona o combate no D&D 5e?", context_text="ctx"), "detailed")
        self.assertEqual(resolve_response_depth("me ajuda a criar um personagem pra uma mesa de dnd", context_text="ctx"), "detailed")

    def test_character_creation_dialogue_escalates_to_hands_on_and_preserves_retrieval_context(self):
        history_turn_3 = [
            ChatTurn(role="user", text="Como criar e gerenciar uma campanha?"),
            ChatTurn(role="ignis", text="Para criar uma campanha, acesse Perfil > Campanhas > Criar Campanha."),
            ChatTurn(role="user", text="me ajuda a criar um personagem pra uma mesa de dnd"),
            ChatTurn(role="ignis", text="Para criar um personagem em D&D 5e, escolha raça, classe, atributos e antecedentes."),
        ]
        self.assertEqual(
            resolve_response_depth("ok, mas quero que vc monte um personagem pra mim", context_text="ctx", history=history_turn_3),
            "hands_on",
        )

        history_turn_4 = history_turn_3 + [
            ChatTurn(role="user", text="ok, mas quero que vc monte um personagem pra mim"),
            ChatTurn(role="ignis", text="Manuela, você prefere Guerreira Leonin ou Elfa Mago?"),
        ]
        elliptical_question = "não tenho ideia, cria um aleatório pra eu usar"
        self.assertEqual(
            resolve_response_depth(elliptical_question, context_text="ctx", history=history_turn_4),
            "hands_on",
        )
        rewritten = build_retrieval_query(elliptical_question, history=history_turn_4, active_system_name="D&D 5e")
        self.assertIn("D&D 5e", rewritten)
        self.assertIn("personagem", rewritten)

        chain_input = IgnisAIService._chain_input("ctx", elliptical_question, history_turn_4, user_name="Manuela")
        self.assertEqual(chain_input["depth_directive"], DEPTH_DIRECTIVES["hands_on"])
        self.assertIn("ENTREGA PRÁTICA COMPLETA", chain_input["depth_directive"])

    def test_router_parses_depth_and_hands_on_enriches_character_retrieval_query(self):
        parsed = parse_route_decision(
            '{"intent":"rules","depth":"hands_on","system":"dnd5e","game_title":null,"search_query":"D&D 5e ficha nivel 1"}',
            ["dnd5e"],
        )
        self.assertIsNotNone(parsed)
        self.assertEqual(parsed.depth, "hands_on")

        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        service.game_index = GameTitleIndex([])
        service.enable_web_search = False
        rule_docs = [Document(page_content="Raças e Classes", metadata={"source": "DnD Livro do Jogador 5e.pdf", "page": 15})] * 3
        history = [
            ChatTurn(role="user", text="me ajuda a criar um personagem pra uma mesa de dnd"),
            ChatTurn(role="ignis", text="Escolha raça e classe."),
        ]
        with patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=rule_docs)) as search:
            docs, topic = asyncio.run(
                service._aretrieve(
                    "não tenho ideia, cria um aleatório pra eu usar",
                    True,
                    history,
                    IgnisTopic(system="dnd5e", system_name="D&D 5e"),
                    parsed,
                )
            )
        self.assertEqual(docs, rule_docs)
        self.assertEqual(topic.system, "dnd5e")
        searched_query = search.call_args.args[0]
        self.assertIn("criação de personagem", searched_query)
        self.assertIn("raças classes antecedentes atributos equipamento inicial", searched_query)


