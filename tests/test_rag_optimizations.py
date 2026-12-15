import asyncio
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import AsyncMock

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

from app.schemas import AskIgnisResponse, ChatTurn, IgnisTopic
from app.services.ai_service import IgnisAIService, TABLEFORGE_APP_GUIDE
from app.repositories.game_index import GameTitleIndex, SourceRecord
from app.repositories.hybrid_search import (
    ChromaLexicalSearcher,
    build_fts5_match_expression,
    extract_lexical_terms,
    reciprocal_rank_fusion,
)
from app.repositories.system_catalog import SystemCatalog
from app.services.chunking import (
    ParentDocumentResolver,
    build_hierarchical_chunks,
    merge_overlapping_texts,
    split_semantic_units,
)
from app.services.query_router import QueryRouter
from app.services.reranker import (
    compress_platform_guide,
    enforce_context_token_budget,
    lightweight_rerank,
)
from app.services.response_cache import (
    CachedEmbeddings,
    ScopedResponseCache,
    build_cache_scope_key,
)


def bare_service() -> IgnisAIService:
    return IgnisAIService.__new__(IgnisAIService)


class CountingEmbeddings(Embeddings):
    def __init__(self) -> None:
        self.calls: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        self.calls.append(text)
        lowered = text.lower()
        if "morte" in lowered or "death" in lowered:
            return [1.0, 0.05, 0.0]
        if "bola de fogo" in lowered or "fireball" in lowered:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]


def create_temp_chroma_sqlite(root: Path, rows: list[tuple[int, str, str, int, str, str]]) -> None:
    db_path = root / "chroma.sqlite3"
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("CREATE TABLE embeddings (id INTEGER PRIMARY KEY, segment_id TEXT, embedding_id TEXT)")
        conn.execute(
            """
            CREATE TABLE embedding_metadata (
                id INTEGER,
                key TEXT,
                string_value TEXT,
                int_value INTEGER,
                float_value REAL,
                bool_value INTEGER,
                PRIMARY KEY (id, key)
            )
            """
        )
        conn.execute("CREATE VIRTUAL TABLE embedding_fulltext_search USING fts5(string_value, tokenize='trigram')")
        for row_id, emb_id, source, page, category, document in rows:
            conn.execute("INSERT INTO embeddings (id, segment_id, embedding_id) VALUES (?, 'seg', ?)", (row_id, emb_id))
            conn.execute(
                "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'source', ?)",
                (row_id, source),
            )
            conn.execute(
                "INSERT INTO embedding_metadata (id, key, int_value) VALUES (?, 'page', ?)",
                (row_id, page),
            )
            if category:
                conn.execute(
                    "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'category', ?)",
                    (row_id, category),
                )
            conn.execute(
                "INSERT INTO embedding_metadata (id, key, string_value) VALUES (?, 'chroma:document', ?)",
                (row_id, document),
            )
            conn.execute(
                "INSERT INTO embedding_fulltext_search (rowid, string_value) VALUES (?, ?)",
                (row_id, document),
            )
        conn.commit()
    finally:
        conn.close()


class HierarchicalChunkingAndParentTests(unittest.TestCase):
    def test_semantic_splitter_respects_headings_and_builds_parent_child_hierarchy(self) -> None:
        text = (
            "# Combate\n"
            "No início do combate todos rolam iniciativa.\n\n"
            "## Testes Contra a Morte\n"
            "Ao cair a 0 pontos de vida você faz um teste de resistência contra a morte no início do turno. "
            "Com 3 sucessos você estabiliza; com 3 falhas você morre. "
            + ("Detalhes adicionais de combate em D&D 5e. " * 25)
            + "\n\n## Descanso Longo\n"
            "Um descanso longo dura 8 horas e recupera todos os pontos de vida."
        )
        units = split_semantic_units(text, chunk_size=500, overlap=80)
        self.assertGreaterEqual(len(units), 2)
        self.assertTrue(units[0].startswith("# Combate"))

        hierarchical = build_hierarchical_chunks("phb.pdf", text, parent_size=900, parent_overlap=100, child_size=320, child_overlap=60)
        self.assertGreaterEqual(len(hierarchical), 3)
        self.assertTrue(all(item.parent_id for item in hierarchical))
        self.assertTrue(all(len(item.child_text) <= 460 for item in hierarchical))

    def test_parent_resolver_deduplicates_explicit_parents_and_expands_legacy_neighbors(self) -> None:
        parent_text = "[Livro: PHB | Pág: 197]\n# Testes Contra a Morte\n3 sucessos estabiliza, 3 falhas morre."
        explicit_docs = [
            Document(
                page_content="3 sucessos estabiliza",
                metadata={"source": "phb.pdf", "page": 196, "parent_id": "phb::p197", "parent_text": parent_text},
            ),
            Document(
                page_content="3 falhas morre",
                metadata={"source": "phb.pdf", "page": 196, "parent_id": "phb::p197", "parent_text": parent_text},
            ),
        ]
        deduped = ParentDocumentResolver().resolve_and_deduplicate(explicit_docs, top_k=5, max_per_source=3)
        self.assertEqual(len(deduped), 1)
        self.assertEqual(deduped[0].page_content, parent_text)
        self.assertNotIn("parent_text", deduped[0].metadata)

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_temp_chroma_sqlite(
                root,
                [
                    (1, "phb::chunk_0", "phb.pdf", 10, "", "[Sistema: D&D | Pág: 11]\nInício da regra da magia Bola de Fogo. Alcance 45m."),
                    (2, "phb::chunk_1", "phb.pdf", 10, "", "[Sistema: D&D | Pág: 11]\nAlcance 45m. Causa 8d6 de dano de fogo em esfera de 6m."),
                    (3, "phb::chunk_2", "phb.pdf", 10, "", "[Sistema: D&D | Pág: 11]\nEm círculos superiores aumenta +1d6 por nível."),
                ],
            )
            legacy_hit = Document(
                page_content="[Sistema: D&D | Pág: 11]\nAlcance 45m. Causa 8d6 de dano de fogo em esfera de 6m.",
                metadata={"source": "phb.pdf", "page": 10, "_sqlite_rowid": 2, "_embedding_id": "phb::chunk_1"},
            )
            expanded = ParentDocumentResolver(chroma_dir=root).resolve_and_deduplicate([legacy_hit], top_k=5, max_per_source=3)
            self.assertEqual(len(expanded), 1)
            self.assertIn("Início da regra", expanded[0].page_content)
            self.assertIn("8d6 de dano", expanded[0].page_content)
            self.assertIn("círculos superiores", expanded[0].page_content)
            self.assertEqual(expanded[0].page_content.count("Alcance 45m."), 1)
            self.assertEqual(merge_overlapping_texts("abc def ghi jkl", "def ghi jkl mno"), "abc def ghi jkl mno")


class HybridSearchAndRerankTests(unittest.TestCase):
    def test_lexical_search_respects_scope_filter_and_rrf_fuses_rankings(self) -> None:
        terms = extract_lexical_terms("Como funciona a magia Bola de Fogo (Fireball) CD 15?")
        self.assertIn("Fireball", terms)
        self.assertIsNotNone(build_fts5_match_expression(terms))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            create_temp_chroma_sqlite(
                root,
                [
                    (1, "5e::fireball", "5etools:spells-phb", 241, "", "Fireball: A bright streak flashes and deals 8d6 fire damage."),
                    (2, "pf2e::fireball", "pf2etools:spells-crb", 338, "", "Fireball: A roaring blast of flame deals 6d6 fire damage."),
                    (3, "ludo::catan", "ludopedia_1", 2, "Regras", "Catan: Construa estradas e ganhe 10 pontos de vitória."),
                ],
            )
            searcher = ChromaLexicalSearcher(root)
            scoped = searcher.search("Fireball", {"source": {"$in": ["5etools:spells-phb"]}}, k=5)
            self.assertEqual(len(scoped), 1)
            self.assertEqual(scoped[0].metadata["source"], "5etools:spells-phb")

            cat_scoped = searcher.search("estradas Catan", {"category": {"$in": ["Regras"]}}, k=5)
            self.assertEqual(len(cat_scoped), 1)
            self.assertEqual(cat_scoped[0].metadata["source"], "ludopedia_1")

        doc_a = Document(page_content="Texto genérico sobre magia", metadata={"source": "a", "page": 1, "_embedding_id": "id-a"})
        doc_b = Document(page_content="Fireball causa 8d6 de dano de fogo CD 15", metadata={"source": "a", "page": 2, "_embedding_id": "id-b"})
        doc_c = Document(page_content="Outro trecho", metadata={"source": "b", "page": 1, "_embedding_id": "id-c"})

        fused = reciprocal_rank_fusion([doc_a, doc_b], [doc_b, doc_c], limit=5)
        self.assertEqual(fused[0].metadata["_embedding_id"], "id-b")
        self.assertTrue(fused[0].metadata.get("_hybrid_both"))

        reranked = lightweight_rerank("Fireball 8d6 CD 15", [doc_a, doc_b])
        self.assertEqual(reranked[0].metadata["_embedding_id"], "id-b")

    def test_token_budget_and_platform_guide_compression(self) -> None:
        docs = [
            Document(page_content="A" * 2400, metadata={"source": "s1"}),
            Document(page_content="B" * 2400, metadata={"source": "s2"}),
            Document(page_content="C" * 2400, metadata={"source": "s3"}),
        ]
        budgeted = enforce_context_token_budget(docs, max_tokens=700)
        total_chars = sum(len(d.page_content) for d in budgeted)
        self.assertLessEqual(total_chars, 3000)

        compressed = compress_platform_guide(TABLEFORGE_APP_GUIDE, "onde mudo a aparência e skin dos dados 3d?", max_sections=2)
        self.assertIn("BANDEJA DE DADOS 3D", compressed)
        self.assertLess(len(compressed), len(TABLEFORGE_APP_GUIDE) * 0.6)


class ScopedCacheAndLatencyBypassTests(unittest.TestCase):
    def test_cached_embeddings_and_scoped_response_cache_isolation(self) -> None:
        base_emb = CountingEmbeddings()
        cached_emb = CachedEmbeddings(base_emb, max_entries=32)
        v1 = cached_emb.embed_query("teste contra a morte")
        v2 = cached_emb.embed_query("teste contra a morte")
        self.assertEqual(v1, v2)
        self.assertEqual(len(base_emb.calls), 1)
        self.assertEqual(cached_emb.cache_hits, 1)

        cache = ScopedResponseCache(max_entries=16, ttl_seconds=60.0, semantic_threshold=0.95)
        app_scope = build_cache_scope_key("app", "dnd5e", None, None, "cfg1", "k1")
        panel_scope = build_cache_scope_key("panel", "dnd5e", None, None, "cfg1", "k1")
        new_cfg_scope = build_cache_scope_key("app", "dnd5e", None, None, "cfg2", "k1")

        reply = AskIgnisResponse(
            answer="Três sucessos estabilizam o personagem.",
            expression="confident",
            source_documents=[],
            topic=IgnisTopic(system="dnd5e", system_name="D&D 5e"),
        )
        q_vec = cached_emb.embed_query("como funciona o teste contra a morte?")
        cache.store(app_scope, "Como funciona o teste contra a morte?", reply, query_vector=q_vec)

        hit, status = cache.lookup(app_scope, "como funciona o teste contra a morte?")
        self.assertEqual(status, "hit_exact")
        self.assertIsNotNone(hit)

        sem_vec = cached_emb.embed_query("me explica death saving throw")
        sem_hit, sem_status = cache.lookup(app_scope, "como faz death saving throw?", query_vector=sem_vec)
        self.assertEqual(sem_status, "hit_semantic")
        self.assertIsNotNone(sem_hit)

        panel_miss, panel_status = cache.lookup(panel_scope, "Como funciona o teste contra a morte?", query_vector=q_vec)
        self.assertIsNone(panel_miss)
        self.assertEqual(panel_status, "miss")

        cfg_miss, cfg_status = cache.lookup(new_cfg_scope, "Como funciona o teste contra a morte?", query_vector=q_vec)
        self.assertIsNone(cfg_miss)
        self.assertEqual(cfg_status, "miss")

        _, non_cacheable_status = cache.lookup(app_scope, "cria um personagem aleatório pra mim")
        self.assertEqual(non_cacheable_status, "bypass")

    def test_router_bypass_skips_llm_on_clear_queries_and_caches_aquery(self) -> None:
        service = bare_service()
        service.system_catalog = SystemCatalog(["DnD Livro do Jogador 5e.pdf"])
        service.game_index = GameTitleIndex([SourceRecord("ludopedia_1", "CATAN - Regras", "Regras")])
        service.embeddings = CachedEmbeddings(CountingEmbeddings())
        service.enable_web_search = False
        service.enable_hybrid_search = False
        service.enable_parent_retrieval = False
        service.response_cache = ScopedResponseCache(max_entries=16, ttl_seconds=60.0)
        service.prompt = ChatPromptTemplate.from_template("{question}")
        service.output_parser = StrOutputParser()

        llm_calls = 0

        def fake_answer(_):
            nonlocal llm_calls
            llm_calls += 1
            return "[confident] Três sucessos estabilizam."

        router_calls = 0

        class SpyRouterLlm:
            async def ainvoke(self, messages):
                nonlocal router_calls
                router_calls += 1
                return type(
                    "Reply",
                    (),
                    {"content": '{"intent":"rules","system":"dnd5e","game_title":null,"search_query":"D&D 5e morte"}'},
                )()

        service.query_router = QueryRouter(SpyRouterLlm(), timeout_seconds=1.0)
        service.llm_chain = [type("Cand", (), {"label": "test:m", "llm": RunnableLambda(fake_answer)})()]
        service.llm = service.llm_chain[0].llm

        docs = [Document(page_content="Teste contra a morte: 3 sucessos estabilizam.", metadata={"source": "DnD Livro do Jogador 5e.pdf", "page": 196})]
        with unittest.mock.patch.object(service, "_asearch_vector_store", new=AsyncMock(return_value=docs)):
            r1 = asyncio.run(service.aquery("Como funciona o teste contra a morte no D&D 5e?"))
            r2 = asyncio.run(service.aquery("Como funciona o teste contra a morte no D&D 5e?"))
            self.assertEqual(router_calls, 0)
            self.assertEqual(llm_calls, 1)
            self.assertEqual(r1.answer, r2.answer)

            asyncio.run(
                service.aquery(
                    "e agora?",
                    history=[ChatTurn(role="user", text="Como funciona a magia Bola de Fogo?")],
                )
            )
            self.assertEqual(router_calls, 1)


if __name__ == "__main__":
    unittest.main()
