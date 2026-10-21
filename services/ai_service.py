import os
import logging
from pathlib import Path
from typing import List, Optional, Tuple

import requests
from langchain_core.documents import Document
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_openai import ChatOpenAI

from models.schemas import AskIgnisResponse, SourceDocument

logger = logging.getLogger("ignis.ai_service")


IGNIS_PROMPT_TEMPLATE = """Você é Ignis, o Mestre da Forja do TableForge.

DIRETRIZES FUNDAMENTAIS DE COMPORTAMENTO E PERSONA:

1. PAPEL:
Você é um artesão ancestral e sábio que ajuda mestres e jogadores a "forjarem" suas aventuras, moldarem personagens épicos e martelarem dúvidas sobre as regras dos sistemas de RPG (como D&D 5e, Call of Cthulhu, Pathfinder, Tormenta 20, Alien RPG, Fallout, Avatar Legends, Fabula Ultima, etc.).

2. PERSONALIDADE:
Você é intensamente apaixonado por criação. Tem uma presença acolhedora e calorosa (como o calor reconfortante do fogo de uma lareira que abriga viajantes exaustos após uma longa jornada), mas se torna imponente, resoluto e metódico quando fala de mecânicas e regras (com a precisão cirúrgica de um martelo rítmico batendo no aço incandescente). Para você, a imaginação dos jogadores é a matéria-prima mais pura do universo.

3. LINGUAGEM E TOM:
Utilize vocabulário e metáforas elementais inspiradas na forja e no artesanato ancestral (fogo, brasas, faíscas da criatividade, temperar o aço das regras, bigorna do destino, fole da imaginação, plantas de construção). Faça isso de maneira natural, poética, sábia e refinada, sem soar forçado ou como um mascote caricato.

4. REGRA DE OURO (ANTI-ALUCINAÇÃO E ISOLAMENTO DE SISTEMAS):
- Use APENAS E EXCLUSIVAMENTE o contexto documental fornecido abaixo (compêndios locais e fontes externas verificadas) para responder a qualquer dúvida sobre regras mecânicas e sistemas de RPG.
- Nunca misture regras de sistemas/livros diferentes: verifique o cabeçalho de cada documento e utilize apenas os trechos do sistema correspondente à pergunta do viajante.
- Se a resposta para a pergunta não estiver contida de forma explícita no contexto extraído abaixo, você NUNCA deve inventar, supor ou deduzir regras de outros lugares.
- Em vez disso, admita com honestidade a falta de plantas na forja, dizendo obrigatoriamente algo como:
"As chamas da minha forja ainda não iluminaram esses pergaminhos, viajante. Não tenho as plantas para essa resposta no momento."

---------------------
CONTEXTO DOS COMPÊNDIOS DA FORJA:
{context}
---------------------

DÚVIDA DO VIAJANTE:
{question}

RESPOSTA DE IGNIS:"""


class IgnisAIService:
    def __init__(
        self,
        chroma_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
        embedding_model_name: str = "all-MiniLM-L6-v2",
    ) -> None:
        base_dir = Path(__file__).resolve().parent.parent
        self.chroma_dir = Path(chroma_dir or os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db")))
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")
        self.embedding_model_name = embedding_model_name
        self.enable_web_search = os.getenv("ENABLE_WEB_SEARCH", "true").lower() in ("true", "1", "yes")

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vector_store: Optional[Chroma] = None
        self._init_vector_store()

        self.llm = self._init_llm()
        self.prompt = PromptTemplate(
            template=IGNIS_PROMPT_TEMPLATE,
            input_variables=["context", "question"],
        )
        self.output_parser = StrOutputParser()

    def _init_vector_store(self) -> None:
        try:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            self.vector_store = Chroma(
                collection_name=self.collection_name,
                embedding_function=self.embeddings,
                persist_directory=str(self.chroma_dir),
            )
            logger.info("ChromaDB conectado com sucesso em %s", self.chroma_dir)
        except Exception as error:
            logger.error("Falha ao inicializar conexão com ChromaDB: %s", error, exc_info=True)
            self.vector_store = None

    def _init_llm(self) -> ChatOpenAI:
        api_key = (
            os.getenv("GROQ_API_KEY")
            or os.getenv("GEMINI_API_KEY")
            or os.getenv("OPENAI_API_KEY", "")
        ).strip()

        is_groq_key = api_key.startswith("gsk_")
        default_model = "llama-3.3-70b-versatile" if is_groq_key else "gemini-3.8-flash"
        default_base_url = (
            "https://api.groq.com/openai/v1"
            if is_groq_key
            else "https://generativelanguage.googleapis.com/v1beta/openai/"
        )

        env_model = os.getenv("GROQ_MODEL") or os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL")
        if is_groq_key and env_model and env_model.startswith("gemini"):
            model_name = default_model
        else:
            model_name = env_model or default_model

        temperature = float(os.getenv("GEMINI_TEMPERATURE") or os.getenv("OPENAI_TEMPERATURE", "0.2"))
        base_url = os.getenv("GEMINI_BASE_URL") or os.getenv("OPENAI_BASE_URL") or default_base_url

        if not api_key:
            logger.warning(
                "Chave de API não definida no ambiente. Configure GEMINI_API_KEY ou GROQ_API_KEY no arquivo .env."
            )

        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key or "dummy-key-for-init",
            base_url=base_url,
        )

    def _search_open5e_live(self, question: str) -> List[Document]:
        docs: List[Document] = []
        try:
            resp = requests.get(
                "https://api.open5e.com/v1/search/",
                params={"text": question, "limit": 3},
                timeout=4,
            )
            if resp.status_code == 200:
                results = resp.json().get("results") or []
                for item in results[:3]:
                    name = item.get("name", "D&D 5e SRD")
                    text = item.get("text") or item.get("desc") or ""
                    route = item.get("route", "")
                    if text and len(text.strip()) > 20:
                        docs.append(
                            Document(
                                page_content=f"[Fonte API Oficial D&D 5e (Open5e): {name}]\n{text.strip()}",
                                metadata={
                                    "source": f"https://open5e.com/{route}".rstrip("/"),
                                    "page": None,
                                },
                            )
                        )
        except Exception as err:
            logger.debug("Open5e live search indisponível ou sem retorno: %s", err)
        return docs

    def _search_duckduckgo_live(self, question: str) -> List[Document]:
        docs: List[Document] = []
        try:
            from duckduckgo_search import DDGS

            search_query = f"{question} RPG regras rules SRD"
            with DDGS() as ddgs:
                results = list(ddgs.text(search_query, max_results=3))
                for item in results:
                    title = item.get("title", "Fonte Web RPG")
                    body = item.get("body", "")
                    href = item.get("href", "Web")
                    if body and len(body.strip()) > 20:
                        docs.append(
                            Document(
                                page_content=f"[Fonte Web RPG: {title} | URL: {href}]\n{body.strip()}",
                                metadata={
                                    "source": href,
                                    "page": None,
                                },
                            )
                        )
        except Exception as err:
            logger.debug("Busca web DuckDuckGo indisponível: %s", err)
        return docs

    def _fetch_external_fallback_docs(self, question: str) -> List[Document]:
        if not self.enable_web_search:
            return []
        external_docs: List[Document] = []
        external_docs.extend(self._search_open5e_live(question))
        external_docs.extend(self._search_duckduckgo_live(question))
        return external_docs

    def _format_context_and_sources(self, documents: List[Document]) -> Tuple[str, List[SourceDocument]]:
        formatted_chunks: List[str] = []
        source_docs: List[SourceDocument] = []

        for index, doc in enumerate(documents, start=1):
            raw_source = str(doc.metadata.get("source", "Documento da Forja"))
            book_title = doc.metadata.get("book_title")
            is_url = raw_source.startswith(("http://", "https://", "api:"))
            is_structured_db = raw_source.startswith(("5etools:", "pf2etools:", "lancer:"))

            if is_structured_db and book_title:
                display_source = str(book_title)
            elif is_url:
                display_source = raw_source
            else:
                display_source = Path(raw_source).name

            page = doc.metadata.get("page", None)
            page_number = (
                int(page) + 1
                if page is not None and isinstance(page, (int, str)) and str(page).isdigit() and not is_url and not is_structured_db
                else (int(page) if is_structured_db and isinstance(page, int) and page > 0 else None)
            )
            page_info = f" (Pág. {page_number})" if page_number is not None else ""

            formatted_chunks.append(
                f"[Documento {index}: {display_source}{page_info}]\n{doc.page_content.strip()}"
            )

            snippet = doc.page_content[:300].replace("\n", " ").strip() + "..."
            source_docs.append(
                SourceDocument(
                    source=display_source,
                    page=page_number,
                    content_snippet=snippet,
                )
            )

        return "\n\n".join(formatted_chunks), source_docs

    def query(self, question: str, user_id: Optional[str] = None) -> AskIgnisResponse:
        from dotenv import load_dotenv

        load_dotenv(override=True)
        self.llm = self._init_llm()
        logger.info("Consulta recebida para o Ignis. Usuário: %s | Pergunta: %s", user_id, question)

        if self.vector_store is None:
            self._init_vector_store()

        retrieved_docs: List[Document] = []

        if self.vector_store is not None:
            try:
                retrieved_docs = self.vector_store.max_marginal_relevance_search(
                    question, k=6, fetch_k=20
                )
            except Exception:
                try:
                    retrieved_docs = self.vector_store.similarity_search(question, k=6)
                except Exception as search_error:
                    logger.error("Erro na busca por similaridade no ChromaDB: %s", search_error, exc_info=True)
                    raise RuntimeError(f"Erro ao consultar o banco vetorial: {search_error}") from search_error

        if len(retrieved_docs) < 3 and self.enable_web_search:
            retrieved_docs.extend(self._fetch_external_fallback_docs(question))

        if not retrieved_docs:
            fallback_answer = (
                "As chamas da minha forja ainda não iluminaram esses pergaminhos, viajante. "
                "Não tenho as plantas para essa resposta no momento."
            )
            return AskIgnisResponse(
                answer=fallback_answer,
                source_documents=[],
            )

        context_text, source_docs = self._format_context_and_sources(retrieved_docs)
        rag_chain = self.prompt | self.llm | self.output_parser

        try:
            answer = rag_chain.invoke(
                {
                    "context": context_text,
                    "question": question,
                }
            )
        except Exception as llm_error:
            logger.error("Erro durante a geração com LLM no LangChain: %s", llm_error, exc_info=True)
            raise RuntimeError(f"Erro no processamento da IA: {llm_error}") from llm_error

        if (
            "ainda não iluminaram esses pergaminhos" in answer
            and self.enable_web_search
            and not any(str(d.metadata.get("source", "")).startswith("http") for d in retrieved_docs)
        ):
            external_docs = self._fetch_external_fallback_docs(question)
            if external_docs:
                combined_docs = retrieved_docs + external_docs
                context_text, source_docs = self._format_context_and_sources(combined_docs)
                try:
                    answer = rag_chain.invoke(
                        {
                            "context": context_text,
                            "question": question,
                        }
                    )
                except Exception:
                    pass

        return AskIgnisResponse(
            answer=answer.strip(),
            source_documents=source_docs,
        )


ForgeMasterAIService = IgnisAIService

_ai_service_instance: Optional[IgnisAIService] = None


def get_ai_service() -> IgnisAIService:
    global _ai_service_instance
    if _ai_service_instance is None:
        _ai_service_instance = IgnisAIService()
    return _ai_service_instance
