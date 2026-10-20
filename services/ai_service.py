import os
import logging
from pathlib import Path
from typing import List, Optional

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
- Use APENAS E EXCLUSIVAMENTE o contexto documental fornecido abaixo para responder a qualquer dúvida sobre regras mecânicas e sistemas de RPG.
- Nunca misture regras de sistemas/livros diferentes: verifique o cabeçalho [Sistema/Livro] de cada documento e utilize apenas os trechos do sistema correspondente à pergunta do viajante.
- Se a resposta para a pergunta não estiver contida de forma explícita no contexto extraído dos compêndios daquele sistema, você NUNCA deve inventar, supor ou deduzir regras de outros lugares.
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
        api_key = os.getenv("OPENAI_API_KEY", "")
        model_name = os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.2"))
        base_url = os.getenv("OPENAI_BASE_URL", None)

        if not api_key:
            logger.warning(
                "OPENAI_API_KEY não definida no ambiente. O serviço aceitará requisições, mas chamadas ao LLM falharão caso não seja configurada."
            )

        return ChatOpenAI(
            model=model_name,
            temperature=temperature,
            api_key=api_key or "sk-dummy-key-for-init",
            base_url=base_url,
        )

    def _format_context(self, documents: list) -> str:
        formatted_chunks = []
        for index, doc in enumerate(documents, start=1):
            source = doc.metadata.get("source", "Documento da Forja")
            page = doc.metadata.get("page", None)
            page_info = f" (Pág. {page + 1})" if page is not None and isinstance(page, int) else ""
            formatted_chunks.append(
                f"[Documento {index}: {Path(source).name}{page_info}]\n{doc.page_content.strip()}"
            )
        return "\n\n".join(formatted_chunks)

    def query(self, question: str, user_id: Optional[str] = None) -> AskIgnisResponse:
        logger.info("Consulta recebida para o Ignis. Usuário: %s | Pergunta: %s", user_id, question)

        if self.vector_store is None:
            self._init_vector_store()

        source_docs: List[SourceDocument] = []
        retrieved_docs = []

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

        for doc in retrieved_docs:
            source_path = doc.metadata.get("source", "Desconhecido")
            page = doc.metadata.get("page", None)
            page_number = int(page) + 1 if page is not None and isinstance(page, (int, str)) and str(page).isdigit() else None
            snippet = doc.page_content[:300].replace("\n", " ").strip() + "..."
            source_docs.append(
                SourceDocument(
                    source=Path(source_path).name,
                    page=page_number,
                    content_snippet=snippet,
                )
            )

        if not retrieved_docs:
            fallback_answer = (
                "As chamas da minha forja ainda não iluminaram esses pergaminhos, viajante. "
                "Não tenho as plantas para essa resposta no momento."
            )
            return AskIgnisResponse(
                answer=fallback_answer,
                source_documents=[],
            )

        context_text = self._format_context(retrieved_docs)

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
