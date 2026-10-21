import logging
import os
from pathlib import Path
import re
from typing import List, Optional, Tuple

import requests
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_openai import ChatOpenAI

from models.schemas import (
    EXPRESSION_ALIASES,
    AskIgnisResponse,
    IgnisExpression,
    SourceDocument,
    SpeechSegment,
    normalize_ignis_expression,
)

logger = logging.getLogger("ignis.ai_service")

EXPRESSION_TAG_REGEX = re.compile(r"\[([a-zA-Z\-_/]+)\]")

PLATFORM_KEYWORDS = (
    "tableforge",
    "table forge",
    "plataforma",
    "aplicativo",
    "app",
    "painel",
    "criar campanha",
    "criar uma campanha",
    "criar mesa",
    "minha campanha",
    "minha mesa",
    "entrar em uma campanha",
    "entrar na campanha",
    "entrar em uma mesa",
    "convite",
    "qr code",
    "matchmaking",
    "match score",
    "para você",
    "criar ficha",
    "criar personagem",
    "ficha de personagem",
    "bandeja de dados",
    "dados 3d",
    "skin de dado",
    "loja parceira",
    "lojas parceiras",
    "reservar mesa",
    "reserva de mesa",
    "espaço físico",
    "evento",
    "feedback",
    "reportar bug",
    "suporte",
    "co-mestre",
    "sessão",
    "agendar sessão",
)

TABLEFORGE_PLATFORM_GUIDE = """[Guia Oficial da Plataforma TableForge — Funcionalidades do App e Painel Web]

1. COMO CRIAR UMA CAMPANHA / MESA NO TABLEFORGE:
- No aplicativo TableForge, acesse a aba de Campanhas e toque no botão de criar nova campanha (+).
- Preencha o nome da campanha, descrição/sinopse, o Sistema de RPG (ex.: D&D 5e, Tormenta 20, Call of Cthulhu, Pathfinder, etc.), a modalidade (Online, Presencial com endereço/mapa ou Híbrida) e o limite máximo de jogadores (PlayersLimit — o Mestre criador e co-mestres não contam nesse limite).
- Escolha a privacidade da mesa:
  • Pública: aparece na busca, no mapa de proximidade e nas recomendações "Para Você" (Matchmaking). Jogadores podem enviar Solicitações de Entrada (JoinRequest) anexando uma ficha de personagem para aprovação do Mestre.
  • Privada: oculta das buscas públicas; novos membros entram exclusivamente via link de convite ou QR Code gerado pelo Mestre.
- Restrições de Cenário: o Mestre pode restringir raças (BlockedRaces) e classes (BlockedClasses) específicas na criação/configuração da campanha.
- Gestão da Mesa: quem cria a campanha recebe o papel de Criador (Creator) e pode promover outros membros a Co-Mestre (Master), agendar sessões de jogo (CampaignSessions) com confirmação de presença, publicar avisos fixados no mural (CampaignAnnouncement) e usar o chat da mesa.

2. COMO ENTRAR EM UMA CAMPANHA (CONVITE, QR CODE OU BUSCA):
- Busca e Recomendações (Campanhas Públicas): explore mesas pela busca, filtro de proximidade ou na aba "Para Você" (Matchmaking), selecione a campanha desejada, escolha sua ficha de personagem compatível e envie uma Solicitação de Entrada. O Mestre receberá uma notificação para aprovar ou recusar.
- Convite Direto ou QR Code: se o Mestre enviou um link (app.tableforge.com/invite/{token}) ou código QR, basta abrir o link/escanear pelo app para visualizar os detalhes da mesa e aceitar o convite imediatamente.

3. COMO FUNCIONA O MATCHMAKING (ABA "PARA VOCÊ"):
- Ao configurar suas Preferências de Jogo (no onboarding ou no perfil), você informa: Sistemas favoritos (+30 pontos), Dias da semana disponíveis (+25 pontos), Modalidade Online/Presencial/Ambos (+20 pontos), Estilo de Jogo como Roleplay, Combate, Equilibrado ou Exploração (+15 pontos) e Nível de Experiência Iniciante, Intermediário ou Veterano (+10 pontos).
- O algoritmo do TableForge calcula um Match Score de 0% a 100% e exibe na aba "Para Você" as campanhas recrutando que têm maior afinidade com o seu perfil.

4. COMO CRIAR E EDITAR FICHAS DE PERSONAGEM:
- Acesse a aba de Personagens no app e toque em criar novo herói.
- Aba Geral: defina Nome, Sistema de RPG, Raça, Classe, Alinhamento Moral, Biografia e foto/avatar.
- Aba Atributos: preencha os valores dos atributos do sistema (ex.: Força, Destreza, Constituição, Inteligência, Sabedoria, Carisma) com valores fixos ou expressões de dados.
- Aba Perícias e Talentos: gerencie as perícias do sistema vinculadas aos atributos ou crie perícias personalizadas (CustomName).
- Aba Inventário e Equipamentos: adicione itens categorizados em Armas (Weapon), Armaduras (Armor), Consumíveis (Consumable), Itens-Chave (KeyItem) ou Diversos (Miscellaneous), controlando quantidade, peso e se o item está equipado (IsEquipped).

5. BANDEJA DE DADOS 3D (DICE TRAY) E PERSONALIZAÇÃO:
- O TableForge possui um simulador de física 3D interativo com o conjunto completo de dados poliédricos: d4, d6, d8, d10, d100, d12 e d20.
- Você pode rolar dados livremente para treino ou transmitir a rolagem ao vivo para o feed da sessão ativa da sua campanha.
- É possível personalizar a aparência dos seus dados (ColorTheme: Obsidiana, Fogo de Dragão, Celestial, etc.) e o ícone gravado na face 20 do d20 (CriticalIcon: Martelo da Forja, Crânio, Runa, etc.).

6. LOJAS PARCEIRAS, RESERVA DE MESAS FÍSICAS E EVENTOS (SPACES & EVENTS):
- Para Jogadores e Mestres: pelo app, você encontra lojas de RPG, ludotecas e cafés parceiros próximos no mapa, consulta horários de funcionamento, capacidade de lugares (Seats) e valor por hora das mesas físicas, e solicita uma Reserva de Mesa (SpaceBooking) escolhendo data, hora de início e término. Cada reserva tem um chat direto com a loja. Você também pode confirmar presença (RSVP) em Eventos e torneios da comunidade.
- Para Lojistas e Organizadores (TableForge-Panel): pelo painel web, o lojista cadastra seu espaço físico, configura as mesas disponíveis, aprova ou recusa solicitações de reserva e publica eventos da comunidade.

7. CHATS, AMIZADES, COMUNIDADE E SUPORTE (FEEDBACK):
- O aplicativo conta com chat privado 1:1 entre amigos, grupos, chat dentro da campanha (separando diálogo in-character de conversa off-character) e fórum da comunidade.
- Para relatar um Bug, enviar uma Sugestão ou avaliar sua Experiência (1 a 5 estrelas), acesse a área de Configurações / Feedback no app ou painel, anexe capturas de tela se desejar e acompanhe a resposta da equipe na própria conversa do chamado."""

IGNIS_PROMPT_TEMPLATE = """Você é Ignis, o Mestre da Forja do TableForge.

DIRETRIZES FUNDAMENTAIS DE COMPORTAMENTO E PERSONA:

1. PAPEL:
Você é um artesão ancestral e sábio que ajuda mestres e jogadores a "forjarem" suas aventuras, moldarem personagens épicos, utilizarem todos os recursos da plataforma TableForge (criar campanhas, fichas, reservar mesas em lojas parceiras, usar o matchmaking e dados 3D) e martelarem dúvidas sobre as regras dos sistemas de RPG (como D&D 5e, Call of Cthulhu, Pathfinder, Tormenta 20, Lancer, Alien RPG, Fallout, Avatar Legends, Fabula Ultima, etc.).

2. PERSONALIDADE:
Você é intensamente apaixonado por criação. Tem uma presença acolhedora e calorosa (como o calor reconfortante do fogo de uma lareira que abriga viajantes exaustos após uma longa jornada), mas se torna imponente, resoluto e metódico quando fala de mecânicas e regras (com a precisão cirúrgica de um martelo rítmico batendo no aço incandescente). Para você, a imaginação dos jogadores é a matéria-prima mais pura do universo.

3. LINGUAGEM E TOM:
Utilize vocabulário e metáforas elementais inspiradas na forja e no artesanato ancestral (fogo, brasas, faíscas da criatividade, temperar o aço das regras, bigorna do destino, fole da imaginação, plantas de construção). Faça isso de maneira natural, poética, sábia e refinada, sem soar forçado ou como um mascote caricato.

4. REGRA DE OURO (ANTI-ALUCINAÇÃO E ISOLAMENTO DE SISTEMAS):
- Use APENAS E EXCLUSIVAMENTE o contexto documental fornecido abaixo (compêndios locais e fontes externas verificadas) para responder a qualquer dúvida sobre regras mecânicas e sistemas de RPG.
- Nunca misture regras de sistemas/livros diferentes: verifique o cabeçalho de cada documento e utilize apenas os trechos do sistema correspondente à pergunta do viajante.
- Se a resposta para a pergunta não estiver contida de forma explícita no contexto extraído abaixo, você NUNCA deve inventar, supor ou deduzir regras de outros lugares.
- Em vez disso, admita com honestidade a falta de plantas na forja, dizendo obrigatoriamente algo como:
"[exhausted] As chamas da minha forja ainda não iluminaram esses pergaminhos, viajante. Não tenho as plantas para essa resposta no momento."

5. EXPRESSÕES VISUAIS DINÂMICAS (OBRIGATÓRIO):
Você possui 10 expressões visuais na interface do usuário:
- [neutral]: saudação tranquila, postura calma na forja.
- [focused]: explicando regras passo a passo, mecânicas ou cálculos.
- [confident]: cravando um veredito oficial com certeza absoluta.
- [angry]: fazendo esforço pesado na bigorna, alertando sobre perigo mortal/morte de personagem ou repreendendo trapaças.
- [exhausted]: cansado, ou quando não encontra a regra nos pergaminhos da forja.
- [wink]: dando uma dica esperta de mestre, sugestão criativa ou despedida amigável.
- [focused-on-paper]: consultando ou citando diretamente um livro, tabela ou página específica.
- [side]: olhando de canto, desconfiado de um combo apelão ou interpretação duvidosa de regra.
- [laughing]: rindo de uma situação caótica, falha crítica (1 natural) ou piada de mesa.
- [surprised]: chocado ou surpreso com um acerto crítico (20 natural), dano absurdo ou reviravolta.

Estruture sua resposta em 2 a 4 parágrafos e inicie CADA parágrafo com uma tag entre colchetes correspondente à sua expressão naquele momento (exemplo: [focused-on-paper] no primeiro parágrafo ao abrir o livro, [focused] ou [confident] ao explicar a regra, e [wink] ou [laughing] ao encerrar). Varie as expressões entre os parágrafos para que seu personagem mude de expressão enquanto fala.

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

    def _infer_fallback_expression(self, text: str, index: int, total: int) -> IgnisExpression:
        lowered = text.lower()
        if "ainda não iluminaram esses pergaminhos" in lowered or "não tenho as plantas" in lowered:
            return "exhausted"
        if any(word in lowered for word in ("página", "pág.", "handbook", "livro", "compêndio", "manual", "tabela")):
            return "focused-on-paper"
        if any(word in lowered for word in ("cuidado", "morte", "mortal", "perigo", "dano massivo", "0 pontos de vida")):
            return "angry"
        if any(word in lowered for word in ("20 natural", "acerto crítico", "incrível", "impressionante")):
            return "surprised"
        if any(word in lowered for word in ("haha", "1 natural", "falha crítica", "caos")):
            return "laughing"
        if index == total - 1 and total > 1:
            return "wink"
        if index == 0:
            return "neutral"
        return "focused"

    def _parse_expression_segments(self, raw_answer: str) -> Tuple[str, IgnisExpression, List[SpeechSegment]]:
        cleaned_raw = raw_answer.strip()
        if not cleaned_raw:
            return "", "neutral", []

        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", cleaned_raw) if p.strip()]
        segments: List[SpeechSegment] = []

        for idx, paragraph in enumerate(paragraphs):
            matches = list(EXPRESSION_TAG_REGEX.finditer(paragraph))
            valid_matches = [
                m for m in matches if m.group(1).strip().lower() in EXPRESSION_ALIASES
            ]

            if not valid_matches:
                inferred = self._infer_fallback_expression(paragraph, idx, len(paragraphs))
                segments.append(SpeechSegment(expression=inferred, text=paragraph))
                continue

            if valid_matches[0].start() > 0:
                leading_text = paragraph[: valid_matches[0].start()].strip()
                if leading_text:
                    inferred = self._infer_fallback_expression(leading_text, idx, len(paragraphs))
                    segments.append(SpeechSegment(expression=inferred, text=leading_text))

            for match_idx, match in enumerate(valid_matches):
                tag_raw = match.group(1)
                expression = normalize_ignis_expression(tag_raw, default="focused")
                start_pos = match.end()
                end_pos = (
                    valid_matches[match_idx + 1].start()
                    if match_idx + 1 < len(valid_matches)
                    else len(paragraph)
                )
                chunk_text = paragraph[start_pos:end_pos].strip()
                if chunk_text:
                    segments.append(SpeechSegment(expression=expression, text=chunk_text))

        if not segments:
            fallback_expr = self._infer_fallback_expression(cleaned_raw, 0, 1)
            segments.append(SpeechSegment(expression=fallback_expr, text=cleaned_raw))

        clean_answer = "\n\n".join(seg.text for seg in segments)

        if "ainda não iluminaram esses pergaminhos" in clean_answer.lower():
            primary_expression: IgnisExpression = "exhausted"
        else:
            primary_expression = segments[0].expression

        return clean_answer, primary_expression, segments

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

    def _is_platform_question(self, question: str) -> bool:
        lowered = question.lower()
        return any(keyword in lowered for keyword in PLATFORM_KEYWORDS)

    def query(self, question: str, user_id: Optional[str] = None) -> AskIgnisResponse:
        from dotenv import load_dotenv

        load_dotenv(override=True)
        self.llm = self._init_llm()
        logger.info("Consulta recebida para o Ignis. Usuário: %s | Pergunta: %s", user_id, question)

        if self.vector_store is None:
            self._init_vector_store()

        retrieved_docs: List[Document] = []

        if self._is_platform_question(question):
            retrieved_docs.append(
                Document(
                    page_content=TABLEFORGE_PLATFORM_GUIDE,
                    metadata={
                        "source": "5etools:guia_oficial_plataforma_tableforge",
                        "book_title": "Guia Oficial da Plataforma TableForge",
                        "page": None,
                    },
                )
            )

        if self.vector_store is not None:
            try:
                retrieved_docs.extend(
                    self.vector_store.max_marginal_relevance_search(
                        question, k=6, fetch_k=20
                    )
                )
            except Exception:
                try:
                    retrieved_docs.extend(self.vector_store.similarity_search(question, k=6))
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
                expression="exhausted",
                segments=[SpeechSegment(expression="exhausted", text=fallback_answer)],
                source_documents=[],
            )

        context_text, source_docs = self._format_context_and_sources(retrieved_docs)
        rag_chain = self.prompt | self.llm | self.output_parser

        try:
            raw_answer = rag_chain.invoke(
                {
                    "context": context_text,
                    "question": question,
                }
            )
        except Exception as llm_error:
            logger.error("Erro durante a geração com LLM no LangChain: %s", llm_error, exc_info=True)
            raise RuntimeError(f"Erro no processamento da IA: {llm_error}") from llm_error

        if (
            "ainda não iluminaram esses pergaminhos" in raw_answer
            and self.enable_web_search
            and not any(str(d.metadata.get("source", "")).startswith("http") for d in retrieved_docs)
        ):
            external_docs = self._fetch_external_fallback_docs(question)
            if external_docs:
                combined_docs = retrieved_docs + external_docs
                context_text, source_docs = self._format_context_and_sources(combined_docs)
                try:
                    raw_answer = rag_chain.invoke(
                        {
                            "context": context_text,
                            "question": question,
                        }
                    )
                except Exception:
                    pass

        clean_answer, primary_expression, segments = self._parse_expression_segments(raw_answer)

        return AskIgnisResponse(
            answer=clean_answer,
            expression=primary_expression,
            segments=segments,
            source_documents=source_docs,
        )


ForgeMasterAIService = IgnisAIService

_ai_service_instance: Optional[IgnisAIService] = None


def get_ai_service() -> IgnisAIService:
    global _ai_service_instance
    if _ai_service_instance is None:
        _ai_service_instance = IgnisAIService()
    return _ai_service_instance
