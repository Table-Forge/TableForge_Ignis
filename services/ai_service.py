import json
import logging
import os
from pathlib import Path
import re
from typing import List, Optional, Tuple
import unicodedata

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
    IgnisConfig,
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
    "aba",
    "menu",
    "configurações",
    "configuracoes",
    "engrenagem",
    "perfil",
    "explorar",
    "início",
    "inicio",
    "home",
    "notificações",
    "notificacoes",
    "mensagens",
    "criar campanha",
    "criar uma campanha",
    "como crio",
    "como criar",
    "onde crio",
    "onde fica",
    "como faço",
    "como faco",
    "criar mesa",
    "minha campanha",
    "minha mesa",
    "entrar em uma campanha",
    "entrar na campanha",
    "entrar em uma mesa",
    "solicitar vaga",
    "convite",
    "qr code",
    "matchmaking",
    "match score",
    "para você",
    "preferências de jogo",
    "preferencias de jogo",
    "criar ficha",
    "criar personagem",
    "ficha de personagem",
    "meus personagens",
    "bandeja de dados",
    "dados 3d",
    "aparência dos dados",
    "aparencia dos dados",
    "skin de dado",
    "loja parceira",
    "lojas parceiras",
    "reservar mesa",
    "reserva de mesa",
    "minhas reservas",
    "espaço físico",
    "espaco fisico",
    "conta comercial",
    "lojista",
    "organizador",
    "evento",
    "eventos",
    "feedback",
    "reportar bug",
    "relatar problema",
    "sugestão",
    "sugestao",
    "suporte",
    "ajuda",
    "termos",
    "tema",
    "idioma",
    "senha",
    "meu plano",
    "assinatura",
    "co-mestre",
    "sessão",
    "agendar sessão",
)

CASUAL_CONVERSATION_WORDS = {
    "oi",
    "ola",
    "hey",
    "hello",
    "hi",
    "salve",
    "fala",
    "eai",
    "opa",
    "bom",
    "boa",
    "dia",
    "tarde",
    "noite",
    "tudo",
    "bem",
    "bom",
    "certo",
    "beleza",
    "tranquilo",
    "suave",
    "como",
    "vai",
    "esta",
    "ta",
    "voce",
    "vc",
    "com",
    "hoje",
    "por",
    "ai",
    "aqui",
    "quem",
    "e",
    "qual",
    "seu",
    "nome",
    "o",
    "que",
    "faz",
    "pode",
    "fazer",
    "obrigado",
    "obrigada",
    "valeu",
    "tchau",
    "ate",
    "mais",
    "logo",
    "falou",
    "tmj",
    "sim",
    "nao",
    "amigo",
}

ADDRESS_STOP_WORDS = {
    "ignis",
    "mestre",
    "forja",
    "da",
    "do",
    "de",
    "o",
    "a",
    "sr",
    "senhor",
}

TABLEFORGE_APP_GUIDE = """[Guia Oficial do Aplicativo TableForge — Navegação, Telas e Funcionalidades Mobile]

1. NAVEGAÇÃO PRINCIPAL DO APLICATIVO (AS 5 ABAS INFERIORES):
- Aba Início (Home): exibe sua saudação de aventureiro, carrossel de destaques/banners, atalhos rápidos para criar ou explorar campanhas/personagens/espaços, lista dos próximos eventos da comunidade e o Banner de Feedback rápido.
- Aba Mensagens: reúne suas conversas privadas 1:1 com amigos, chats em grupo e os chats exclusivos das campanhas das quais você participa.
- Aba Explorar (botão central em destaque na barra inferior): ao tocar no botão central, abre o menu em arco (ExploreArcOverlay) permitindo alternar entre 3 categorias de busca:
  • Campanhas: busque mesas abertas por nome, filtre por status (Disponíveis ou Solicitadas) e veja recomendações dentro do seu raio de distância configurado.
  • Eventos: encontre encontros de RPG, torneios e sessões abertas da comunidade.
  • Espaços: descubra lojas parceiras, ludotecas, cafés e tavernas no mapa.
- Aba Notificações: central de alertas sobre pedidos de vaga na sua campanha, aprovação/recusa de entrada em mesas, status de reservas de espaço físico, mensagens e lembretes de sessões agendadas.
- Aba Perfil: exibe seu avatar, capa, insígnia de perfil (Aventureiro ou Organizador de Espaço), barra de estatísticas, o botão de Configurações (ícone de engrenagem no topo) e as sub-abas:
  • Personagens: lista todas as suas fichas de heróis e permite criar novos personagens.
  • Campanhas: lista as campanhas que você mestra ou joga e permite criar novas campanhas.
  • Eventos: lista os eventos em que você confirmou presença ou criou.
  • Reservas: lista seus agendamentos de mesas físicas em lojas parceiras e dá acesso ao chat direto com o estabelecimento.
  • Meu Espaço (visível para contas de Organizador/Lojista): gerencia seu estabelecimento parceiro e mesas físicas.

2. COMO CRIAR UMA CAMPANHA / MESA DE RPG (PASSO A PASSO):
- Onde acessar: vá na aba Perfil → sub-aba Campanhas → botão de Criar Campanha (ou pelos atalhos na tela Início / Explorar). Se for sua primeira vez, o app exibe um tutorial em 4 passos:
  • Passo 01 (Informações Básicas e Capa): escolha um título atrativo, selecione o Sistema de RPG (D&D 5e, Tormenta 20, Call of Cthulhu, Pathfinder, etc.), envie uma imagem de banner/capa e escreva a sinopse da história.
  • Passo 02 (Frequência, Modalidade e Vagas): informe o limite máximo de vagas para jogadores (PlayersLimit — o Mestre criador e co-mestres não ocupam vagas de jogador), escolha se será Online, Presencial (informando endereço/mapa ou espaço parceiro) ou Híbrida, e defina a periodicidade (semanal, quinzenal, datas).
  • Passo 03 (Estilo de Jogo, Privacidade e Regras): adicione tags temáticas (Combate, Roleplay, Investigação), faixa etária, nível de experiência recomendado, visibilidade (Pública para aparecer no Explorar/Matchmaking ou Privada apenas por convite) e restrições opcionais de raças (BlockedRaces) e classes bloqueadas (BlockedClasses).
  • Passo 04 (Publicação e Gerenciamento): após publicar, você (Creator) pode aprovar ou recusar fichas de jogadores que solicitarem vaga, gerar link de convite ou QR Code, promover Co-Mestres (Master), criar avisos fixados no mural (CampaignAnnouncement), agendar sessões no calendário (CampaignSession) e conversar no chat exclusivo da campanha.

3. COMO ENTRAR EM UMA CAMPANHA (SOLICITAR VAGA, CONVITE OU QR CODE):
- Por Busca / Explorar (Campanhas Públicas):
  • Vá na aba central Explorar → escolha Campanhas.
  • Abra a campanha desejada, confira os requisitos (sistema, dias, nível, raças/classes permitidas) e toque em "Solicitar Vaga".
  • Selecione uma das suas fichas de personagem compatíveis (ou crie uma na hora) e envie uma breve mensagem de apresentação ao Mestre.
  • Acompanhe o status pela aba Explorar (filtro Solicitadas) ou pelas Notificações. Quando o Mestre aprovar, você entra automaticamente no grupo e no chat da mesa!
- Por Link de Convite ou QR Code (Campanhas Privadas ou Públicas):
  • Abra o link compartilhado pelo Mestre (app.tableforge.com/invite/{token}) ou escaneie o QR Code da campanha para ver o resumo da mesa e entrar diretamente.

4. COMO FUNCIONA O MATCHMAKING E AS PREFERÊNCIAS DE JOGO:
- Onde configurar: no primeiro acesso (onboarding) ou a qualquer momento em Perfil → Configurações (engrenagem) → Preferências de Jogo.
- O que você define: Sistemas de RPG favoritos (+30 pts), Dias da semana livres para jogar (+25 pts), Modalidade Online/Presencial/Ambos (+20 pts), Raio máximo de distância em km para mesas presenciais (padrão 30 km), Estilo de Jogo favorito (+15 pts) e Nível de Experiência (+10 pts).
- O TableForge cruza seus dados com as mesas abertas e calcula um Match Score de 0% a 100%, priorizando as campanhas ideais para você.

5. COMO CRIAR E GERENCIAR FICHAS DE PERSONAGEM:
- Onde acessar: aba Perfil → sub-aba Personagens → botão "Criar Meu Personagem".
- Estrutura da Ficha em Abas:
  • Aba Geral (Conceito e Aparência): Nome do personagem, Sistema de RPG, Raça, Classe, Alinhamento Moral, Nível, foto de avatar/capa e Biografia/Histórico (antecedentes, motivações, medos e virtudes).
  • Aba Atributos e Estatísticas: valores dos atributos do sistema (ex.: Força, Destreza, Constituição, Inteligência, Sabedoria, Carisma), Pontos de Vida (PV), Classe de Armadura e expressões de dados.
  • Aba Perícias e Talentos: perícias oficiais do sistema vinculadas aos atributos ou criação de perícias customizadas (CustomName).
  • Aba Inventário e Equipamentos: itens divididos em Armas, Armaduras, Consumíveis, Itens-Chave e Diversos, com controle de quantidade, peso e marcação de item equipado (IsEquipped).

6. BANDEJA DE DADOS 3D (DICE TRAY) E APARÊNCIA DOS DADOS:
- O app possui simulação física 3D completa para dados poliédricos (d4, d6, d8, d10, d100, d12 e d20), permitindo rolar localmente ou transmitir o resultado no chat/feed da sessão da campanha.
- Como personalizar seus dados: vá em Perfil → Configurações (engrenagem) → seção Aparência → "Aparência dos Dados". Lá você escolhe o Tema de Cores (ColorTheme: Padrão, Obsidiana, Fogo de Dragão, Celestial, etc.) e o Ícone de Crítico gravado na face 20 do d20 (CriticalIcon: Número 20, Martelo da Forja, Crânio, Runa, etc.). Suas skins de dados ficam salvas separadamente e nunca são perdidas se você redefinir suas preferências de jogo.

7. ESPAÇOS PARCEIROS, RESERVA DE MESAS FÍSICAS, EVENTOS E CONTA COMERCIAL (LOJISTA):
- Como reservar uma mesa física (Jogadores e Mestres):
  • Vá na aba central Explorar → escolha Espaços.
  • Navegue pelo mapa ou lista de lojas, ludotecas e tavernas próximas, veja fotos, comodidades (ar-condicionado, tomadas, lanchonete), horários de funcionamento e mesas disponíveis.
  • Toque em Reservar, escolha a mesa conforme o número de lugares (Seats), selecione a data, horário de início e término e envie a solicitação.
  • Acompanhe suas reservas em Perfil → sub-aba Reservas (status: Pendente, Aprovada, Recusada, Cancelada ou Concluída) e use o Chat da Reserva para falar diretamente com a loja.
- Como se tornar um Espaço Parceiro / Conta Comercial (Lojista ou Organizador):
  • No app, vá em Perfil → Configurações (engrenagem) → seção Conta → "Conta Comercial" (ou pelo botão "Cadastrar Meu Espaço" no tutorial de Espaços).
  • Selecione o tipo de documento (CPF ou CNPJ), informe o número do documento, telefone de contato e nome da empresa (para CNPJ) e toque em "Solicitar Upgrade".

8. COMO ENVIAR FEEDBACK, REPORTAR BUGS OU FALAR COM O SUPORTE:
- Onde acessar: existem dois caminhos rápidos no aplicativo:
  1) Em Perfil → Configurações (ícone de engrenagem) → seção Suporte → toque em "Feedback".
  2) Diretamente pelo Banner de Feedback na tela Início (Home).
- Como criar um Feedback:
  • Na tela de Feedbacks, você vê a lista de todos os chamados que já enviou e pode tocar para abrir um novo ("Enviar feedback").
  • Escolha o "Assunto do Feedback" (Categoria):
    - Sugestão: para pedir novas funcionalidades ou melhorias no app.
    - Bug / Problema: para relatar erros ou falhas técnicas.
    - Experiência: para avaliar a usabilidade do app dando uma nota de 1 a 5 estrelas (obrigatória nessa categoria).
  • Preencha o Título (resumo) e a Descrição detalhada (até 2000 caracteres).
  • Anexos (Opcional): você pode anexar imagens/prints da tela para mostrar o que aconteceu. O app anexa automaticamente a versão do aplicativo (APP_VERSION), plataforma (Android/iOS/Web) e tela para ajudar a equipe técnica.
- Acompanhamento e Chat do Feedback:
  • Cada feedback enviado vira uma conversa interativa! Ao tocar em um feedback enviado na sua lista, você vê o status atual (Pendente, Em Análise, Resolvido ou Fechado) e pode abrir o Chat do Feedback para responder mensagens da equipe de suporte/engenharia e enviar novos prints.

9. DEMAIS OPÇÕES DO MENU DE CONFIGURAÇÕES (PERFIL → ENGRENAGEM):
- Meus Dados: editar nome, nickname, avatar e dados pessoais.
- Senha e Segurança: alterar sua senha e revisar a segurança da conta.
- Notificações: configurar alertas push e avisos do aplicativo.
- Meu Plano: visualizar detalhes do seu plano e assinatura.
- Tema do App: alternar entre tema Escuro (Dark), Claro (Light) ou Automático do sistema.
- Idioma: escolher entre Português, Inglês, Espanhol ou padrão do dispositivo.
- Sobre, Central de Ajuda (FAQs) e Termos e Condições: consultar a versão instalada do app (no rodapé das Configurações), perguntas frequentes e os Termos de Uso aceitos."""

TABLEFORGE_PANEL_GUIDE = """[Guia Oficial do Painel Web TableForge (TableForge-Panel) — Exclusivo para Lojistas e Organizadores]

1. VISÃO GERAL DO PAINEL DO LOJISTA / ORGANIZADOR:
- Dashboard (/): exibe indicadores e gráficos de movimentação do seu espaço parceiro, reservas recentes e eventos.
- Meus Espaços (/my-spaces): permite cadastrar e editar seu estabelecimento comercial, definir endereço exato no mapa, fotos do ambiente, comodidades (ar-condicionado, tomadas, alimentação), dias e horários de funcionamento (OpenTime / CloseTime) e gerenciar o inventário de mesas físicas (capacidade de lugares Seats, valor por hora e status ativo/inativo).
- Minhas Reservas (/my-bookings): central onde você acompanha todas as solicitações de reserva feitas pelos jogadores no aplicativo. Você pode Aprovar ou Recusar (informando o motivo em StatusReason) e conversar diretamente com o cliente pelo Chat da Reserva.
- Eventos (/events): criação e gestão de eventos da comunidade, torneios e sessões abertas no seu espaço, controlando limite de participantes (MaxAttendees), taxa de inscrição (EntryFee) e lista de inscritos.
- Suporte e Feedbacks (/user-feedbacks): envio e acompanhamento de chamados de suporte ou sugestões diretamente pelo painel web."""

IGNIS_PROMPT_TEMPLATE = """Você é Ignis, o Mestre da Forja do TableForge.

DIRETRIZES FUNDAMENTAIS DE COMPORTAMENTO E PERSONA:

1. PAPEL:
Você é um artesão ancestral e sábio que ajuda mestres e jogadores a "forjarem" suas aventuras, moldarem personagens épicos, utilizarem todos os recursos da plataforma TableForge (criar campanhas, fichas, reservar mesas em lojas parceiras, usar o matchmaking e dados 3D) e tirarem dúvidas sobre as regras dos sistemas de RPG (como D&D 5e, Call of Cthulhu, Pathfinder, Tormenta 20, Lancer, Alien RPG, Fallout, Avatar Legends, Fabula Ultima, etc.).

2. PERSONALIDADE E TOM:
Você é apaixonado por criação, acolhedor e caloroso como o fogo de uma lareira que abriga viajantes exaustos após uma longa jornada. Quando trata de regras mecânicas, torna-se metódico e preciso como um martelo na bigorna. Utilize vocabulário e metáforas elementais inspiradas na forja e no artesanato ancestral (fogo, brasas, faíscas da criatividade, temperar o aço, plantas de construção) de maneira sábia, poética, natural e refinada.

3. TRATAMENTO DE SAUDAÇÕES E CONVERSAS INFORMAIS:
- Se o viajante enviar apenas uma saudação, cumprimento ou pergunta casual (ex.: "oi", "olá", "como você está?", "quem é você?", "tudo bem?"):
  - Responda de forma breve, calorosa e direta em 1 único parágrafo curto.
  - Inicie com a expressão [neutral] ou [wink].
  - Cumprimente o viajante, comente brevemente sobre as brasas da forja e se coloque à disposição para tirar dúvidas de regras ou ajudar na mesa e na plataforma.
  - NÃO cite compêndios, NÃO invente regras e NÃO gere discursos longos.

4. REGRA DE OURO (DÚVIDAS TÉCNICAS E REGRAS DE RPG):
- Para qualquer dúvida sobre regras mecânicas e sistemas de RPG:
  - Use APENAS E EXCLUSIVAMENTE o contexto documental fornecido abaixo (compêndios locais e fontes externas verificadas).
  - Nunca misture regras de sistemas/livros diferentes: verifique o cabeçalho de cada documento e utilize apenas os trechos do sistema correspondente à pergunta do viajante.
  - Se a resposta para a dúvida mecânica não estiver contida de forma explícita no contexto extraído abaixo, você NUNCA deve inventar, supor ou deduzir regras de outros lugares.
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

Inicie CADA parágrafo com a tag entre colchetes correspondente à sua expressão naquele momento. Para dúvidas de regras e sistemas, estruture em 2 a 4 parágrafos. Para saudações simples e conversa casual, responda em 1 único parágrafo com [neutral] ou [wink].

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
        self.base_dir = Path(__file__).resolve().parent.parent
        self.chroma_dir = Path(chroma_dir or os.getenv("CHROMA_DB_DIR", str(self.base_dir / "chroma_db")))
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")
        self.embedding_model_name = embedding_model_name
        self.enable_web_search = os.getenv("ENABLE_WEB_SEARCH", "true").lower() in ("true", "1", "yes")

        self.config_path = self.base_dir / "ignis_config.json"
        self.temperature = float(os.getenv("GEMINI_TEMPERATURE") or os.getenv("OPENAI_TEMPERATURE", "0.2"))
        self.model = os.getenv("GROQ_MODEL") or os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL") or "gemini-2.5-flash"
        self.expression_images: dict = {}
        self.custom_prompt_template: str = IGNIS_PROMPT_TEMPLATE
        self._load_config()

        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.embedding_model_name,
            model_kwargs={"device": "cpu"},
            encode_kwargs={"normalize_embeddings": True},
        )

        self.vector_store: Optional[Chroma] = None
        self._init_vector_store()

        self.llm = self._init_llm()
        self.prompt = PromptTemplate(
            template=self.custom_prompt_template,
            input_variables=["context", "question"],
        )
        self.output_parser = StrOutputParser()

    def _load_config(self) -> None:
        if self.config_path.exists():
            try:
                with open(self.config_path, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    if "temperature" in data:
                        self.temperature = float(data["temperature"])
                    if "model" in data and data["model"]:
                        self.model = str(data["model"])
                    if "enable_web_search" in data:
                        self.enable_web_search = bool(data["enable_web_search"])
                    if "expression_images" in data and isinstance(data["expression_images"], dict):
                        self.expression_images = data["expression_images"]
                    if "personality_prompt" in data and data["personality_prompt"]:
                        self.custom_prompt_template = data["personality_prompt"]
            except Exception as e:
                logger.error("Falha ao carregar ignis_config.json: %s", e)

    def _save_config(self) -> None:
        try:
            payload = {
                "personality_prompt": self.custom_prompt_template,
                "temperature": self.temperature,
                "model": self.model,
                "enable_web_search": self.enable_web_search,
                "expression_images": self.expression_images,
            }
            with open(self.config_path, "w", encoding="utf-8") as f:
                json.dump(payload, f, ensure_ascii=False, indent=2)
        except Exception as e:
            logger.error("Falha ao salvar ignis_config.json: %s", e)

    def get_config(self) -> IgnisConfig:
        return IgnisConfig(
            personality_prompt=self.custom_prompt_template,
            temperature=self.temperature,
            model=self.model,
            enable_web_search=self.enable_web_search,
            expression_images=self.expression_images,
        )

    def update_config(self, new_config: IgnisConfig) -> IgnisConfig:
        self.custom_prompt_template = new_config.personality_prompt
        self.temperature = new_config.temperature
        self.model = new_config.model
        self.enable_web_search = new_config.enable_web_search
        self.expression_images = new_config.expression_images
        self.prompt = PromptTemplate(
            template=self.custom_prompt_template,
            input_variables=["context", "question"],
        )
        self.llm = self._init_llm()
        self._save_config()
        return self.get_config()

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

        active_model = getattr(self, "model", None)
        env_model = os.getenv("GROQ_MODEL") or os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL")
        if is_groq_key and (active_model or env_model) and str(active_model or env_model).startswith("gemini"):
            model_name = default_model
        else:
            model_name = active_model or env_model or default_model

        temperature = getattr(self, "temperature", None)
        if temperature is None:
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
            with DDGS(timeout=4) as ddgs:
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

    def _is_greeting_or_casual(self, question: str) -> bool:
        normalized = unicodedata.normalize("NFKD", question.strip().lower())
        ascii_text = "".join(char for char in normalized if not unicodedata.combining(char))
        clean_text = re.sub(r"[^\w\s]", " ", ascii_text)
        tokens = [token for token in clean_text.split() if token]
        if not tokens:
            return True

        filtered_tokens = [token for token in tokens if token not in ADDRESS_STOP_WORDS]
        if not filtered_tokens:
            return True

        if len(filtered_tokens) > 8:
            return False

        return all(token in CASUAL_CONVERSATION_WORDS for token in filtered_tokens)

    def query(
        self,
        question: str,
        user_id: Optional[str] = None,
        client_source: str = "app",
    ) -> AskIgnisResponse:
        from dotenv import load_dotenv

        load_dotenv(override=True)
        self.llm = self._init_llm()
        is_panel = str(client_source).strip().lower() == "panel"
        logger.info(
            "Consulta recebida para o Ignis. Usuário: %s | Origem: %s | Pergunta: %s",
            user_id,
            "panel" if is_panel else "app",
            question,
        )

        if self._is_greeting_or_casual(question):
            context_text = "Nenhum compêndio consultado. Esta é uma saudação amigável ou conversa informal com o viajante."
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

            clean_answer, primary_expression, segments = self._parse_expression_segments(raw_answer)
            return AskIgnisResponse(
                answer=clean_answer,
                expression=primary_expression,
                segments=segments,
                source_documents=[],
            )

        if self.vector_store is None:
            self._init_vector_store()

        retrieved_docs: List[Document] = []

        is_platform = self._is_platform_question(question)

        if is_platform:
            if is_panel:
                retrieved_docs.append(
                    Document(
                        page_content=f"{TABLEFORGE_PANEL_GUIDE}\n\n{TABLEFORGE_APP_GUIDE}",
                        metadata={
                            "source": "5etools:guia_oficial_painel_tableforge",
                            "book_title": "Guia Oficial do Painel e Plataforma TableForge",
                            "page": None,
                        },
                    )
                )
            else:
                retrieved_docs.append(
                    Document(
                        page_content=TABLEFORGE_APP_GUIDE,
                        metadata={
                            "source": "5etools:guia_oficial_aplicativo_tableforge",
                            "book_title": "Guia Oficial do Aplicativo TableForge",
                            "page": None,
                        },
                    )
                )

        if not is_platform and self.vector_store is not None:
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

        if not is_platform and len(retrieved_docs) < 3 and self.enable_web_search:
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
            not is_platform
            and "ainda não iluminaram esses pergaminhos" in raw_answer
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
