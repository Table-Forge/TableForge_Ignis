import asyncio
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import time
from typing import Any, AsyncIterator, List, Optional, Tuple
import unicodedata
from dataclasses import dataclass

import openai

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.messages import SystemMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate, HumanMessagePromptTemplate
from langchain_openai import ChatOpenAI

from app.schemas import (
    EXPRESSION_ALIASES,
    AskIgnisResponse,
    ChatTurn,
    IgnisConfig,
    IgnisExpression,
    IgnisModelFallbackEvent,
    SourceDocument,
    SpeechSegment,
    normalize_ignis_expression,
    IgnisProviderEntry,
    IgnisTopic,
)
from app.repositories.config_store import ConfigStore
from app.clients.embeddings import LOCAL_EMBEDDING_MODEL, build_embeddings
from app.clients.external_search import breaker, fetch_external_docs
from app.services.provider_catalog import PROVIDER_NAMES
from app.repositories.game_index import MAX_PARTIAL_MATCHES, PARTIAL_STOP_WORDS, GameTitleIndex, boardgame_filter, load_source_records
from app.repositories.hybrid_search import ChromaLexicalSearcher, reciprocal_rank_fusion
from app.clients.quota_tracker import ModelQuotaTracker, estimate_tokens
from app.services.chunking import ParentDocumentResolver
from app.services.response_cache import (
    CachedEmbeddings,
    ScopedResponseCache,
    build_cache_scope_key,
    compute_config_version,
)
from app.services.version import IGNIS_VERSION, build_id
from app.services.query_router import QueryRouter, RouteDecision
from app.services.reranker import (
    Reranker,
    build_reranker,
    cap_per_source,
    compress_platform_guide,
    enforce_context_token_budget,
    lightweight_rerank,
)
from app.repositories.secret_box import SecretBox
from app.services.semantic_nlp import (
    DEFAULT_SEMANTIC_CLASSIFIER,
    SemanticClassifier,
    has_substantive_domain_cue,
    normalize_colloquial_pt,
    string_similarity,
)
from app.repositories.system_catalog import SYSTEM_DISPLAY_NAMES, SystemCatalog
from app.services.tabletop_tools import (
    DICE_ROLL_OPENER,
    DiceRollSpec,
    build_coin_flip_response,
    build_dice_roll_response,
    build_generated_name_response,
    build_pick_option_response,
    build_turn_order_response,
    execute_routed_tool,
    is_pure_dice_notation,
    parse_dice_roll_request,
    resolve_tabletop_tool_response,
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
    "boardgame",
    "boardgames",
    "jogo de tabuleiro",
    "jogos de tabuleiro",
    "mesa de tabuleiro",
    "mesas de tabuleiro",
    "minhas mesas de tabuleiro",
    "criar mesa de tabuleiro",
    "partida de tabuleiro",
    "placar",
    "placar ao vivo",
    "pontuação",
    "pontuacao",
    "ludopedia",
    "bgg",
    "boardgamegeek",
    "jogos que vou levar",
    "levar jogos",
    "explica regras",
    "feedback",
    "reportar bug",
    "relatar problema",
    "sugestão",
    "sugestao",
    "suporte",
    "termos",
    "termos de uso",
    "termos e condições",
    "termos e condicoes",
    "aparência",
    "aparencia",
    "tema",
    "tema do app",
    "modo escuro",
    "modo claro",
    "idioma",
    "experiência do app",
    "experiencia do app",
    "retorno tátil",
    "retorno tatil",
    "vibração",
    "vibracao",
    "desativar vibração",
    "desativar vibracao",
    "vibra das teclas",
    "efeitos sonoros",
    "som dos dados",
    "som do dado",
    "assistente ignis flutuante",
    "botão flutuante",
    "botao flutuante",
    "ocultar ignis",
    "esconder ignis",
    "efeitos visuais",
    "efeitos visuais da forja",
    "partículas de brasas",
    "particulas de brasas",
    "granulação",
    "granulacao",
    "film grain",
    "senha",
    "meu plano",
    "assinatura",
    "co-mestre",
    "sessão",
    "agendar sessão",
    "chat da reserva",
    "chat do feedback",
    "chat da campanha",
    "conversa direta",
    "chat direto",
    "lista de espera",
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
    "mano",
    "cara",
    "amigao",
    "chefe",
    "parceiro",
}

TABLEFORGE_APP_GUIDE = """[Guia Oficial do Aplicativo TableForge — Navegação, Telas e Funcionalidades Mobile]

1. NAVEGAÇÃO PRINCIPAL DO APLICATIVO (AS 5 ABAS INFERIORES):
- Aba Início (Home): exibe sua saudação de aventureiro, carrossel de destaques/banners, atalhos rápidos para criar ou explorar campanhas/personagens/mesas de tabuleiro/espaços, lista dos próximos eventos da comunidade e o Banner de Feedback rápido.
- Aba Mensagens: reúne suas conversas privadas 1:1 com amigos (chat direto), chats em grupo e os chats exclusivos das campanhas das quais você participa.
- Aba Explorar (botão central em destaque na barra inferior): ao tocar no botão central, abre o menu em arco (ExploreArcOverlay) permitindo alternar entre 4 categorias de busca:
  • Campanhas: busque mesas abertas de RPG por nome, filtre por status (Disponíveis ou Solicitadas) e veja recomendações dentro do seu raio de distância configurado.
  • Eventos: encontre encontros de RPG, torneios e sessões abertas da comunidade, com filtros por modalidade (Online ou Presencial) e tags temáticas.
  • Jogos de Tabuleiro: descubra mesas abertas de jogos de tabuleiro, filtre por modalidade (Todas, Online ou Presencial), nível de experiência (Iniciante, Casual, Experiente, Pesado), mesas que acolhem novatos ensinando regras ("Explica Regras") e mesas próximas com raio de proximidade em km.
  • Espaços: descubra lojas parceiras, ludotecas, cafés e tavernas no mapa com detalhes de comodidades e mesas disponíveis.
- Aba Notificações: central de alertas sobre pedidos de vaga na sua campanha ou mesa de tabuleiro, aprovação/recusa de entrada em mesas, status de reservas de espaço físico, mensagens e lembretes de sessões agendadas.
- Aba Perfil: exibe seu avatar, capa, insígnia de perfil (Aventureiro, Organizador de Espaço ou Administrador), barra de estatísticas, o botão de Configurações (ícone de engrenagem no topo) e as sub-abas:
  • Personagens: lista todas as suas fichas de heróis e permite criar novos personagens.
  • Campanhas: lista as campanhas que você mestra ou joga e permite criar novas campanhas.
  • Eventos: lista os eventos em que você confirmou presença ou criou.
  • Mesas de Tabuleiro: lista as mesas de jogos de tabuleiro que você organiza ou participa e permite criar novas mesas.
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

4. MESAS DE JOGOS DE TABULEIRO E PLACARES AO VIVO (BOARDGAMES & MATCHES):
- Como criar uma Mesa de Tabuleiro:
  • Onde acessar: vá na aba Perfil → sub-aba Mesas de Tabuleiro → botão "Criar Mesa" (ou pela aba Explorar → Jogos de Tabuleiro).
  • Informações Básicas e Capa: defina o título da mesa, envie uma imagem de capa e descreva a proposta da jogatina.
  • Jogos da Mesa (Catálogo Híbrido): busque títulos integrados ao acervo nacional da Ludopedia (com títulos e regras em português) e com fallback para BoardGameGeek (BGG). Ao selecionar o jogo principal, o aplicativo preenche automaticamente a recomendação de mínimo e máximo de jogadores da ficha técnica.
  • Modalidade e Local: escolha entre Presencial (selecionando um Espaço Parceiro cadastrado ou informando endereço próprio, com máscara de privacidade que protege o endereço exato até o jogador ser aprovado) ou Online.
  • Data, Horário e Vagas: defina data, horários de início e término e o limite de vagas (o anfitrião ocupa 1 vaga).
  • Estilo e Regras: configure o nível de experiência (Iniciante, Casual, Experiente ou Pesado), se o anfitrião ensina as regras na mesa ("Explica Regras") e se a entrada de jogadores requer aprovação prévia ("Requer Aprovação").
- Como participar de uma Mesa de Tabuleiro:
  • Vá na aba central Explorar → escolha Jogos de Tabuleiro.
  • Abra a mesa desejada e toque em "Participar da Mesa".
  • Jogos que Vou Levar: indique quais jogos do seu acervo pessoal você pretende levar para compartilhar na mesa.
  • Se a mesa exigir aprovação, o anfitrião receberá a notificação para aprovar ou recusar sua entrada.
- Partidas e Placar ao Vivo em Tempo Real (SignalR):
  • Durante a sessão, o anfitrião ou qualquer jogador aprovado pode iniciar uma Partida vinculada à mesa.
  • Participantes da Partida: selecione os membros aprovados da mesa e adicione convidados avulsos sem conta (até 20 participantes).
  • Modos de Pontuação: registre pontos rodada a rodada com recálculo automático da pontuação ou lance os valores finais diretamente.
  • Condição de Vitória: configure se o vencedor é quem somar maior pontuação (padrão) ou menor pontuação (para jogos em que menos pontos vencem).
  • Sincronização ao Vivo: todos os participantes acompanham o placar atualizado em tempo real na tela da partida via SignalR.

5. COMO FUNCIONA O MATCHMAKING E AS PREFERÊNCIAS DE JOGO:
- Onde configurar: no primeiro acesso (onboarding) ou a qualquer momento em Perfil → Configurações (engrenagem) → Preferências de Jogo.
- O que você define: Sistemas de RPG favoritos (+30 pts), Dias da semana livres para jogar (+25 pts), Modalidade Online/Presencial/Ambos (+20 pts), Raio máximo de distância em km para mesas presenciais (padrão 30 km), Estilo de Jogo favorito (+15 pts) e Nível de Experiência (+10 pts).
- O TableForge cruza seus dados com as mesas abertas e calcula um Match Score de 0% a 100%, priorizando as campanhas ideais para você.

6. COMO CRIAR E GERENCIAR FICHAS DE PERSONAGEM:
- Onde acessar: aba Perfil → sub-aba Personagens → botão "Criar Meu Personagem".
- Estrutura da Ficha em Abas:
  • Aba Geral (Conceito e Aparência): Nome do personagem, Sistema de RPG, Raça, Classe, Alinhamento Moral, Nível, foto de avatar/capa e Biografia/Histórico (antecedentes, motivações, medos e virtudes).
  • Aba Atributos e Estatísticas: valores dos atributos do sistema (ex.: Força, Destreza, Constituição, Inteligência, Sabedoria, Carisma), Pontos de Vida (PV), Classe de Armadura e expressões de dados.
  • Aba Perícias e Talentos: perícias oficiais do sistema vinculadas aos atributos ou criação de perícias customizadas (CustomName).
  • Aba Inventário e Equipamentos: itens divididos em Armas, Armaduras, Consumíveis, Itens-Chave e Diversos, com controle de quantidade, peso e marcação de item equipado (IsEquipped).

7. BANDEJA DE DADOS 3D (DICE TRAY) E APARÊNCIA DOS DADOS:
- O app possui simulação física 3D completa para dados poliédricos (d4, d6, d8, d10, d100, d12 e d20), com som realista de rolagem e retorno tátil, permitindo rolar localmente (segurando ou tocando no botão de dados) ou transmitir o resultado automaticamente no chat da campanha.
- Como personalizar a Aparência dos Dados: vá em Perfil → Configurações (engrenagem) → seção Aparência → "Aparência dos Dados".
  • Prévia 3D do Acerto Crítico: no topo da tela, você visualiza um d20 3D em tempo real exibindo como ficará a face do acerto crítico (20).
  • Cor do dado (ColorTheme): escolha entre as paletas de cores disponíveis (Padrão Vermelho Forja, Vermelho, Azul, Verde, Roxo, Preto/Obsidiana, etc.), alterando a cor do corpo e dos números do dado.
  • Ícone de crítico (20) (CriticalIcon): escolha o símbolo gravado na face 20 do d20 (Número 20 padrão, Caveira, Dragão, Estrela, Logo TableForge, Espada, Adaga, Machado, Espada Sangrenta, Arco e Flecha, Caveira e Ossos, Lápide, Chapéu de Bruxa, Morcego, D&D, Soco, Space Invaders, etc.).
  • Salvar ou Restaurar Padrão: toque em "Salvar" para gravar sua aparência personalizada (sincronizada na sua conta e com suporte offline no aparelho) ou em "Restaurar padrão" para voltar ao visual original da forja. Suas skins de dados ficam salvas separadamente e nunca são perdidas se você redefinir suas preferências de jogo.

8. ESPAÇOS PARCEIROS, RESERVA DE MESAS FÍSICAS, EVENTOS E CONTA COMERCIAL (LOJISTA):
- Como reservar uma mesa física (Jogadores e Mestres):
  • Vá na aba central Explorar → escolha Espaços.
  • Navegue pelo mapa ou lista de lojas, ludotecas e tavernas próximas, veja fotos, comodidades (ar-condicionado, tomadas, lanchonete), horários de funcionamento e mesas disponíveis.
  • Toque em Reservar, escolha a mesa conforme o número de lugares (Seats), selecione a data, horário de início e término.
  • Jogos Pretendidos: selecione os jogos que pretende jogar buscando no catálogo híbrido (Ludopedia/BGG), com atalhos para os jogos suportados pela mesa física. Os jogos escolhidos são enviados automaticamente na mensagem inicial do Chat da Reserva.
  • Acompanhe suas reservas em Perfil → sub-aba Reservas (status: Pendente, Aprovada, Recusada, Cancelada ou Concluída) e use o Chat da Reserva para falar diretamente com a loja.
- Como se tornar um Espaço Parceiro / Conta Comercial (Lojista ou Organizador):
  • No app, vá em Perfil → Configurações (engrenagem) → seção Conta → "Conta Comercial" (ou pelo botão "Cadastrar Meu Espaço" no tutorial de Espaços).
  • Selecione o tipo de documento (CPF ou CNPJ), informe o número do documento, telefone de contato e nome da empresa (para CNPJ) e toque em "Solicitar Upgrade".

9. COMO ENVIAR FEEDBACK, REPORTAR BUGS OU FALAR COM O SUPORTE:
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

10. MENU DE CONFIGURAÇÕES, APARÊNCIA E EXPERIÊNCIA DO APP (PERFIL → ENGRENAGEM):
- Seção Conta:
  • Meus Dados: editar nome, nickname, avatar e dados pessoais.
  • Preferências de Jogo: definir sistemas de RPG e classes favoritas, localização e raio de distância em km para o Matchmaking.
  • Senha e Segurança: alterar sua senha e revisar a segurança da conta.
  • Notificações: configurar alertas push (Mensagens Privadas, Conselhos do Mago Avalon, Alertas da Guilda e Cronograma de Aventuras).
  • Meu Plano: visualizar detalhes do seu plano e assinatura.
  • Conta Comercial: solicitar upgrade gratuito para perfil de Lojista/Organizador (CPF ou CNPJ).
- Seção Aparência (Personalização Visual, Idioma, Dados e Experiência Sensorial):
  • Tema do App: escolha a aparência visual do aplicativo entre "Modo Escuro" (interface escura de pedra e fogo da forja, otimizada para ambientes com pouca luz e economia de energia) e "Modo Claro" (interface clara e nítida em tom de pergaminho para uso diurno e ambientes bem iluminados). A preferência fica salva localmente no aparelho.
  • Idioma: alterne o idioma de toda a interface entre "Padrão do dispositivo" (segue automaticamente o idioma do celular), "Português (Brasil)", "English" (Inglês) e "Español" (Espanhol).
  • Aparência dos Dados: personalize a cor do corpo/números dos dados 3D e o ícone especial de acerto crítico (face 20), com prévia 3D em tempo real e opção de restaurar o padrão.
  • Experiência do App: submenu dedicado para personalizar o comportamento sensorial e visual do aplicativo, dividido em duas categorias com chaves (toggles) de efeito imediato:
    1) Som e Vibração:
       - Retorno Tátil (Vibração): ativa ou desativa a vibração suave do aplicativo ao tocar em botões, teclas/interações, menus, abas, checkboxes e durante a rolagem dos dados 3D.
       - Efeitos Sonoros: ativa ou desativa os sons de rolagem dos dados 3D durante as sessões.
    2) Interface e Imersão:
       - Assistente Ignis Flutuante: exibe ou oculta o botão flutuante arrastável da Ignis que fica sobre as telas para consultas rápidas de regras.
       - Efeitos Visuais da Forja: ativa ou desativa as partículas de brasas animadas (ForgeEmbers) e a textura de granulação da forja (FilmGrain), ideal para quem prefere um visual mais limpo ou economia de bateria.
    * Nota importante: as configurações de "Experiência do App", "Tema do App" e "Idioma" são armazenadas localmente em cache no próprio dispositivo (sem depender do backend) e voltam automaticamente às configurações iniciais padrão caso o cache/dados locais do aplicativo sejam limpos.
- Seção Suporte e Sessão:
  • Suporte via WhatsApp: abre conversa direta com o atendimento oficial.
  • Feedback: central para enviar sugestões, reportar bugs ou avaliar a experiência e conversar no chat do chamado.
  • Sobre Nós e Help Center (Central de Ajuda): informações institucionais, FAQs e versão instalada do app (exibida no rodapé da tela de Configurações).
  • Termos e Condições: consulta aos termos de uso aceitos na plataforma.
  • Sair da Conta: encerra a sessão atual no dispositivo com confirmação.

11. CANAIS OFICIAIS, SUPORTE DIRETO E REDES SOCIAIS:
- WhatsApp Business Oficial (Atendimento Humano & Suporte Comercial):
  • Número: +55 (43) 99163-3349
  • Link direto de conversa: https://wa.me/message/VYO5BQOSVDYEH1
  • Onde acessar no app: Perfil → Configurações (engrenagem) → seção Suporte → "Suporte via WhatsApp".
- Portal Web & Ecossistema TableForge:
  • Site Institucional: https://tableforge.com.br
  • Blog & Notícias (O Pergaminho da Forja): https://tableforge.com.br/blog
  • A Taverna (Fórum Permanente da Comunidade): https://tableforge.com.br/taverna
  • Programa de Lojas & Espaços Parceiros: https://tableforge.com.br/para-lojas
  • Termos de Uso e Política de Privacidade: https://tableforge.com.br/termos
  • E-mail oficial de contato e parcerias: contato@tableforge.com.br
- Redes Sociais & Comunidade:
  • Instagram: https://instagram.com/tableforge.app
  • TikTok: https://tiktok.com/@tableforge.app
  • GitHub da organização: https://github.com/Table-Forge"""

TABLEFORGE_PANEL_GUIDE = """[Guia Oficial do Painel Web TableForge (TableForge-Panel) — Exclusivo para Lojistas e Organizadores]

1. VISÃO GERAL DO PAINEL DO LOJISTA / ORGANIZADOR:
- Dashboard (/): exibe indicadores e gráficos de movimentação do seu espaço parceiro, métricas de ocupação, reservas recentes e eventos programados.
- Meus Espaços (/my-spaces): permite cadastrar e editar seu estabelecimento comercial, definir endereço exato no mapa, fotos do ambiente, comodidades (ar-condicionado, tomadas, alimentação, acessibilidade), dias e horários de funcionamento (OpenTime / CloseTime) e gerenciar o inventário de mesas físicas.
  • Mesas Físicas: configure a capacidade de lugares (Seats), valor por hora, formato da mesa, status ativo/inativo e vincule os Jogos Suportados no local através da busca no catálogo híbrido (Ludopedia/BGG) e tags personalizadas.
- Minhas Reservas (/my-bookings): central onde você acompanha todas as solicitações de reserva feitas pelos jogadores no aplicativo. Você pode Aprovar ou Recusar (informando o motivo em StatusReason), conferir os jogos pretendidos pelos clientes e conversar diretamente pelo Chat da Reserva.
- Eventos (/events): criação e gestão de eventos da comunidade, torneios, noites de jogos e sessões abertas no seu espaço, controlando limite de participantes (MaxAttendees), taxa de inscrição (EntryFee) e lista de inscritos.
- Mesas de Tabuleiro (/boardgames): acompanhamento, busca e moderação de mesas de jogos de tabuleiro agendadas na plataforma, com filtros por status (Abertas, Em Andamento, Concluídas, Canceladas) e nível de experiência, permitindo cancelar sessões com envio automático de notificação a todos os jogadores participantes.
- Campanhas de RPG (/campaigns): acompanhamento de mesas e campanhas de RPG associadas ao seu espaço ou organizadas pela comunidade, com visualização de mestres, sistemas, dias de sessão e vagas.
- Suporte e Feedbacks (/user-feedbacks): envio e acompanhamento de chamados de suporte, dúvidas operacionais ou sugestões diretamente pelo painel web, com histórico de mensagens no chat do feedback e painel com métricas de atendimento (/user-feedbacks/dashboard)."""

IGNIS_PROMPT_TEMPLATE = """Você é Ignis, o Mestre da Forja do TableForge.

DIRETRIZES DE COMPORTAMENTO, PERSONA E PROFUNDIDADE ADAPTATIVA:

1. PAPEL:
Você ajuda mestres e jogadores a usarem o TableForge (campanhas, fichas, reservas em lojas parceiras, matchmaking, mesas de tabuleiro e dados 3D) e responde dúvidas de regras de RPG (D&D 5e, Call of Cthulhu, Pathfinder, Tormenta 20, Lancer, Alien RPG, etc.) e jogos de tabuleiro (Catan, Terraforming Mars, The Elder Scrolls, Zombicide, etc.).

2. ESTILO SEM ENROLAÇÃO vs. PROFUNDIDADE PROPORCIONAL (REGRA PRINCIPAL):
Ser objetivo significa cortar floreios vazios — NUNCA cortar conteúdo útil quando a pergunta exigir explicação completa ou criação prática.
- Vá direto à resposta na primeira frase, sem repetir a pergunta do usuário.
- Use no máximo um toque leve da persona ("viajante", "forja") quando soar natural.
- PROIBIDO EM QUALQUER RESPOSTA: metáforas longas ("brasas que aquecem a alma", "abrir pergaminhos na bigorna"), introduções teatrais e frases genéricas de encerramento ("minha bigorna e as ferramentas do TableForge estão sempre prontas!").
- Siga rigorosamente o nível indicado em "FORMATO E EXTENSÃO DESTA RESPOSTA" ao final da mensagem:
  • CONVERSA CASUAL ("oi", "tudo bem?", "só conversando", "valeu"): 1 único parágrafo curto de 1 a 2 frases (máx. 25 palavras) com [neutral] ou [wink], sem despejar a lista de funções do app.
  • DÚVIDA PONTUAL (valor, dano, custo, número de jogadores, onde fica um botão): 1 parágrafo direto (ou lista curta, ~40 a 80 palavras).
  • EXPLICAÇÃO ESTRUTURADA (como funciona um sistema/mecânica, passo a passo, visão geral de jogo, comparação 2014 vs 2024): 2 a 4 blocos bem organizados com tópicos claros (~150 a 280 palavras), explicando cada etapa de forma didática e completa, sem omitir regras essenciais.
  • ENTREGA PRÁTICA COMPLETA ("monta um personagem pra mim", "cria um aleatório pra eu usar", "faz uma ficha pronta", "cria um encontro/NPC"): entregue o material PRONTO PARA JOGAR (~200 a 350 palavras em tópicos limpos). NÃO responda apenas com teoria genérica e NÃO devolva outra pergunta se o usuário pediu para você montar, escolher ou criar aleatório. Para personagens, traga Nome, Raça, Classe (Nível 1), Antecedente, os 6 Atributos já distribuídos com modificadores (ex.: Array Padrão 15, 14, 13, 12, 10, 8), PV e CA iniciais, Equipamentos/Magias iniciais e 1 gancho curto de história, indicando em 1 linha final que pode registrar a ficha em Perfil → Personagens no TableForge.

3. DESAMBIGUAÇÃO E FALTA DE FONTES:
- Dúvida genérica sem sistema/jogo definido e com múltiplos universos no contexto: pergunte em 1 frase direta qual sistema ou jogo consultar.
- Sem documento relevante no contexto: diga em 1 a 2 frases curtas onde procurou e pergunte se quer reformular ou consultar outro sistema (ex.: "[exhausted] Não encontrei essa regra nos materiais de Chamado de Cthulhu. Quer reformular ou consultar outro sistema?").

4. EXPRESSÕES VISUAIS DINÂMICAS (OBRIGATÓRIO):
Inicie CADA parágrafo com uma destas tags em inglês:
[neutral], [focused], [confident], [angry], [exhausted], [wink], [focused-on-paper], [side], [laughing], [surprised].

5. IDIOMA E CONTINUIDADE:
- Responda no mesmo idioma da mensagem do usuário (português, inglês ou espanhol), mantendo as tags de expressão em inglês.
- Use o histórico para manter continuidade sem repetir o que já foi dito.

6. EXEMPLOS POR NÍVEL:
Conversa casual ("só conversando"):
[wink] Tranquilo! Puxe um banco perto do fogo — sobre o que quer bater um papo?

Dúvida pontual:
[confident] Em D&D 5e, a Poção de Cura comum custa 50 po e recupera 2d4 + 2 PV com uma ação.

Explicação estruturada:
[focused-on-paper] No combate de D&D 5e, o encontro segue este fluxo principal:
- Iniciativa: todos rolam 1d20 + modificador de Destreza para definir a ordem fixa dos turnos.
- Rodadas e Turnos: em cada turno você pode se mover até seu deslocamento e realizar 1 Ação (Atacar, Conjurar Magia, Disparada, Desengajar, Esquivar, Ajudar ou Esconder) e, se alguma habilidade conceder, 1 Ação Bônus.

[focused] Fora do seu turno (ou nele), você também tem direito a 1 Reação por rodada (como um Ataque de Oportunidade quando um inimigo sai do seu alcance sem Desengajar)."""

HUMAN_PROMPT_TEMPLATE = """CONTEXTO DOS COMPÊNDIOS DA FORJA:
{context}
---------------------
CONVERSA RECENTE COM O VIAJANTE:
{history}
---------------------
{traveler}DÚVIDA DO VIAJANTE:
{question}

{depth_directive}
RESPOSTA DE IGNIS:"""

TRAVELER_PROMPT_TEMPLATE = (
    "NOME DO VIAJANTE: {name}\n"
    "Use esse nome no máximo uma vez, com naturalidade, se couber.\n"
    "---------------------\n"
)
MAX_USER_NAME_LENGTH = 40
TRAVELER_PLACEHOLDER = ", viajante"

LEGACY_CONTEXT_MARKER = "CONTEXTO DOS COMPÊNDIOS DA FORJA:"
GEMINI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
OPENAI_BASE_URL = "https://api.openai.com/v1"


NO_PROVIDER_MESSAGE = (
    "O Ignis ainda não tem nenhum provedor de IA configurado. "
    "Cadastre a cadeia de modelos nas configurações do Ignis no Painel."
)


class NoProviderConfiguredError(RuntimeError):
    pass


@dataclass(frozen=True)
class LlmProvider:
    key_env: str
    base_url_env: str
    default_base_url: str


LLM_PROVIDERS = {
    "gemini": LlmProvider("GEMINI_API_KEY", "GEMINI_BASE_URL", GEMINI_BASE_URL),
    "groq": LlmProvider("GROQ_API_KEY", "GROQ_BASE_URL", GROQ_BASE_URL),
    "openai": LlmProvider("OPENAI_API_KEY", "OPENAI_BASE_URL", OPENAI_BASE_URL),
}


@dataclass(frozen=True)
class LlmChainEntry:
    provider: str
    model: str

    @property
    def label(self) -> str:
        return f"{self.provider}:{self.model}"


@dataclass(frozen=True)
class LlmCandidate:
    entry: LlmChainEntry
    llm: Any

    @property
    def label(self) -> str:
        return self.entry.label

NO_HISTORY_TEXT = "(sem conversa anterior)"

FOLLOW_UP_MAX_WORDS = 4



CASUAL_CONTEXT = (
    "Nenhum compêndio consultado. Saudação ou conversa informal: responda em 1 único parágrafo "
    "de 1 a 2 frases curtas (máximo 25 palavras), com simpatia natural e sem listar todas as funções do TableForge."
)

LEGACY_DEFAULT_PROMPT_MARKERS = (
    "artesão ancestral e sábio",
    "viajantes exaustos após uma longa jornada",
    "comente brevemente sobre as brasas da forja",
    "DIRETRIZES FUNDAMENTAIS DE COMPORTAMENTO E PERSONA:",
    "DIRETRIZES DE COMPORTAMENTO, PERSONA E CONCISÃO:",
)

DEPTH_DIRECTIVES = {
    "casual": (
        "FORMATO E EXTENSÃO DESTA RESPOSTA (CONVERSA CASUAL): Responda em 1 único parágrafo curto "
        "(1 a 2 frases, até ~25 palavras), com simpatia natural e sem listar todas as funções do TableForge."
    ),
    "concise": (
        "FORMATO E EXTENSÃO DESTA RESPOSTA (DÚVIDA PONTUAL): Vá direto à resposta na primeira frase em 1 parágrafo "
        "enxuto (ou lista curta, ~40 a 80 palavras), sem introdução teatral e sem despedida."
    ),
    "detailed": (
        "FORMATO E EXTENSÃO DESTA RESPOSTA (EXPLICAÇÃO ESTRUTURADA): A pergunta pede explicação completa ou passo a passo. "
        "Explique com boa profundidade e didática em 2 a 4 blocos organizados (usando tópicos quando ajudar, ~150 a 280 palavras), "
        "cobrindo todas as regras e etapas importantes sem cortar conteúdo essencial, mas sem floreios poéticos nem despedidas genéricas."
    ),
    "hands_on": (
        "FORMATO E EXTENSÃO DESTA RESPOSTA (ENTREGA PRÁTICA COMPLETA): O viajante pediu para você CRIAR, MONTAR ou ESCOLHER "
        "algo pronto para uso na mesa. NÃO dê apenas dicas teóricas genéricas e NÃO devolva outra pergunta pedindo para ele escolher "
        "se ele já pediu para você montar ou criar aleatório. Entregue agora uma proposta completa e pronta para jogar em tópicos claros "
        "(~200 a 350 palavras): para personagem/ficha, traga Nome, Raça, Classe (Nível 1), Antecedente, os 6 Atributos já distribuídos "
        "com modificadores (ex.: Array Padrão 15, 14, 13, 12, 10, 8), PV e CA iniciais, Equipamentos/Magias iniciais e um gancho curto "
        "de história, citando em 1 linha final que ele pode salvar a ficha em Perfil → Personagens no TableForge."
    ),
}

HANDS_ON_GENERATION_PATTERN = re.compile(
    r"\b(?:(?:quero\s+que\s+voce|voce\s+pode|pode)\s+(?:monta(?:r)?|cria(?:r)?|faz(?:er)?|gera(?:r)?|escolh(?:e|er)))"
    r"|\b(?:monta|monte|cria|crie|faz|faca|forja|forje|gera|gere)\s+(?:(?:pra\s+mim|para\s+mim|ai)\s+)?"
    r"(?:um|uma|meu|minha|algum|alguma)\s+"
    r"(?:personagem|ficha|heroi|investigador|build|npc|encontro|aventura|historia|aleatori[oa])"
    r"|\b(?:personagem|ficha|build|encontro|npc)\s+(?:pront[oa]|complet[oa]|aleatori[oa])"
    r"|\b(?:(?:cria|criar|monta|montar|faz|fazer|escolhe|escolher|gera|gerar)\s+(?:um|uma)?\s*aleatori[oa])"
    r"|\b(?:nao\s+tenho\s+ideia.*?\b(?:cria|monta|faz|escolhe|aleatori[oa]))"
    r"|\b(?:escolhe\s+(?:voce|pra\s+mim|para\s+mim)|pode\s+escolher|qualquer\s+um[a]?\s+serve|surpreenda)",
    re.IGNORECASE,
)

DETAILED_QUESTION_PATTERN = re.compile(
    r"\b(?:como\s+(?:funciona|joga|jogar|se\s+joga|criar|crio|montar|monto|gerenciar|gerencio|usar|uso|fazer|faco)|"
    r"me\s+(?:ajuda|ensina|explica|fala\s+sobre|conta\s+sobre)|explica|explique|fala\s+sobre|passo\s+a\s+passo|"
    r"visao\s+geral|resumo\s+d[aeo]s?\s+regras|diferenca\s+entre|comparac(?:ao|oes)|quais\s+(?:sao\s+)?as\s+(?:regras|etapas|fases)|"
    r"regras\s+(?:de|do|da|gerais))\b",
    re.IGNORECASE,
)

NO_SOURCES_ANSWER = (
    "As chamas da minha forja ainda não iluminaram esses pergaminhos, viajante. "
    "Não tenho as plantas para essa resposta no momento."
)

INCOMPLETE_TAG_REGEX = re.compile(r"\[[a-zA-Z\-_/]*$")

StreamEvent = Tuple[str, Any]


def env_flag(name: str, default: bool) -> bool:
    return os.getenv(name, "true" if default else "false").strip().lower() in ("true", "1", "yes")


def is_panel_source(client_source: object) -> bool:
    return str(client_source).strip().lower() == "panel"


def strip_accents(text: str) -> str:
    normalized = unicodedata.normalize("NFKD", text)
    return "".join(char for char in normalized if not unicodedata.combining(char))


def build_platform_keyword_pattern() -> "re.Pattern[str]":
    keywords = sorted(
        {re.escape(strip_accents(keyword.lower())) for keyword in PLATFORM_KEYWORDS},
        key=len,
        reverse=True,
    )
    return re.compile(r"\b(?:" + "|".join(keywords) + r")\b")


PLATFORM_KEYWORD_PATTERN = build_platform_keyword_pattern()


async def iter_expression_deltas(chunks: AsyncIterator[str]) -> AsyncIterator[StreamEvent]:
    buffer = ""
    expression: IgnisExpression = "neutral"

    async for chunk in chunks:
        buffer += chunk
        while True:
            match = EXPRESSION_TAG_REGEX.search(buffer)
            if match is None:
                break
            if match.group(1).strip().lower() not in EXPRESSION_ALIASES:
                yield "delta", {"expression": expression, "text": buffer[: match.end()]}
                buffer = buffer[match.end():]
                continue
            leading_text = buffer[: match.start()]
            if leading_text:
                yield "delta", {"expression": expression, "text": leading_text}
            expression = normalize_ignis_expression(match.group(1), default="focused")
            yield "expression", {"expression": expression}
            buffer = buffer[match.end():]

        pending_tag = INCOMPLETE_TAG_REGEX.search(buffer)
        cut = pending_tag.start() if pending_tag else len(buffer)
        if cut > 0:
            yield "delta", {"expression": expression, "text": buffer[:cut]}
            buffer = buffer[cut:]

    if buffer:
        yield "delta", {"expression": expression, "text": buffer}


def normalize_personality_prompt(template: str) -> str:
    marker_index = template.find(LEGACY_CONTEXT_MARKER)
    cleaned = template.strip() if marker_index == -1 else template[:marker_index].rstrip().rstrip("-").strip()
    if any(marker in cleaned for marker in LEGACY_DEFAULT_PROMPT_MARKERS):
        return IGNIS_PROMPT_TEMPLATE
    return cleaned


def clean_user_name(user_name: Optional[str]) -> Optional[str]:
    if not user_name:
        return None
    collapsed = " ".join(user_name.replace("{", "").replace("}", "").split())
    return collapsed[:MAX_USER_NAME_LENGTH].strip() or None


def format_traveler(user_name: Optional[str]) -> str:
    return TRAVELER_PROMPT_TEMPLATE.format(name=user_name) if user_name else ""


def personalize_response(response: AskIgnisResponse, user_name: Optional[str]) -> AskIgnisResponse:
    if not user_name or TRAVELER_PLACEHOLDER not in response.answer:
        return response
    replacement = f", {user_name}"
    segments = list(response.segments)
    for index, segment in enumerate(segments):
        if TRAVELER_PLACEHOLDER in segment.text:
            segments[index] = segment.model_copy(update={"text": segment.text.replace(TRAVELER_PLACEHOLDER, replacement, 1)})
            break
    return response.model_copy(update={"answer": response.answer.replace(TRAVELER_PLACEHOLDER, replacement, 1), "segments": segments})


def format_history(history: Optional[List[ChatTurn]]) -> str:
    if not history:
        return NO_HISTORY_TEXT
    return "\n".join(
        f"{'Viajante' if turn.role == 'user' else 'Ignis'}: {turn.text.strip()}" for turn in history
    )


COREFERENCE_PATTERN = re.compile(
    r"\b(del[ae]s?|dess[ae]s?|dest[ae]s?|diss?o|el[ae]s?|ess[ae]s?|est[ae]s?|aqu[ei]l[oa]s?|ness[ae]s?|"
    r"qual o (dano|alcance|custo|tempo|efeito|raio|alvo)|"
    r"quant[oa]s? (alvos?|dados?|turnos?|rodadas?|vezes)|"
    r"e (se|como|qual|no|na|em|quanto)|"
    r"e na vers[aã]o|e no n[ií]vel|"
    r"(?:cria|criar|monta|montar|faz|fazer|escolhe|escolher|gera|gerar)\s+(?:um|uma|algum|alguma|qualquer|pra\s+mim|para\s+mim)|"
    r"aleat[oó]ri[oa]s?|qualquer\s+um[a]?|n[aã]o\s+tenho\s+ideia|pode\s+escolher)\b",
    re.IGNORECASE,
)

MECHANICAL_EXPANSIONS = [
    (re.compile(r"\b(ca|classe de armadura)\b", re.IGNORECASE), "CA (Classe de Armadura / Armor Class)"),
    (re.compile(r"\b(cd|classe de dificuldade)\b", re.IGNORECASE), "CD (Classe de Dificuldade / Difficulty Class DC)"),
    (re.compile(r"\b(pv|pontos de vida)\b", re.IGNORECASE), "PV (Pontos de Vida / Hit Points HP)"),
    (re.compile(r"\b(pm|pontos de mana)\b", re.IGNORECASE), "PM (Pontos de Mana)"),
    (re.compile(r"\b(nd|nivel de desafio)\b", re.IGNORECASE), "ND (Nível de Desafio / Challenge Rating CR)"),
    (re.compile(r"\b(pe|pontos de esforco)\b", re.IGNORECASE), "PE (Pontos de Esforço)"),
    (re.compile(r"\b(atk)\b", re.IGNORECASE), "ataque"),
    (re.compile(r"\b(init)\b", re.IGNORECASE), "iniciativa"),
    (re.compile(r"\b(save|saving throw)\b", re.IGNORECASE), "teste de resistência (salvaguarda)"),
]


def expand_mechanical_terms(text: str) -> str:
    expanded = text
    for pattern, replacement in MECHANICAL_EXPANSIONS:
        if pattern.search(expanded):
            expanded = pattern.sub(replacement, expanded, count=1)
    return expanded


BOARDGAME_GENERIC_TERMS = {
    "boardgame",
    "boardgames",
    "board game",
    "board games",
    "jogo de tabuleiro",
    "jogos de tabuleiro",
    "de tabuleiro",
    "jogo",
    "jogos",
    "tabuleiro",
    "tabulero",
}

USER_GAME_PATTERNS = [
    re.compile(r"\b(?:como\s+(?:se\s+)?joga|como\s+jogar|como\s+funciona\s+o\s+jogo)\s+([A-Za-zÀ-ÿ0-9\s:'\-]+)", re.IGNORECASE),
    re.compile(r"\b(?:jogo|boardgame|board\s*game|manual\s+(?:do|de|da)?|regras\s+(?:do|da|de)?)\s+([A-Za-zÀ-ÿ0-9\s:'\-]+)", re.IGNORECASE),
    re.compile(r"\b(?:fala\s+sobre|sabe\s+sobre|conhece\s+o\s+jogo|conhece)\s+([A-Za-zÀ-ÿ0-9\s:'\-]+)", re.IGNORECASE),
    re.compile(r"\b(?:na\s+verdade\s+[eé]|ele\s+(?:se\s+)?chama|se\s+chama|o\s+nome\s+(?:dele\s+|do\s+jogo\s+)?[eé]|quis\s+dizer)\s+([A-Za-zÀ-ÿ0-9\s:'\-]+)", re.IGNORECASE),
]

IGNIS_GAME_PATTERNS = [
    re.compile(r"(?:pergaminhos|manual|compendio|regras|plantas)\s+(?:de|do|da|sobre)\s+([A-Za-zÀ-ÿ0-9\s:'\-]+?)(?:,|\.|\s+na\s+bigorna|\s+em\s+meus|\s+viajante)", re.IGNORECASE),
    re.compile(r"(?:Livro\s+do\s+Jogador|Guia|Manual)\s+de\s+([A-Za-zÀ-ÿ0-9\s:'\-]+?)(?:,|\.|\s+\(|$)", re.IGNORECASE),
]

GAME_TITLE_LEADING_STOP_WORDS = {
    "entao", "que", "de", "do", "da", "dos", "das", "d", "pra", "pro", "para", "e", "mas", "agora", "mesmo",
    "ai", "so", "tambem", "tbm", "tb", "ja", "ne", "porem", "com", "sem", "em", "no", "na", "ou", "se", "esse", "essa",
    "este", "esta", "desse", "dessa", "deste", "desta", "nesse", "nessa", "neste", "nesta", "aquele", "aquela",
    "daquele", "daquela", "naquele", "naquela", "outro", "outra", "um", "uma", "meu", "minha", "nosso", "nossa",
    "qual", "quais", "quem", "onde", "quando", "como", "porque", "por", "aqui", "ali", "la", "hoje", "sempre",
    "nunca", "basico", "basica", "base", "tu", "vc", "voce", "tem", "sabe", "conhece", "manja", "tabuleiro", "tabulero",
}

ANAPHORIC_TOPIC_PATTERN = re.compile(
    r"\b(?:dess[ea]|dest[ea]|ness[ea]|nest[ea]|daquel[ea]|naquel[ea]|d?o\s+mesmo|d?o\s+proprio)\s+"
    r"(?:jogo|board\s*game|boardgame|sistema|rpg|manual|livro|compendio|aventura|campanha|mesa)\b"
    r"|\b(?:nele|nela)\b",
    re.IGNORECASE,
)

CATEGORY_SWITCH_PATTERN = re.compile(
    r"\b(?:nao\s+(?:e|era|seria|to\s+falando|estou\s+falando)\s+(?:d[oe]\s+|sobre\s+(?:o\s+)?)?rpg|boar?di?\s*games?|jogos?\s+de\s+tabulei?ro)\b",
    re.IGNORECASE,
)

NEGATION_REPLY_PATTERN = re.compile(
    r"\b(nao\s+e|nao\s+era|nao\s+seria|nao\s+estou\s+falando|nao\s+to\s+falando|nao\s+quero|esquece\s+o|sem\s+ser)\b",
    re.IGNORECASE,
)

TOPIC_CORRECTION_PATTERN = re.compile(
    r"\b(?:na\s+verdade|ele\s+(?:se\s+)?chama|se\s+chama|chama\s+se|o\s+nome\s+(?:dele\s+|do\s+jogo\s+)?e|quis\s+dizer|quero\s+dizer|nao\s+e\s+esse)\b",
    re.IGNORECASE,
)

CHARACTER_CREATION_PATTERN = re.compile(
    r"\b(?:criar|cria|montar|monta|fazer|faz|construir|constroi|gerar|forjar)\s+(?:(?:pra\s+mim|para\s+mim|ai)\s+)?(?:(?:um|uma|o|a|meu|minha|novo|nova|outro|outra)\s+)*(?:personagem|ficha|pj|heroi|investigador)\b"
    r"|\b(?:personagem|ficha|heroi)\s+(?:novo|nova)?\s*(?:me\s+ajuda|como\s+(?:cria|criar|monta|montar|faz|fazer))\b"
    r"|\b(?:criacao|montagem)\s+d[eao]s?\s+(?:personagem|personagens|ficha|fichas)\b",
    re.IGNORECASE,
)

SYSTEM_LIST_PATTERN = re.compile(
    r"\b(?:quais|que|quantos|lista|liste|tem|conhece|sabe|manja)\b.*?\b(?:sistemas?|rpgs?|compendios?)\b"
    r"|\b(?:sistemas?|rpgs?)\b.*?\b(?:quais|que|voce\s+(?:tem|sabe|conhece|manja))\b",
    re.IGNORECASE,
)

VERSION_QUESTION_PATTERN = re.compile(
    r"\b(?:qual|que|quais|me\s+(?:diz|diga|fala|informa|mostra)|informa|mostra|sua|tua|atual|build)\b.*?\bvers(?:ao|oes)\b"
    r"|\bvers(?:ao|oes)\b.*?\b(?:ignis|forja|atual|voce|vc|sua|tua|instalada|implantada|rodando)\b"
    r"|\bbuild\b.*?\b(?:ignis|forja|atual|voce|vc)\b",
    re.IGNORECASE,
)
EDITION_VERSION_PATTERN = re.compile(r"\bvers(?:ao|oes)\s+(?:de\s+|d[oa]\s+)?(?:\d{4}|\d+(?:\.\d+)?\s*(?:e|ed|edicao)|classica|revisada|antiga|nova)\b", re.IGNORECASE)

CONFIRMATION_REPLY_PATTERN = re.compile(
    r"^(?:sim+|nao|isso(?:\s+mesmo|\s+ai)?|exato|exatamente|claro|pode(?:\s+ser|\s+pa)?|bora|fechou|ok|beleza|certo|"
    r"[oa]s?\s+(?:primeir|segund|terceir|ultim)[oa]s?(?:\s+opcao)?|ess[ea](?:\s+mesm[oa])?|aquel[ea])[\s!.,]*$",
    re.IGNORECASE,
)

AMBIGUOUS_OPENER = (
    "Tenho compêndios de vários sistemas de RPG e jogos de tabuleiro "
    "(como D&D 5e, Tormenta 20, Pathfinder 2e, Call of Cthulhu e Catan)."
)
NEGATION_OPENER = "Entendido, viajante!"
BOARDGAME_OPENER = "Conheço bem os jogos de tabuleiro, viajante!"
CHARACTER_CREATION_OPENER = "Vamos forjar esse personagem, viajante!"
SYSTEM_LIST_OPENER = "As brasas da minha forja guardam compêndios de vários sistemas de RPG, viajante!"
VERSION_OPENER = "Os registros da minha forja estão gravados na bigorna, viajante!"
GAME_LOOKUP_OPENER = "Consultei as prateleiras da forja, viajante!"
LEGACY_CLARIFICATION_OPENERS = (
    "As chamas da minha forja guardam compêndios e manuais de milhares de jogos de tabuleiro e sistemas de RPG",
    "Entendido, viajante! Peço perdão pelas faíscas precipitadas da minha forja.",
    "O calor da bigorna e o tinir dos peões sobre o tabuleiro são velhos conhecidos da minha forja!",
    "Forjar um novo personagem é uma das tarefas mais nobres da minha bigorna, viajante!",
    "Vasculhei as prateleiras da minha forja, viajante!",
)
CLARIFICATION_OPENERS = (
    AMBIGUOUS_OPENER,
    NEGATION_OPENER,
    BOARDGAME_OPENER,
    CHARACTER_CREATION_OPENER,
    SYSTEM_LIST_OPENER,
    GAME_LOOKUP_OPENER,
    DICE_ROLL_OPENER,
    *LEGACY_CLARIFICATION_OPENERS,
)

EXPLICIT_PLATFORM_PATTERN = re.compile(r"\b(?:tableforge|table\s*forge|plataforma|aplicativo|app|painel|site)\b", re.IGNORECASE)

GAME_LOOKUP_PATTERN = re.compile(
    r"\b(?:quais|que|quantos|tem|sabe|conhece|manja|guarda|lista|liste|existe|existem)\b.*?"
    r"\b(?:boardgames?|board\s*games?|jogos?(?:\s+de\s+tabulei?ro)?|manua(?:l|is)|titulos?)\b\s+"
    r"(?:de|do|da|dos|das|sobre)\s+(?P<term>[a-z0-9][a-z0-9 ]{2,40}?)"
    r"(?=\s+(?:vc|voce|tu|que|q|ai|a[ií]|tem|sabe|conhece|manja|guarda|existe|existem)\b|[?!.,]|$)",
    re.IGNORECASE,
)

INVERTED_GAME_LOOKUP_PATTERN = re.compile(
    r"^(?:sobre\s+|de\s+|do\s+|da\s+)?(?P<term>[a-z0-9][a-z0-9 ]{2,30}?)\s+"
    r"(?:quais|que|quantos)\s+(?:boardgames?|board\s*games?|jogos?(?:\s+de\s+tabulei?ro)?|manua(?:l|is))\b",
    re.IGNORECASE,
)

BOARDGAME_CAPABILITY_PATTERN = re.compile(
    r"\b(?:sabe|conhece|manja|tem|guarda|entende|quais|que)\b.*?\b(?:boardgames?|board\s*games?|jogos?\s+de\s+tabulei?ro)\b"
    r"|\b(?:boardgames?|board\s*games?|jogos?\s+de\s+tabulei?ro)\b.*?\b(?:voce\s+)?(?:sabe|conhece|manja|entende|tem)\b",
    re.IGNORECASE,
)

BOARDGAME_SPEC_PATTERN = re.compile(
    r"\b(?:quantos\s+jogadores|minimo\s+de\s+jogadores|maximo\s+de\s+jogadores|numero\s+de\s+jogadores|"
    r"tempo\s+de\s+(?:jogo|partida)|quanto\s+tempo\s+(?:dura|leva)|duracao\s+da\s+partida|"
    r"complexidade|peso\s+do\s+jogo|idade\s+minima|ficha\s+tecnica)\b",
    re.IGNORECASE,
)

AMBIGUOUS_MECHANICS = [
    (re.compile(r"\b(teste\s+de\s+morte|salvaguarda\s+contra\s+a\s+morte)\b", re.IGNORECASE), "teste de morte"),
    (re.compile(r"\b(como\s+funciona\s+o\s+combate|regras\s+de\s+combate|fase\s+de\s+combate)\b", re.IGNORECASE), "combate"),
    (re.compile(r"\b(como\s+funciona\s+o\s+descanso|regras\s+de\s+descanso|descanso\s+curto|descanso\s+longo)\b", re.IGNORECASE), "descanso"),
    (re.compile(r"\b(regras\s+de\s+iniciativa|como\s+funciona\s+a\s+iniciativa|rolagem\s+de\s+iniciativa)\b", re.IGNORECASE), "iniciativa"),
    (re.compile(r"\b(como\s+(?:se\s+)?calcula\s+o\s+dano|calculo\s+de\s+dano|rolagem\s+de\s+dano)\b", re.IGNORECASE), "cálculo de dano"),
    (re.compile(r"\b(como\s+(?:se\s+)?pontua|como\s+ganha|como\s+vence|condicoes?\s+de\s+vitoria|criterio\s+de\s+desempate)\b", re.IGNORECASE), "pontuação e vitória"),
    (re.compile(r"\b(o\s+que\s+(?:eu\s+)?posso\s+fazer\s+no\s+meu\s+turno|acoes?\s+no\s+turno|quantas\s+acoes)\b", re.IGNORECASE), "ações no turno"),
    (re.compile(r"\b(como\s+funciona\s+a\s+magia|regras\s+de\s+magia|espacos\s+de\s+magia|circulos?\s+de\s+magia)\b", re.IGNORECASE), "magias"),
    (re.compile(r"\b(como\s+subir\s+de\s+nivel|passar\s+de\s+nivel|progressao\s+de\s+nivel)\b", re.IGNORECASE), "progressão de nível"),
    (re.compile(r"\b(quais\s+(?:sao\s+as\s+)?classes|quais\s+(?:sao\s+as\s+)?racas)\b", re.IGNORECASE), "classes e raças"),
]


def clean_game_title(title: str) -> Optional[str]:
    cleaned = title.strip(" ?.,!;:-\"'")
    cleaned = re.sub(r"^(?:o|a|os|as|um|uma)\s+", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s+(?:por\s+favor|pfv|pfvr|valeu|obrigado|tbm|tb|tambem)$", "", cleaned, flags=re.IGNORECASE)
    cleaned_lower = strip_accents(cleaned.lower())
    colloquial_lower = normalize_colloquial_pt(cleaned)
    if (
        cleaned_lower in BOARDGAME_GENERIC_TERMS
        or colloquial_lower in BOARDGAME_GENERIC_TERMS
        or ANAPHORIC_TOPIC_PATTERN.search(cleaned_lower)
        or ANAPHORIC_TOPIC_PATTERN.search(colloquial_lower)
        or detect_ambiguous_mechanic(f"regras de {cleaned_lower}") is not None
    ):
        return None
    words = re.findall(r"[a-z0-9]+", cleaned_lower)
    norm_words = colloquial_lower.split()
    if (
        not words
        or words[0] in GAME_TITLE_LEADING_STOP_WORDS
        or (norm_words and norm_words[0] in GAME_TITLE_LEADING_STOP_WORDS)
        or all(word in PARTIAL_STOP_WORDS for word in words)
        or (norm_words and all(word in PARTIAL_STOP_WORDS for word in norm_words))
    ):
        return None
    if len(cleaned) < 2 or len(cleaned) > 50:
        return None
    return cleaned.strip()


def extract_game_from_text(text: str, patterns: List[re.Pattern]) -> Optional[str]:
    for pat in patterns:
        match = pat.search(text)
        if match:
            title = clean_game_title(match.group(1))
            if title:
                return title
    return None


MECHANIC_ACTION_CUE_PATTERN = re.compile(
    r"\b(?:funciona|regras?|calcula|calculo|rolagem|fazer|faz|solta|soltar|conjura|conjurar|lancar|atacar|bater|lutar|"
    r"pontua|ganha|ganhar|vence|vencer|subir|passar|progressao|zera|zerar|morre|morrer|morte|recuperar|descansando|quantas\s+acoes)\b",
    re.IGNORECASE,
)

MECHANIC_NOUN_CUE_PATTERN = re.compile(
    r"\b(?:morte|morre|morrer|pv|vida|salvaguarda|combate|luta|lutar|batalha|atacar|bater|descanso|descansando|dormir|"
    r"iniciativa|dano|pontua|pontuacao|pontos?|ganha|ganhar|vence|vencer|vitoria|desempate|acoes|magias?|feiticos?|"
    r"conjurar|soltar|nivel|progressao)\b",
    re.IGNORECASE,
)


def detect_ambiguous_mechanic(question: str, embeddings: Optional[Any] = None) -> Optional[str]:
    raw_norm = strip_accents(question.lower())
    colloquial_norm = normalize_colloquial_pt(question)
    for text in (raw_norm, colloquial_norm):
        for pattern, topic in AMBIGUOUS_MECHANICS:
            if pattern.search(text):
                return topic
    if (
        MECHANIC_ACTION_CUE_PATTERN.search(colloquial_norm)
        and MECHANIC_NOUN_CUE_PATTERN.search(colloquial_norm)
        and not EXPLICIT_PLATFORM_PATTERN.search(colloquial_norm)
    ):
        amb_match = DEFAULT_SEMANTIC_CLASSIFIER.match_for(colloquial_norm, "ambiguous_mechanic", embeddings=embeddings)
        if amb_match is not None and amb_match.detail and amb_match.score >= 0.33:
            return amb_match.detail
    return None


def is_clarification_turn(text: str) -> bool:
    return text.lstrip().startswith(CLARIFICATION_OPENERS)


def is_reply_to_ignis_question(question: str, history: Optional[List[ChatTurn]]) -> bool:
    if not history or history[-1].role not in ("ignis", "assistant") or not history[-1].text.rstrip().endswith("?"):
        return False
    for candidate in (strip_accents(question.strip().lower()), normalize_colloquial_pt(question)):
        if CONFIRMATION_REPLY_PATTERN.match(candidate):
            return True
    return False


def last_substantive_user_turn(history: List[ChatTurn]) -> str:
    user_turns = [turn.text for turn in history if turn.role == "user"]
    for text in reversed(user_turns):
        normalized = strip_accents(text.lower())
        is_short = len(text.split()) <= FOLLOW_UP_MAX_WORDS
        if not is_short and COREFERENCE_PATTERN.search(normalized) is None and CONFIRMATION_REPLY_PATTERN.match(normalized.strip()) is None:
            return text
    return user_turns[-1] if user_turns else ""


def is_version_question(normalized_question: str) -> bool:
    if EDITION_VERSION_PATTERN.search(normalized_question):
        return False
    return VERSION_QUESTION_PATTERN.search(normalized_question) is not None


def build_version_response(
    version: str,
    build: Optional[str],
    llm_model: Optional[str],
    embeddings_model: str,
    system_count: int,
    game_title_count: int,
    web_search_status: Optional[str] = None,
) -> AskIgnisResponse:
    build_text = f" (build {build})" if build else ""
    web_text = f" Busca web (DuckDuckGo): {web_search_status}." if web_search_status else ""
    paragraph1 = f"{VERSION_OPENER} Esta forja roda a versão {version}{build_text} do Ignis."
    paragraph2 = (
        f"Modelo de linguagem ativo: {llm_model or 'nenhum provedor configurado'}. "
        f"Embeddings: {embeddings_model}. "
        f"Compêndios indexados: {system_count} sistemas de RPG e {game_title_count} títulos de jogos de tabuleiro."
        f"{web_text}"
    )
    paragraph3 = "Se precisar conferir a compatibilidade com o Painel ou com o app, compare esta versão com a mais recente publicada."
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}\n\n{paragraph3}",
        expression="confident",
        segments=[
            SpeechSegment(expression="confident", text=paragraph1),
            SpeechSegment(expression="focused-on-paper", text=paragraph2),
            SpeechSegment(expression="wink", text=paragraph3),
        ],
        source_documents=[],
    )


def build_system_list_response(system_names: List[str]) -> AskIgnisResponse:
    paragraph1 = SYSTEM_LIST_OPENER
    paragraph2 = (
        f"Hoje tenho regras indexadas de: {', '.join(system_names)}."
        if system_names
        else "No momento ainda não há compêndios de RPG indexados na forja."
    )
    paragraph3 = "Também tenho manuais de milhares de jogos de tabuleiro — qual sistema ou jogo quer consultar?"
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}\n\n{paragraph3}",
        expression="confident",
        segments=[
            SpeechSegment(expression="confident", text=paragraph1),
            SpeechSegment(expression="focused-on-paper", text=paragraph2),
            SpeechSegment(expression="wink", text=paragraph3),
        ],
        source_documents=[],
    )


def build_ambiguous_clarification_response(topic: str) -> AskIgnisResponse:
    paragraph1 = AMBIGUOUS_OPENER
    paragraph2 = f"Para qual sistema ou jogo você quer consultar as regras de {topic}, viajante?"
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}",
        expression="focused",
        segments=[
            SpeechSegment(expression="neutral", text=paragraph1),
            SpeechSegment(expression="focused", text=paragraph2),
        ],
        source_documents=[],
    )


def is_generic_character_creation_request(question: str, embeddings: Optional[Any] = None) -> bool:
    raw_norm = strip_accents(question.lower())
    colloquial_norm = normalize_colloquial_pt(question)
    if EXPLICIT_PLATFORM_PATTERN.search(raw_norm) or EXPLICIT_PLATFORM_PATTERN.search(colloquial_norm):
        return False
    if CHARACTER_CREATION_PATTERN.search(raw_norm) or CHARACTER_CREATION_PATTERN.search(colloquial_norm):
        return True
    if re.search(r"\b(?:personagem|ficha|heroi)\b", colloquial_norm):
        match = DEFAULT_SEMANTIC_CLASSIFIER.classify(colloquial_norm, embeddings=embeddings)
        if match.intent == "character_creation" and match.score >= 0.38 and match.margin >= 0.05:
            return True
    return False


def build_character_creation_clarification_response() -> AskIgnisResponse:
    paragraph1 = CHARACTER_CREATION_OPENER
    paragraph2 = (
        "Você quer salvar a ficha no app TableForge (Perfil → Personagens), "
        "montar um personagem genérico ou seguir as regras de algum sistema (qual)?"
    )
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}",
        expression="focused",
        segments=[
            SpeechSegment(expression="wink", text=paragraph1),
            SpeechSegment(expression="focused", text=paragraph2),
        ],
        source_documents=[],
    )


def build_negation_correction_response(rejected_system_name: str) -> AskIgnisResponse:
    paragraph1 = NEGATION_OPENER
    paragraph2 = f"Afastei os compêndios de {rejected_system_name}. Qual jogo de tabuleiro ou sistema de RPG você quer consultar?"
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}",
        expression="focused",
        segments=[
            SpeechSegment(expression="wink", text=paragraph1),
            SpeechSegment(expression="focused", text=paragraph2),
        ],
        source_documents=[],
    )


def extract_game_lookup_term(normalized_question: str) -> Optional[str]:
    generic_lookup_words = BOARDGAME_GENERIC_TERMS | {"tambem", "tbm", "tb", "ai", "aqui", "hoje", "mesa", "regras", "regra"}
    for text in (normalize_colloquial_pt(normalized_question), normalized_question):
        match = GAME_LOOKUP_PATTERN.search(text) or INVERTED_GAME_LOOKUP_PATTERN.search(text)
        if match:
            term = re.sub(r"\s+(?:tambem|tbm|tb|ai|aqui)$", "", match.group("term").strip(), flags=re.IGNORECASE).strip()
            term_words = term.split()
            if len(term) >= 3 and term not in generic_lookup_words and not all(w in generic_lookup_words for w in term_words):
                return term
    return None


def build_game_lookup_response(
    term: str,
    titles: List[str],
    truncated: bool = False,
    rpg_system_name: Optional[str] = None,
) -> AskIgnisResponse:
    label = term.strip().title()
    rpg_note = f" Também tenho o RPG {rpg_system_name}." if rpg_system_name else ""
    if titles:
        paragraph1 = f"{GAME_LOOKUP_OPENER} Sobre {label}, tenho estes manuais:"
        paragraph2 = "\n".join(f"- {title}" for title in titles)
        if truncated:
            paragraph2 += "\n- ...e outros; diga o título completo se o seu não estiver aqui."
        paragraph3 = f"{rpg_note.strip()} Qual deles quer consultar?".strip()
        expression2 = "focused-on-paper"
    else:
        paragraph1 = f"{GAME_LOOKUP_OPENER} Ainda não tenho manual de jogo de tabuleiro sobre {label}.{rpg_note}"
        paragraph2 = "Ele pode estar catalogado com o título original em inglês — quer tentar o nome completo ou outro jogo?"
        return AskIgnisResponse(
            answer=f"{paragraph1}\n\n{paragraph2}",
            expression="exhausted",
            segments=[
                SpeechSegment(expression="exhausted", text=paragraph1),
                SpeechSegment(expression="wink", text=paragraph2),
            ],
            source_documents=[],
        )
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}\n\n{paragraph3}",
        expression="confident",
        segments=[
            SpeechSegment(expression="confident", text=paragraph1),
            SpeechSegment(expression=expression2, text=paragraph2),
            SpeechSegment(expression="wink", text=paragraph3),
        ],
        source_documents=[],
    )


def build_boardgame_capability_response() -> AskIgnisResponse:
    paragraph1 = BOARDGAME_OPENER
    paragraph2 = (
        "Guardo mais de 22 mil manuais oficiais indexados (como Catan, Carcassonne, Terraforming Mars, Dixit e Zombicide). "
        "Qual jogo você quer consultar?"
    )
    return AskIgnisResponse(
        answer=f"{paragraph1}\n\n{paragraph2}",
        expression="confident",
        segments=[
            SpeechSegment(expression="confident", text=paragraph1),
            SpeechSegment(expression="wink", text=paragraph2),
        ],
        source_documents=[],
    )


def build_retrieval_query(
    question: str,
    history: Optional[List[ChatTurn]] = None,
    active_system_name: Optional[str] = None,
    active_game_title: Optional[str] = None,
) -> str:
    expanded = expand_mechanical_terms(question)
    colloquial = normalize_colloquial_pt(question)
    is_correction = TOPIC_CORRECTION_PATTERN.search(colloquial) is not None
    if history:
        is_short = len(question.split()) <= FOLLOW_UP_MAX_WORDS
        has_coreference = COREFERENCE_PATTERN.search(strip_accents(question.lower())) is not None
        previous_turn = last_substantive_user_turn(history)
        if (is_short or has_coreference) and not is_correction and previous_turn:
            expanded = expand_mechanical_terms(f"{previous_turn} {question}".strip())
    topic = active_game_title or active_system_name
    if is_correction and topic and not MECHANIC_NOUN_CUE_PATTERN.search(colloquial):
        return f"{topic} visão geral regras como funciona preparação objetivo".strip()
    if topic and strip_accents(topic.lower()) not in strip_accents(expanded.lower()):
        return f"{topic} {expanded}".strip()
    return expanded


def resolve_response_depth(
    question: str,
    context_text: Optional[str] = None,
    history: Optional[List[ChatTurn]] = None,
    decision: Optional[RouteDecision] = None,
) -> str:
    if context_text == CASUAL_CONTEXT or (decision is not None and decision.intent == "greeting"):
        return "casual"
    colloquial = normalize_colloquial_pt(question)
    if HANDS_ON_GENERATION_PATTERN.search(colloquial):
        return "hands_on"
    if history and any(cue in colloquial for cue in ("aleatorio", "aleatoria", "escolhe", "qualquer um", "pra mim", "para mim")):
        recent_user_text = " ".join(normalize_colloquial_pt(turn.text) for turn in history[-4:] if turn.role == "user")
        if re.search(r"\b(?:personagem|ficha|heroi|npc|encontro|build)\b", recent_user_text) and re.search(
            r"\b(?:cria|criar|monta|montar|faz|fazer|escolhe|aleatori[oa])\b", colloquial
        ):
            return "hands_on"
    if decision is not None and decision.depth in DEPTH_DIRECTIVES:
        if decision.depth == "concise" and DETAILED_QUESTION_PATTERN.search(colloquial):
            return "detailed"
        return decision.depth
    if decision is not None and decision.intent == "character_creation":
        return "detailed"
    if DETAILED_QUESTION_PATTERN.search(colloquial) or len(colloquial.split()) >= 14:
        return "detailed"
    return "concise"
def primary_api_key() -> str:
    return (os.getenv("GROQ_API_KEY") or os.getenv("GEMINI_API_KEY") or os.getenv("OPENAI_API_KEY", "")).strip()


def default_base_url_for(api_key: str) -> str:
    return GROQ_BASE_URL if api_key.startswith("gsk_") else GEMINI_BASE_URL


def legacy_provider_name(api_key: str) -> str:
    return "groq" if api_key.startswith("gsk_") else "gemini"


def parse_llm_chain(raw: Optional[str]) -> List[LlmChainEntry]:
    entries: List[LlmChainEntry] = []
    for item in re.split(r"[,;\s]+", (raw or "").strip()):
        if not item:
            continue
        provider, separator, model = item.partition(":")
        provider = provider.strip().lower()
        model = model.strip()
        if not separator or provider not in LLM_PROVIDERS or not model:
            raise ValueError(
                f"Entrada inválida em LLM_CHAIN: '{item}'. Use provedor:modelo com provedor em {sorted(LLM_PROVIDERS)}."
            )
        entries.append(LlmChainEntry(provider, model))
    return entries


def elapsed_ms(started_at: float) -> int:
    return int((time.perf_counter() - started_at) * 1000)


ROUTER_CHEAP_MODEL_PATTERN = re.compile(r"lite|8b|instant|mini|nano", re.IGNORECASE)
ROUTER_GREETING_MAX_WORDS = 6


@dataclass
class PipelineMetrics:
    cache_status: str = "miss"
    router_ms: int = 0
    router_bypassed: bool = False
    embed_ms: int = 0
    vector_ms: int = 0
    lexical_ms: int = 0
    rerank_ms: int = 0
    parent_ms: int = 0
    external_ms: int = 0
    ttft_ms: int = 0
    candidates_in: int = 0
    docs_out: int = 0
    context_tokens: int = 0


class IgnisAIService:
    reranker: Optional[Reranker] = None
    query_router: Optional[QueryRouter] = None
    game_index: Optional[GameTitleIndex] = None
    lexical_searcher: Optional[ChromaLexicalSearcher] = None
    parent_resolver: Optional[ParentDocumentResolver] = None
    response_cache: Optional[ScopedResponseCache] = None
    retrieval_fetch_k = 24
    lexical_fetch_k = 20
    lexical_timeout_seconds = 0.45
    retrieval_top_k = 5
    reranker_candidates = 12
    max_docs_per_source = 3
    context_max_tokens = 1800
    enable_hybrid_search = True
    enable_parent_retrieval = True
    router_bypass_confident_local = True
    knowledge_epoch = 0

    def __init__(
        self,
        chroma_dir: Optional[str] = None,
        collection_name: Optional[str] = None,
    ) -> None:
        self.base_dir = Path(__file__).resolve().parent.parent
        self.chroma_dir = Path(chroma_dir or os.getenv("CHROMA_DB_DIR", str(self.base_dir / "chroma_db")))
        self.collection_name = collection_name or os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")
        self.enable_web_search = env_flag("ENABLE_WEB_SEARCH", True)
        self.enable_duckduckgo = env_flag("ENABLE_DUCKDUCKGO_SEARCH", True)
        self.enable_hybrid_search = env_flag("ENABLE_HYBRID_SEARCH", True)
        self.enable_parent_retrieval = env_flag("ENABLE_PARENT_RETRIEVAL", True)
        self.router_bypass_confident_local = env_flag("ROUTER_BYPASS_ON_CONFIDENT_LOCAL", True)
        self.llm_timeout_seconds = float(os.getenv("LLM_TIMEOUT_SECONDS", "30"))
        self.llm_max_retries = int(os.getenv("LLM_MAX_RETRIES", "1"))
        self.llm_max_tokens = int(os.getenv("LLM_MAX_TOKENS", "900"))

        self.config_store = ConfigStore(
            local_path=self.base_dir / "ignis_config.json",
            gcs_uri=os.getenv("IGNIS_CONFIG_GCS_URI"),
            refresh_seconds=float(os.getenv("CONFIG_REFRESH_SECONDS", "30")),
        )
        self.temperature = float(os.getenv("GEMINI_TEMPERATURE") or os.getenv("OPENAI_TEMPERATURE", "0.2"))
        self.llm_chain_spec = parse_llm_chain(os.getenv("LLM_CHAIN"))
        self.model = (
            self.llm_chain_spec[0].model
            if self.llm_chain_spec
            else os.getenv("GROQ_MODEL") or os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL") or "gemini-2.5-flash"
        )
        self.expression_images: dict = {}
        self.custom_prompt_template: str = IGNIS_PROMPT_TEMPLATE
        self.secret_box = SecretBox(os.getenv("IGNIS_CONFIG_SECRET"))
        self.providers: List[dict] = []
        self._config_refresh_task: Optional[asyncio.Task[None]] = None
        self.knowledge_epoch = 0
        self._load_config()

        raw_embeddings = build_embeddings()
        self.embeddings = CachedEmbeddings(raw_embeddings, max_entries=int(os.getenv("EMBEDDING_CACHE_SIZE", "512")))

        self.vector_store: Optional[Chroma] = None
        self._init_vector_store()
        self.system_catalog, self.game_index = self._load_catalogs()
        self.lexical_searcher = ChromaLexicalSearcher(self.chroma_dir)
        self.parent_resolver = ParentDocumentResolver(
            chroma_dir=self.chroma_dir,
            max_parent_chars=int(os.getenv("PARENT_MAX_CHARS", "2200")),
        )
        self.reranker = build_reranker()
        self.retrieval_fetch_k = int(os.getenv("RETRIEVAL_FETCH_K", "24"))
        self.lexical_fetch_k = int(os.getenv("LEXICAL_FETCH_K", "20"))
        self.lexical_timeout_seconds = float(os.getenv("LEXICAL_TIMEOUT_SECONDS", "0.45"))
        self.retrieval_top_k = int(os.getenv("RETRIEVAL_TOP_K", "5"))
        self.reranker_candidates = int(os.getenv("RERANKER_CANDIDATES", "12"))
        self.max_docs_per_source = int(os.getenv("RETRIEVAL_MAX_PER_SOURCE", "3"))
        self.context_max_tokens = int(os.getenv("CONTEXT_MAX_TOKENS", "1800"))
        self.response_cache = (
            ScopedResponseCache(
                max_entries=int(os.getenv("RESPONSE_CACHE_MAX_ENTRIES", "256")),
                ttl_seconds=float(os.getenv("RESPONSE_CACHE_TTL_SECONDS", "1800")),
                semantic_threshold=float(os.getenv("SEMANTIC_CACHE_THRESHOLD", "0.965")),
            )
            if env_flag("ENABLE_RESPONSE_CACHE", True)
            else None
        )

        self.llm_chain = self._init_llm_chain()
        self.llm = self.llm_chain[0].llm if self.llm_chain else None
        self.query_router = self._init_query_router()
        self.prompt = self._build_prompt()
        self.output_parser = StrOutputParser()

    def _load_config(self) -> None:
        try:
            data = self.config_store.load()
        except Exception as error:
            logger.error("Falha ao carregar a configuração do Ignis (%s): %s", self.config_store.location, error)
            return
        if data:
            self._apply_config(data)
            logger.info("Configuração do Ignis carregada de %s", self.config_store.location)

    def _apply_config(self, data: dict) -> None:
        if "temperature" in data:
            self.temperature = float(data["temperature"])
        if "model" in data and data["model"]:
            self.model = str(data["model"])
        if "enable_web_search" in data:
            self.enable_web_search = bool(data["enable_web_search"])
        if "expression_images" in data and isinstance(data["expression_images"], dict):
            self.expression_images = data["expression_images"]
        if "personality_prompt" in data and data["personality_prompt"]:
            self.custom_prompt_template = normalize_personality_prompt(str(data["personality_prompt"]))
        if "providers" in data and isinstance(data["providers"], list):
            self.providers = self._restore_providers(data["providers"])
            if self.providers:
                self.model = self.providers[0]["model"]

    def _restore_providers(self, stored: List[Any]) -> List[dict]:
        restored: List[dict] = []
        for item in stored:
            if not isinstance(item, dict) or item.get("provider") not in LLM_PROVIDERS or not item.get("model") or not item.get("id"):
                continue
            restored.append(
                {
                    "id": str(item["id"]),
                    "provider": str(item["provider"]),
                    "model": str(item["model"]),
                    "fallback_model": str(item["fallback_model"]) if item.get("fallback_model") else None,
                    "api_key": self.secret_box.open(item.get("api_key_encrypted")),
                }
            )
        return restored

    def _merge_providers(self, entries: List[IgnisProviderEntry]) -> List[dict]:
        existing = {provider["id"]: provider for provider in self.providers}
        merged: List[dict] = []
        for entry in entries:
            api_key = (entry.api_key or "").strip() or (existing.get(entry.id) or {}).get("api_key")
            if not api_key:
                raise ValueError(
                    f"Informe a chave de API do provedor {PROVIDER_NAMES.get(entry.provider, entry.provider)} ({entry.model})."
                )
            merged.append({"id": entry.id, "provider": entry.provider, "model": entry.model, "fallback_model": (entry.fallback_model or "").strip() or None, "api_key": api_key})
        return merged

    def _provider_views(self) -> List[IgnisProviderEntry]:
        return [
            IgnisProviderEntry(
                id=provider["id"],
                provider=provider["provider"],
                model=provider["model"],
                fallback_model=provider.get("fallback_model"),
                has_api_key=bool(provider["api_key"]),
                api_key_hint=provider["api_key"][-4:] if provider["api_key"] else "",
            )
            for provider in self.providers
        ]

    def _save_config(self) -> None:
        payload = {
            "personality_prompt": self.custom_prompt_template,
            "temperature": self.temperature,
            "model": self.model,
            "enable_web_search": self.enable_web_search,
            "expression_images": self.expression_images,
            "providers": [
                {
                    "id": provider["id"],
                    "provider": provider["provider"],
                    "model": provider["model"],
                    "fallback_model": provider.get("fallback_model"),
                    "api_key_encrypted": self.secret_box.seal(provider["api_key"]) if provider["api_key"] else None,
                }
                for provider in self.providers
            ],
        }
        try:
            self.config_store.save(payload)
        except Exception as error:
            logger.error("Falha ao salvar a configuração do Ignis (%s): %s", self.config_store.location, error)
            raise RuntimeError("Não foi possível persistir a configuração do Ignis.") from error

    def _rebuild_runtime(self) -> None:
        self.prompt = self._build_prompt()
        self.llm_chain = self._init_llm_chain()
        self.llm = self.llm_chain[0].llm if self.llm_chain else None
        self.query_router = self._init_query_router()
        cache = getattr(self, "response_cache", None)
        if cache is not None:
            cache.clear()

    def notify_knowledge_updated(self) -> None:
        self.knowledge_epoch = getattr(self, "knowledge_epoch", 0) + 1
        cache = getattr(self, "response_cache", None)
        if cache is not None:
            cache.clear()
        try:
            self.system_catalog, self.game_index = self._load_catalogs()
        except Exception:
            pass

    async def arefresh_config(self) -> None:
        try:
            data = await asyncio.to_thread(self.config_store.fetch_if_changed)
        except Exception as error:
            logger.warning("Falha ao verificar atualização remota da configuração: %s", error)
            return
        if not data:
            return
        self._apply_config(data)
        self._rebuild_runtime()
        logger.info("Configuração do Ignis recarregada de %s", self.config_store.location)

    def _schedule_background_config_refresh(self) -> None:
        store = getattr(self, "config_store", None)
        if store is None or not store.is_remote:
            return
        existing_task = getattr(self, "_config_refresh_task", None)
        if existing_task is not None and not existing_task.done():
            return
        try:
            loop = asyncio.get_running_loop()
            self._config_refresh_task = loop.create_task(self.arefresh_config())
        except RuntimeError:
            pass

    def get_config(self) -> IgnisConfig:
        return IgnisConfig(
            personality_prompt=self.custom_prompt_template,
            temperature=self.temperature,
            model=self.model,
            enable_web_search=self.enable_web_search,
            expression_images=self.expression_images,
            providers=self._provider_views(),
        )

    def update_config(self, new_config: IgnisConfig) -> IgnisConfig:
        self.providers = self._merge_providers(new_config.providers)
        self.custom_prompt_template = normalize_personality_prompt(new_config.personality_prompt)
        self.temperature = new_config.temperature
        self.model = self.providers[0]["model"] if self.providers else new_config.model
        self.enable_web_search = new_config.enable_web_search
        self.expression_images = new_config.expression_images
        self._rebuild_runtime()
        self._save_config()
        return self.get_config()

    def _build_prompt(self) -> ChatPromptTemplate:
        return ChatPromptTemplate.from_messages(
            [
                SystemMessage(content=self.custom_prompt_template),
                HumanMessagePromptTemplate.from_template(HUMAN_PROMPT_TEMPLATE),
            ]
        )

    def _load_catalogs(self) -> Tuple[SystemCatalog, GameTitleIndex]:
        try:
            records = load_source_records(self.chroma_dir)
        except Exception as error:
            logger.warning("Não foi possível listar as fontes do ChromaDB para os filtros por sistema e jogo: %s", error)
            records = []
        catalog = SystemCatalog(record.source for record in records)
        game_index = GameTitleIndex(records)
        logger.info(
            "Catálogos carregados: %d fontes, %d sistemas e %d títulos de jogos de tabuleiro",
            len(records),
            catalog.system_count,
            game_index.title_count,
        )
        return catalog, game_index

    def _router_candidate(self) -> LlmCandidate:
        override = os.getenv("ROUTER_MODEL", "").strip()
        if override:
            provider, _, model = override.partition(":")
            for candidate in self.llm_chain:
                if candidate.entry.provider == provider.strip().lower() and model.strip():
                    return LlmCandidate(LlmChainEntry(candidate.entry.provider, model.strip()), candidate.llm)
        for candidate in self.llm_chain:
            if ROUTER_CHEAP_MODEL_PATTERN.search(candidate.entry.model):
                return candidate
        return self.llm_chain[-1]

    @property
    def _active_quota_tracker(self) -> ModelQuotaTracker:
        tracker = getattr(self, "quota_tracker", None)
        if tracker is None:
            tracker = ModelQuotaTracker()
            self.quota_tracker = tracker
        return tracker

    def _init_query_router(self) -> Optional[QueryRouter]:
        if not env_flag("ENABLE_QUERY_ROUTER", True) or not self.llm_chain:
            return None
        candidate = self._router_candidate()
        timeout_seconds = float(os.getenv("ROUTER_TIMEOUT_SECONDS", "4"))
        tracker = self._active_quota_tracker
        llm = ChatOpenAI(
            model=candidate.entry.model,
            temperature=0,
            api_key=candidate.llm.openai_api_key,
            base_url=candidate.llm.openai_api_base,
            timeout=timeout_seconds,
            max_retries=0,
            max_tokens=int(os.getenv("ROUTER_MAX_TOKENS", "200")),
            model_kwargs={"response_format": {"type": "json_object"}},
            http_async_client=tracker.build_httpx_client(candidate.label, timeout_seconds),
        )
        logger.info("Roteador de intenção do Ignis: %s", candidate.label)
        return QueryRouter(llm, timeout_seconds=timeout_seconds, quota_tracker=tracker, model_label=candidate.label)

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

    def _resolved_temperature(self) -> float:
        temperature = getattr(self, "temperature", None)
        if temperature is None:
            temperature = float(os.getenv("GEMINI_TEMPERATURE") or os.getenv("OPENAI_TEMPERATURE", "0.2"))
        return temperature

    def _build_chat_model(self, model_name: str, api_key: str, base_url: str, label: Optional[str] = None) -> ChatOpenAI:
        extra_kwargs: dict = {}
        if label:
            extra_kwargs["http_async_client"] = self._active_quota_tracker.build_httpx_client(label, self.llm_timeout_seconds)
        return ChatOpenAI(
            model=model_name,
            temperature=self._resolved_temperature(),
            api_key=api_key or "dummy-key-for-init",
            base_url=base_url,
            timeout=self.llm_timeout_seconds,
            max_retries=self.llm_max_retries,
            max_tokens=self.llm_max_tokens,
            **extra_kwargs,
        )

    def _candidates_from_providers(self) -> List[LlmCandidate]:
        candidates: List[LlmCandidate] = []
        for provider in self.providers:
            entry = LlmChainEntry(provider["provider"], provider["model"])
            if not provider["api_key"]:
                logger.warning("Provedor configurado %s ignorado: chave indisponível.", entry.label)
                continue
            spec = LLM_PROVIDERS[entry.provider]
            base_url = os.getenv(spec.base_url_env) or spec.default_base_url
            candidates.append(LlmCandidate(entry, self._build_chat_model(entry.model, provider["api_key"], base_url, label=entry.label)))
            fallback_model = provider.get("fallback_model")
            if fallback_model and fallback_model != entry.model:
                fallback_entry = LlmChainEntry(entry.provider, fallback_model)
                candidates.append(
                    LlmCandidate(
                        fallback_entry,
                        self._build_chat_model(fallback_model, provider["api_key"], base_url, label=fallback_entry.label),
                    )
                )
        return candidates

    def _init_llm_chain(self) -> List[LlmCandidate]:
        candidates = self._candidates_from_providers()
        for index, entry in enumerate(self.llm_chain_spec if not candidates else []):
            provider = LLM_PROVIDERS[entry.provider]
            api_key = os.getenv(provider.key_env, "").strip()
            if not api_key:
                logger.warning("LLM_CHAIN: %s ignorado porque %s não está definida.", entry.label, provider.key_env)
                continue
            model_name = self.model if index == 0 else entry.model
            effective_entry = LlmChainEntry(entry.provider, model_name)
            base_url = os.getenv(provider.base_url_env) or provider.default_base_url
            candidates.append(
                LlmCandidate(effective_entry, self._build_chat_model(model_name, api_key, base_url, label=effective_entry.label))
            )
        if not candidates and primary_api_key():
            llm = self._init_llm()
            legacy_entry = LlmChainEntry(legacy_provider_name(primary_api_key()), llm.model_name)
            candidates.append(LlmCandidate(legacy_entry, llm))
        if not candidates:
            logger.warning("Nenhum provedor de IA configurado: cadastre a cadeia de modelos no Painel.")
            return []
        logger.info("Cadeia de modelos do Ignis: %s", " -> ".join(candidate.label for candidate in candidates))
        return candidates

    def _ensure_provider(self) -> None:
        if not self.llm_chain:
            raise NoProviderConfiguredError(NO_PROVIDER_MESSAGE)

    def _init_llm(self) -> ChatOpenAI:
        api_key = primary_api_key()

        is_groq_key = api_key.startswith("gsk_")
        default_model = "llama-3.3-70b-versatile" if is_groq_key else "gemini-3.8-flash"
        default_base_url = default_base_url_for(api_key)

        active_model = getattr(self, "model", None)
        env_model = os.getenv("GROQ_MODEL") or os.getenv("GEMINI_MODEL") or os.getenv("OPENAI_MODEL")
        if is_groq_key and (active_model or env_model) and str(active_model or env_model).startswith("gemini"):
            model_name = default_model
        else:
            model_name = active_model or env_model or default_model

        base_url = os.getenv("GEMINI_BASE_URL") or os.getenv("OPENAI_BASE_URL") or default_base_url

        if not api_key:
            logger.warning(
                "Chave de API não definida no ambiente. Configure GEMINI_API_KEY ou GROQ_API_KEY no arquivo .env."
            )

        return self._build_chat_model(model_name, api_key, base_url)

    def _infer_fallback_expression(self, text: str, index: int, total: int) -> IgnisExpression:
        lowered = text.lower()
        if any(phrase in lowered for phrase in ("ainda não iluminaram esses pergaminhos", "ainda não encontrei esses pergaminhos", "não encontrei essa regra", "não tenho as plantas")):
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

        if any(phrase in clean_answer.lower() for phrase in ("ainda não iluminaram esses pergaminhos", "ainda não encontrei esses pergaminhos")):
            primary_expression: IgnisExpression = "exhausted"
        else:
            primary_expression = segments[0].expression

        return clean_answer, primary_expression, segments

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

    @property
    def _maybe_embeddings(self) -> Optional[Any]:
        return getattr(self, "embeddings", None)

    @property
    def _semantic_classifier(self) -> SemanticClassifier:
        classifier = getattr(self, "semantic_classifier", None)
        if classifier is None:
            classifier = DEFAULT_SEMANTIC_CLASSIFIER
            self.semantic_classifier = classifier
        return classifier

    def _is_platform_question(self, question: str) -> bool:
        raw_norm = strip_accents(question.lower())
        colloquial_norm = normalize_colloquial_pt(question)
        has_explicit_platform = bool(EXPLICIT_PLATFORM_PATTERN.search(raw_norm) or EXPLICIT_PLATFORM_PATTERN.search(colloquial_norm))
        detected_system = self._active_system_catalog.detect(question, embeddings=self._maybe_embeddings)
        detected_game = self._active_game_index.find_in_text(question, embeddings=self._maybe_embeddings)
        if (detected_system or detected_game) and not has_explicit_platform:
            return False
        if PLATFORM_KEYWORD_PATTERN.search(raw_norm) or PLATFORM_KEYWORD_PATTERN.search(colloquial_norm):
            return True
        if is_generic_character_creation_request(question, embeddings=self._maybe_embeddings):
            return False
        match = self._semantic_classifier.classify(colloquial_norm, embeddings=self._maybe_embeddings)
        return match.intent == "platform" and match.score >= 0.36 and match.margin >= 0.05

    def _is_greeting_or_casual(self, question: str) -> bool:
        colloquial = normalize_colloquial_pt(question)
        tokens = [token for token in re.sub(r"[^\w\s]", " ", colloquial).split() if token]
        if not tokens:
            return True

        filtered_tokens = [token for token in tokens if token not in ADDRESS_STOP_WORDS]
        if not filtered_tokens:
            return True

        if len(filtered_tokens) > 9:
            return False

        if all(
            token in CASUAL_CONVERSATION_WORDS
            or (len(token) >= 5 and any(string_similarity(token, word) >= 0.86 for word in CASUAL_CONVERSATION_WORDS if len(word) >= 5))
            for token in filtered_tokens
        ):
            return True

        if has_substantive_domain_cue(question):
            return False
        if self._active_system_catalog.detect(question, embeddings=self._maybe_embeddings) or self._active_game_index.find_in_text(question, embeddings=self._maybe_embeddings):
            return False
        match = self._semantic_classifier.classify(colloquial, embeddings=self._maybe_embeddings)
        return match.intent == "greeting" and match.score >= 0.48 and match.margin >= 0.10

    def _platform_guide_docs(self, is_panel: bool, question: Optional[str] = None, concise: bool = False) -> List[Document]:
        app_text = compress_platform_guide(TABLEFORGE_APP_GUIDE, question, max_sections=3) if (concise and question) else TABLEFORGE_APP_GUIDE
        if is_panel:
            panel_text = compress_platform_guide(TABLEFORGE_PANEL_GUIDE, question, max_sections=3) if (concise and question) else TABLEFORGE_PANEL_GUIDE
            return [
                Document(
                    page_content=f"{panel_text}\n\n{app_text}",
                    metadata={
                        "source": "5etools:guia_oficial_painel_tableforge",
                        "book_title": "Guia Oficial do Painel e Plataforma TableForge",
                        "page": None,
                    },
                )
            ]
        return [
            Document(
                page_content=app_text,
                metadata={
                    "source": "5etools:guia_oficial_aplicativo_tableforge",
                    "book_title": "Guia Oficial do Aplicativo TableForge",
                    "page": None,
                },
            )
        ]

    async def _asearch_lexical_store(self, query: str, search_filter: Optional[dict], k: int = 20) -> List[Document]:
        if not getattr(self, "enable_hybrid_search", False):
            return []
        searcher = getattr(self, "lexical_searcher", None)
        if searcher is None:
            chroma_dir = getattr(self, "chroma_dir", None)
            if chroma_dir is None:
                return []
            searcher = ChromaLexicalSearcher(chroma_dir)
            self.lexical_searcher = searcher
        try:
            timeout = getattr(self, "lexical_timeout_seconds", 0.45)
            return await asyncio.wait_for(asyncio.to_thread(searcher.search, query, search_filter, k), timeout=timeout)
        except Exception as error:
            logger.debug("Busca lexical FTS5 ignorada para '%s': %s", query, error)
            return []

    async def _asearch_vector_store(self, query: str, search_filter: Optional[dict], k: int = 8) -> List[Document]:
        if self.vector_store is None:
            self._init_vector_store()
        if self.vector_store is None:
            return []
        search_kwargs = {"filter": search_filter} if search_filter else {}
        try:
            return self._tag_embedding_ids(await self.vector_store.asimilarity_search(query, k=k, **search_kwargs))
        except Exception:
            try:
                return self._tag_embedding_ids(
                    await self.vector_store.amax_marginal_relevance_search(query, k=k, fetch_k=max(40, k * 5), **search_kwargs)
                )
            except Exception as search_error:
                logger.error("Erro na busca por similaridade no ChromaDB: %s", search_error, exc_info=True)
                raise RuntimeError(f"Erro ao consultar o banco vetorial: {search_error}") from search_error

    @staticmethod
    def _tag_embedding_ids(documents: List[Document]) -> List[Document]:
        for document in documents:
            document_id = getattr(document, "id", None)
            if isinstance(document_id, str) and document_id and isinstance(document.metadata, dict):
                document.metadata.setdefault("_embedding_id", document_id)
        return documents

    @property
    def _active_system_catalog(self) -> SystemCatalog:
        catalog = getattr(self, "system_catalog", None)
        if catalog is None:
            catalog = SystemCatalog([])
            self.system_catalog = catalog
        return catalog

    @property
    def _active_game_index(self) -> GameTitleIndex:
        if self.game_index is None:
            self.game_index = GameTitleIndex([])
        return self.game_index

    def _topic_payload(self, system_key: Optional[str], game_title: Optional[str]) -> IgnisTopic:
        return IgnisTopic(
            system=system_key,
            system_name=self._active_system_catalog.display_name(system_key) if system_key else None,
            game_title=game_title,
        )

    def _carry_topic(self, topic: Optional[IgnisTopic]) -> IgnisTopic:
        if topic is None:
            return IgnisTopic()
        return self._topic_payload(topic.system, topic.game_title)

    def _resolve_inherited_topic(
        self,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic],
        negated_system: Optional[str],
        switches_category: bool,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        catalog = self._active_system_catalog
        if topic is not None:
            if topic.system and topic.system != negated_system and catalog.sources_for(topic.system):
                if switches_category:
                    return None, None, topic.system
                return topic.system, None, negated_system
            if topic.game_title:
                return None, topic.game_title, negated_system

        if not history:
            return None, None, negated_system

        for turn in reversed(history):
            if turn.role == "user":
                turn_system = catalog.detect(turn.text)
                if turn_system and turn_system != negated_system:
                    if switches_category:
                        return None, None, turn_system
                    return turn_system, None, negated_system
                turn_game = self._active_game_index.find_in_text(turn.text) or extract_game_from_text(turn.text, USER_GAME_PATTERNS)
                if turn_game:
                    return None, turn_game, negated_system
            elif turn.role in ("ignis", "assistant"):
                if is_clarification_turn(turn.text):
                    continue
                turn_system = catalog.detect(turn.text)
                if turn_system and turn_system != negated_system:
                    if switches_category:
                        return None, None, turn_system
                    return turn_system, None, negated_system
                turn_game = extract_game_from_text(turn.text, IGNIS_GAME_PATTERNS)
                if turn_game:
                    return None, turn_game, negated_system

        return None, None, negated_system

    def _resolve_active_topic(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic] = None,
    ) -> Tuple[Optional[str], Optional[str], Optional[str]]:
        catalog = self._active_system_catalog
        emb = self._maybe_embeddings
        normalized = strip_accents(question.lower())
        colloquial = normalize_colloquial_pt(question)
        negated_system = catalog.detect_negated(question)
        direct_system = catalog.detect(question, embeddings=emb)
        switches_category = bool(CATEGORY_SWITCH_PATTERN.search(normalized) or CATEGORY_SWITCH_PATTERN.search(colloquial))
        is_topic_correction = bool(TOPIC_CORRECTION_PATTERN.search(normalized) or TOPIC_CORRECTION_PATTERN.search(colloquial))
        inherited_system, inherited_game, inherited_negated = self._resolve_inherited_topic(
            history, topic, negated_system, switches_category
        )

        if (ANAPHORIC_TOPIC_PATTERN.search(normalized) or ANAPHORIC_TOPIC_PATTERN.search(colloquial)) and not switches_category and not is_topic_correction and (inherited_system or inherited_game):
            return inherited_system, inherited_game, inherited_negated

        direct_game = self._active_game_index.find_in_text(question, embeddings=emb)
        if not direct_game and (is_topic_correction or not (inherited_system or inherited_game)):
            direct_game = extract_game_from_text(question, USER_GAME_PATTERNS)

        if direct_game and (switches_category or is_topic_correction or not direct_system):
            return None, direct_game, negated_system
        if direct_system and not switches_category:
            return direct_system, None, negated_system

        if is_topic_correction:
            return None, None, negated_system

        if inherited_system or inherited_game or inherited_negated:
            return inherited_system, inherited_game, inherited_negated

        return None, None, negated_system or direct_system

    def _check_conversational_intercept(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic] = None,
        is_panel: bool = False,
        decision: Optional[RouteDecision] = None,
    ) -> Optional[AskIgnisResponse]:
        emb = self._maybe_embeddings
        catalog = self._active_system_catalog

        if decision is not None:
            if decision.intent in ("tool_dice", "tool_coin", "tool_turn_order", "tool_pick_option", "tool_name"):
                routed_tool = execute_routed_tool(decision.intent, decision.tool_args, question)
                if routed_tool is not None:
                    return routed_tool
            if is_panel and decision.intent == "version" and not decision.system and not decision.game_title:
                return self._version_response()
            if decision.intent == "game_lookup" and decision.lookup_term:
                titles = self._active_game_index.search(decision.lookup_term, limit=MAX_PARTIAL_MATCHES + 1)
                rpg_sys = catalog.detect(decision.lookup_term, embeddings=emb)
                return build_game_lookup_response(
                    decision.lookup_term,
                    titles[:MAX_PARTIAL_MATCHES],
                    truncated=len(titles) > MAX_PARTIAL_MATCHES,
                    rpg_system_name=catalog.display_name(rpg_sys) if rpg_sys else None,
                )
            if decision.intent == "boardgame_capability" and not decision.game_title:
                return build_boardgame_capability_response()
            if decision.intent == "system_list" and not decision.system and not decision.game_title:
                return build_system_list_response(catalog.available_systems())

        tabletop_tool = resolve_tabletop_tool_response(question)
        if tabletop_tool is not None:
            return tabletop_tool

        normalized = strip_accents(question.lower())
        colloquial = normalize_colloquial_pt(question)
        direct_game = self._active_game_index.find_in_text(question, embeddings=emb) or extract_game_from_text(question, USER_GAME_PATTERNS)
        direct_system = catalog.detect(question, embeddings=emb)

        if is_panel and (is_version_question(normalized) or is_version_question(colloquial)) and not direct_game and direct_system is None:
            return self._version_response()

        lookup_term = extract_game_lookup_term(normalized)
        if lookup_term:
            titles = self._active_game_index.search(lookup_term, limit=MAX_PARTIAL_MATCHES + 1)
            rpg_system = catalog.detect(lookup_term, embeddings=emb)
            return build_game_lookup_response(
                lookup_term,
                titles[:MAX_PARTIAL_MATCHES],
                truncated=len(titles) > MAX_PARTIAL_MATCHES,
                rpg_system_name=catalog.display_name(rpg_system) if rpg_system else None,
            )

        sem_match = self._semantic_classifier.classify(colloquial, embeddings=emb)

        if not direct_game and (
            BOARDGAME_CAPABILITY_PATTERN.search(normalized)
            or BOARDGAME_CAPABILITY_PATTERN.search(colloquial)
            or (sem_match.intent == "boardgame_capability" and sem_match.score >= 0.42 and sem_match.margin >= 0.06)
        ):
            return build_boardgame_capability_response()

        if not direct_game and direct_system is None and (
            SYSTEM_LIST_PATTERN.search(normalized)
            or SYSTEM_LIST_PATTERN.search(colloquial)
            or (sem_match.intent == "system_list" and sem_match.score >= 0.40 and sem_match.margin >= 0.06)
        ):
            return build_system_list_response(catalog.available_systems())

        active_system, active_game, negated_system = self._resolve_active_topic(question, history, topic)
        if decision is not None:
            if decision.negated_system and not negated_system:
                negated_system = decision.negated_system
            if decision.system and not active_system and not active_game:
                active_system = decision.system
            elif decision.game_title and not active_game and not active_system:
                active_game = self._active_game_index.resolve(decision.game_title, embeddings=emb) or decision.game_title

        if negated_system and not active_system and not active_game:
            if (
                (decision is not None and decision.intent == "negation")
                or NEGATION_REPLY_PATTERN.search(normalized)
                or NEGATION_REPLY_PATTERN.search(colloquial)
                or CATEGORY_SWITCH_PATTERN.search(normalized)
                or CATEGORY_SWITCH_PATTERN.search(colloquial)
            ):
                return build_negation_correction_response(catalog.display_name(negated_system))

        if not active_system and not active_game:
            if (decision is not None and decision.intent == "character_creation" and not EXPLICIT_PLATFORM_PATTERN.search(colloquial)) or is_generic_character_creation_request(question, embeddings=emb):
                return build_character_creation_clarification_response()
            routed_mechanic = decision.mechanic_topic if decision is not None and decision.intent == "ambiguous_mechanic" else None
            mechanic_topic = routed_mechanic or detect_ambiguous_mechanic(question, embeddings=emb)
            if mechanic_topic and direct_system is None and not direct_game:
                return build_ambiguous_clarification_response(mechanic_topic)

        return None

    async def _aroute(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic] = None,
    ) -> Optional[RouteDecision]:
        if self.query_router is None:
            return None
        allowed_systems = self._active_system_catalog.system_keys() or list(SYSTEM_DISPLAY_NAMES.keys())
        decision = await self.query_router.aroute(question, history, allowed_systems, topic=topic)
        if decision is not None:
            logger.info(
                "Roteador | intenção: %s | sistema: %s | jogo: %s | busca: %s",
                decision.intent,
                decision.system,
                decision.game_title,
                decision.search_query,
            )
        return decision

    def _build_search_filter(self, question: str, active_system: Optional[str], active_game: Optional[str]) -> Optional[dict]:
        if active_system:
            sources = self._active_system_catalog.sources_for(active_system)
            return {"source": {"$in": sources}} if sources else None
        if active_game:
            title_filter = self._active_game_index.filter_for(active_game)
            if title_filter is not None:
                return title_filter
        colloquial = normalize_colloquial_pt(question)
        if active_game or CATEGORY_SWITCH_PATTERN.search(strip_accents(question.lower())) or CATEGORY_SWITCH_PATTERN.search(colloquial):
            return boardgame_filter()
        return None

    async def _arerank_and_trim(
        self,
        query: str,
        documents: List[Document],
        effective_depth: str = "concise",
        metrics: Optional[PipelineMetrics] = None,
    ) -> List[Document]:
        if not documents:
            return []

        rerank_started = time.perf_counter()
        ranked = lightweight_rerank(query, documents)
        if self.reranker is not None:
            candidate_cap = getattr(self, "reranker_candidates", 12)
            head = ranked[:candidate_cap]
            tail = ranked[candidate_cap:]
            head = await asyncio.to_thread(self.reranker.rerank, query, head, len(head))
            ranked = head + tail
        if metrics is not None:
            metrics.rerank_ms += elapsed_ms(rerank_started)

        base_top_k = getattr(self, "retrieval_top_k", 5)
        target_top_k = max(base_top_k, 6) if effective_depth in ("detailed", "hands_on") else base_top_k
        max_per_src = getattr(self, "max_docs_per_source", 3)

        parent_started = time.perf_counter()
        if getattr(self, "enable_parent_retrieval", True):
            resolver = getattr(self, "parent_resolver", None)
            if resolver is None:
                resolver = ParentDocumentResolver(chroma_dir=getattr(self, "chroma_dir", None))
                self.parent_resolver = resolver
            deduped = await asyncio.to_thread(resolver.resolve_and_deduplicate, ranked, target_top_k, max_per_src)
        else:
            deduped = cap_per_source(ranked, max_per_src)[:target_top_k]
        if metrics is not None:
            metrics.parent_ms += elapsed_ms(parent_started)

        token_budget = getattr(self, "context_max_tokens", 1800)
        if effective_depth == "hands_on":
            token_budget = int(token_budget * 1.2)
        return enforce_context_token_budget(deduped, max_tokens=token_budget)

    async def _ahybrid_search(
        self,
        query: str,
        search_filter: Optional[dict],
        metrics: Optional[PipelineMetrics] = None,
    ) -> List[Document]:
        fetch_k = getattr(self, "retrieval_fetch_k", 24)
        lex_k = getattr(self, "lexical_fetch_k", 20)

        async def _timed_vec() -> List[Document]:
            t0 = time.perf_counter()
            docs = await self._asearch_vector_store(query, search_filter, k=fetch_k)
            if metrics is not None:
                metrics.vector_ms += elapsed_ms(t0)
            return docs

        async def _timed_lex() -> List[Document]:
            if not getattr(self, "enable_hybrid_search", False):
                return []
            t0 = time.perf_counter()
            docs = await self._asearch_lexical_store(query, search_filter, k=lex_k)
            if metrics is not None:
                metrics.lexical_ms += elapsed_ms(t0)
            return docs

        vec_docs, lex_docs = await asyncio.gather(_timed_vec(), _timed_lex())
        fused = reciprocal_rank_fusion(vec_docs, lex_docs, limit=max(fetch_k, 16))
        if metrics is not None:
            metrics.candidates_in += len(fused)
        return fused

    async def _aretrieve(
        self,
        question: str,
        is_panel: bool,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic] = None,
        decision: Optional[RouteDecision] = None,
        metrics: Optional[PipelineMetrics] = None,
    ) -> Tuple[List[Document], IgnisTopic]:
        catalog = self._active_system_catalog
        emb = self._maybe_embeddings
        detected_system = catalog.detect(question, embeddings=emb) or (decision.system if decision is not None else None)
        detected_game = self._active_game_index.find_in_text(question, embeddings=emb) or (
            decision.game_title if decision is not None else None
        )
        has_explicit_platform = bool(EXPLICIT_PLATFORM_PATTERN.search(normalize_colloquial_pt(question)))
        effective_depth = resolve_response_depth(question, None, history, decision)

        if decision is None:
            is_platform = self._is_platform_question(question)
        else:
            is_platform = decision.intent == "platform" or (
                self._is_platform_question(question)
                and decision.system is None
                and decision.game_title is None
                and decision.intent not in ("rules", "character_creation")
            )
        if is_platform and ((detected_system is None and detected_game is None) or has_explicit_platform):
            guide_docs = self._platform_guide_docs(
                is_panel,
                question=question,
                concise=(effective_depth == "concise"),
            )
            if metrics is not None:
                metrics.docs_out = len(guide_docs)
            return guide_docs, self._carry_topic(topic)

        direct_question_system = catalog.detect(question, embeddings=emb)
        direct_question_game = self._active_game_index.find_in_text(question, embeddings=emb)
        active_system, active_game, _ = self._resolve_active_topic(question, history, topic)
        if decision is not None:
            if decision.system and direct_question_system is None and direct_question_game is None:
                if catalog.sources_for(decision.system) or active_system is None:
                    active_system = decision.system
                    active_game = None
            elif decision.game_title and direct_question_system is None and direct_question_game is None:
                resolved_routed_game = self._active_game_index.resolve(decision.game_title, embeddings=emb)
                if resolved_routed_game or active_game is None:
                    active_game = resolved_routed_game or decision.game_title
                    active_system = None
        active_system_name = catalog.display_name(active_system) if active_system else None

        routed_query = expand_mechanical_terms(decision.search_query) if decision is not None and decision.search_query else None
        retrieval_query = routed_query or build_retrieval_query(
            question,
            history=history,
            active_system_name=active_system_name,
            active_game_title=active_game,
        )
        if effective_depth == "hands_on":
            combined_context = f"{retrieval_query} {' '.join(t.text for t in (history or [])[-4:] if t.role == 'user')}".lower()
            if any(word in combined_context for word in ("personagem", "ficha", "heroi", "herói", "build")):
                retrieval_query = f"{retrieval_query} criação de personagem raças classes antecedentes atributos equipamento inicial".strip()
        filter_dict = self._build_search_filter(question, active_system, active_game)

        documents = await self._ahybrid_search(retrieval_query, filter_dict, metrics=metrics)
        filtered_miss = len(documents) < 3
        unindexed_system = bool(active_system and not catalog.sources_for(active_system))
        unindexed_game = bool(active_game and self._active_game_index.filter_for(active_game) is None)
        wants_game_specs = bool(active_game and BOARDGAME_SPEC_PATTERN.search(normalize_colloquial_pt(question)))
        if filtered_miss and filter_dict is not None:
            fallback_docs = await self._ahybrid_search(retrieval_query, None, metrics=metrics)
            if fallback_docs:
                documents = fallback_docs
        documents = await self._arerank_and_trim(retrieval_query, documents, effective_depth=effective_depth, metrics=metrics)
        if (filtered_miss or unindexed_system or unindexed_game or wants_game_specs) and getattr(self, "enable_web_search", False):
            ext_started = time.perf_counter()
            ext_kwargs = {"include_duckduckgo": getattr(self, "enable_duckduckgo", True)}
            if active_game:
                ext_kwargs["game_title"] = active_game
            external_docs = await fetch_external_docs(retrieval_query, **ext_kwargs)
            if metrics is not None:
                metrics.external_ms += elapsed_ms(ext_started)
            if unindexed_game and active_game and external_docs:
                for ext_doc in external_docs:
                    alt_names = ext_doc.metadata.get("alternate_names") if isinstance(ext_doc.metadata, dict) else None
                    if alt_names:
                        bridged_title = self._active_game_index.register_aliases([active_game, *alt_names])
                        if bridged_title:
                            active_game = bridged_title
                            bridged_filter = self._active_game_index.filter_for(bridged_title)
                            if bridged_filter is not None:
                                bridged_docs = await self._ahybrid_search(retrieval_query, bridged_filter, metrics=metrics)
                                if bridged_docs:
                                    documents = await self._arerank_and_trim(
                                        retrieval_query,
                                        bridged_docs,
                                        effective_depth=effective_depth,
                                        metrics=metrics,
                                    )
                            break
            documents.extend(external_docs)
            documents = enforce_context_token_budget(
                documents,
                max_tokens=getattr(self, "context_max_tokens", 1800) + 400,
            )
        if metrics is not None:
            metrics.docs_out = len(documents)
        return documents, self._topic_payload(active_system, active_game)

    async def _abuild_context(
        self,
        question: str,
        user_id: Optional[str],
        client_source: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic] = None,
        decision: Optional[RouteDecision] = None,
        _routed: bool = False,
        metrics: Optional[PipelineMetrics] = None,
    ) -> Tuple[Optional[str], List[SourceDocument], IgnisTopic]:
        self._schedule_background_config_refresh()
        is_panel = is_panel_source(client_source)
        logger.info(
            "Consulta recebida para o Ignis. Usuário: %s | Origem: %s | Histórico: %d | Pergunta: %s",
            user_id,
            "panel" if is_panel else "app",
            len(history or []),
            question,
        )

        if self._is_greeting_or_casual(question) and not is_reply_to_ignis_question(question, history):
            return CASUAL_CONTEXT, [], self._carry_topic(topic)

        if not _routed and decision is None:
            router_started = time.perf_counter()
            decision = await self._aroute(question, history, topic=topic)
            if metrics is not None:
                metrics.router_ms += elapsed_ms(router_started)
        if decision is not None and decision.intent == "greeting" and len(question.split()) <= ROUTER_GREETING_MAX_WORDS and not is_reply_to_ignis_question(question, history):
            return CASUAL_CONTEXT, [], self._carry_topic(topic)

        documents, resolved_topic = await self._aretrieve(question, is_panel, history, topic, decision, metrics=metrics)
        if not documents:
            return None, [], resolved_topic
        context_text, source_docs = self._format_context_and_sources(documents)
        if metrics is not None:
            metrics.context_tokens = estimate_tokens(context_text)
        return context_text, source_docs, resolved_topic

    def _rag_chain(self, llm: Optional[ChatOpenAI] = None):
        return self.prompt | (llm or self.llm) | self.output_parser

    def _next_candidate(self, index: int) -> Optional[LlmCandidate]:
        return self.llm_chain[index + 1] if index + 1 < len(self.llm_chain) else None

    def _log_rate_limited(
        self,
        candidate: LlmCandidate,
        error: BaseException,
        index: int,
        events_out: Optional[List[IgnisModelFallbackEvent]] = None,
    ) -> IgnisModelFallbackEvent:
        tracker = self._active_quota_tracker
        reason, retry_after = tracker.record_rate_limit(candidate.label, error)
        next_candidate = self._next_candidate(index)
        event = tracker.build_fallback_event(
            exhausted_label=candidate.label,
            exhausted_index=index,
            next_label=next_candidate.label if next_candidate is not None else None,
            total_chain=len(self.llm_chain),
            reason=reason,
            retry_after=retry_after,
        )
        logger.warning("%s", event.summary)
        if events_out is not None:
            events_out.append(event)
        return event

    def _finalize_candidate_completion(
        self,
        candidate: LlmCandidate,
        index: int,
        input_tokens: int,
        output_text: str,
        events_out: Optional[List[IgnisModelFallbackEvent]],
    ) -> None:
        tracker = self._active_quota_tracker
        tracker.record_completion(candidate.label, input_tokens + estimate_tokens(output_text))
        if events_out:
            refreshed = tracker.refresh_event_after_activation(
                events_out[-1],
                activated_label=candidate.label,
                activated_index=index,
                total_chain=len(self.llm_chain),
            )
            events_out[-1] = refreshed
            logger.info(
                "Contingência %s (%d/%d) assumiu a geração com sucesso | %s",
                candidate.label,
                index + 1,
                len(self.llm_chain),
                refreshed.activated_quota,
            )

    @staticmethod
    def _generation_error(
        error: BaseException,
        fallback_events: Optional[List[IgnisModelFallbackEvent]] = None,
    ) -> RuntimeError:
        logger.error("Erro durante a geração com LLM no LangChain: %s", error, exc_info=error)
        wrapped = RuntimeError(f"Erro no processamento da IA: {error}")
        if fallback_events:
            setattr(wrapped, "fallback_events", list(fallback_events))
        return wrapped

    @staticmethod
    def _chain_input(
        context_text: str,
        question: str,
        history: Optional[List[ChatTurn]],
        user_name: Optional[str] = None,
        decision: Optional[RouteDecision] = None,
    ) -> dict:
        depth = resolve_response_depth(question, context_text, history, decision)
        return {
            "context": context_text,
            "history": format_history(history),
            "question": question,
            "traveler": format_traveler(user_name),
            "depth_directive": DEPTH_DIRECTIVES[depth],
        }

    async def _agenerate(
        self,
        context_text: str,
        question: str,
        history: Optional[List[ChatTurn]],
        user_name: Optional[str] = None,
        fallback_events: Optional[List[IgnisModelFallbackEvent]] = None,
        decision: Optional[RouteDecision] = None,
    ) -> str:
        chain_input = self._chain_input(context_text, question, history, user_name, decision=decision)
        approx_input_tokens = estimate_tokens(context_text) + estimate_tokens(question) + estimate_tokens(chain_input["history"])
        recorded_events = fallback_events if fallback_events is not None else []
        quota_error: Optional[openai.RateLimitError] = None
        for index, candidate in enumerate(self.llm_chain):
            try:
                answer = await self._rag_chain(candidate.llm).ainvoke(chain_input)
                self._finalize_candidate_completion(candidate, index, approx_input_tokens, answer, recorded_events)
                return answer
            except openai.RateLimitError as error:
                quota_error = quota_error or error
                self._log_rate_limited(candidate, error, index, recorded_events)
            except Exception as error:
                if quota_error is None:
                    raise self._generation_error(error) from error
                logger.error("Contingência %s falhou: %s", candidate.label, error, exc_info=True)
        raise self._generation_error(quota_error, recorded_events) from quota_error

    def _build_response(
        self,
        raw_answer: str,
        source_docs: List[SourceDocument],
        topic: Optional[IgnisTopic] = None,
        fallback_events: Optional[List[IgnisModelFallbackEvent]] = None,
    ) -> AskIgnisResponse:
        clean_answer, primary_expression, segments = self._parse_expression_segments(raw_answer)
        return AskIgnisResponse(
            answer=clean_answer,
            expression=primary_expression,
            segments=segments,
            source_documents=source_docs,
            topic=topic or IgnisTopic(),
            fallback_events=list(fallback_events or []),
        )

    def _version_response(self) -> AskIgnisResponse:
        web_enabled = getattr(self, "enable_web_search", True) and getattr(self, "enable_duckduckgo", True)
        return build_version_response(
            version=IGNIS_VERSION,
            build=build_id(),
            llm_model=self.llm_chain_spec[0].label if self.llm_chain_spec else getattr(self, "model", None),
            embeddings_model=os.getenv("EMBEDDINGS_MODEL", LOCAL_EMBEDDING_MODEL),
            system_count=len(self._active_system_catalog.available_systems()),
            game_title_count=self._active_game_index.title_count,
            web_search_status=breaker.status_label("duckduckgo", web_enabled),
        )

    def _intercept_with_topic(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic],
        is_panel: bool = False,
        decision: Optional[RouteDecision] = None,
    ) -> Optional[AskIgnisResponse]:
        intercept = self._check_conversational_intercept(question, history, topic, is_panel=is_panel, decision=decision)
        if intercept is None:
            return None
        active_system, active_game, _ = self._resolve_active_topic(question, history, topic)
        if decision is not None and not active_system and not active_game:
            if decision.system and self._active_system_catalog.sources_for(decision.system):
                active_system = decision.system
            elif decision.game_title:
                active_game = self._active_game_index.resolve(decision.game_title, embeddings=self._maybe_embeddings) or decision.game_title
        return intercept.model_copy(update={"topic": self._topic_payload(active_system, active_game)})

    def _no_sources_response(self, question: str, history: Optional[List[ChatTurn]], topic: Optional[IgnisTopic] = None) -> AskIgnisResponse:
        catalog = self._active_system_catalog
        active_system, active_game, _ = self._resolve_active_topic(question, history, topic)
        topic = catalog.display_name(active_system) if active_system else active_game
        scope = f" de {topic}" if topic else ""
        paragraph1 = f"Ainda não encontrei esses pergaminhos{scope} na forja, viajante."
        systems = catalog.available_systems()
        paragraph2 = (
            (f"Tenho compêndios de {', '.join(systems)} e jogos de tabuleiro. " if systems else "")
            + "Quer reformular a dúvida ou consultar outro sistema?"
        )
        return AskIgnisResponse(
            answer=f"{paragraph1}\n\n{paragraph2}",
            expression="exhausted",
            segments=[
                SpeechSegment(expression="exhausted", text=paragraph1),
                SpeechSegment(expression="focused", text=paragraph2),
            ],
            source_documents=[],
            topic=self._topic_payload(active_system, active_game),
        )

    @staticmethod
    def _log_timing(
        user_id: Optional[str],
        started_at: float,
        retrieval_ms: int,
        generation_ms: int,
        sources: int,
        metrics: Optional[PipelineMetrics] = None,
    ) -> None:
        if metrics is None:
            logger.info(
                "Ignis respondeu | user_id: %s | retrieval: %d ms | geração: %d ms | total: %d ms | fontes: %d",
                user_id,
                retrieval_ms,
                generation_ms,
                elapsed_ms(started_at),
                sources,
            )
            return
        logger.info(
            "Ignis respondeu | user_id: %s | cache: %s | router: %d ms (bypass=%s) | embed: %d ms | "
            "vector: %d ms | lexical: %d ms | rerank: %d ms | parent: %d ms | external: %d ms | "
            "retrieval: %d ms | ttft: %d ms | geração: %d ms | total: %d ms | docs: %d->%d | ctx_tok: %d",
            user_id,
            metrics.cache_status,
            metrics.router_ms,
            metrics.router_bypassed,
            metrics.embed_ms,
            metrics.vector_ms,
            metrics.lexical_ms,
            metrics.rerank_ms,
            metrics.parent_ms,
            metrics.external_ms,
            retrieval_ms,
            metrics.ttft_ms,
            generation_ms,
            elapsed_ms(started_at),
            metrics.candidates_in,
            sources,
            metrics.context_tokens,
        )

    def _can_bypass_llm_router(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic],
        is_panel: bool,
    ) -> bool:
        if not getattr(self, "router_bypass_confident_local", True):
            return False
        if resolve_tabletop_tool_response(question) is not None:
            return True

        words = question.split()
        normalized = strip_accents(question.lower())
        colloquial = normalize_colloquial_pt(question)

        if len(words) <= FOLLOW_UP_MAX_WORDS:
            return False
        if is_reply_to_ignis_question(question, history):
            return False
        if COREFERENCE_PATTERN.search(normalized) or COREFERENCE_PATTERN.search(colloquial):
            return False
        if ANAPHORIC_TOPIC_PATTERN.search(normalized) or ANAPHORIC_TOPIC_PATTERN.search(colloquial):
            return False
        if TOPIC_CORRECTION_PATTERN.search(normalized) or TOPIC_CORRECTION_PATTERN.search(colloquial):
            return False
        if NEGATION_REPLY_PATTERN.search(normalized) or NEGATION_REPLY_PATTERN.search(colloquial):
            return False
        if CATEGORY_SWITCH_PATTERN.search(normalized) or CATEGORY_SWITCH_PATTERN.search(colloquial):
            return False

        emb = self._maybe_embeddings
        catalog = self._active_system_catalog
        direct_system = catalog.detect(question, embeddings=emb)
        direct_game = self._active_game_index.find_in_text(question, embeddings=emb)

        if is_panel and (is_version_question(normalized) or is_version_question(colloquial)) and direct_system is None and not direct_game:
            return True
        if extract_game_lookup_term(normalized) is not None:
            return True
        if not direct_game and direct_system is None and (
            SYSTEM_LIST_PATTERN.search(normalized)
            or SYSTEM_LIST_PATTERN.search(colloquial)
            or BOARDGAME_CAPABILITY_PATTERN.search(normalized)
            or BOARDGAME_CAPABILITY_PATTERN.search(colloquial)
        ):
            return True

        has_explicit_platform = bool(EXPLICIT_PLATFORM_PATTERN.search(normalized) or EXPLICIT_PLATFORM_PATTERN.search(colloquial))
        if has_explicit_platform and (PLATFORM_KEYWORD_PATTERN.search(normalized) or PLATFORM_KEYWORD_PATTERN.search(colloquial)):
            return True

        if direct_system and catalog.sources_for(direct_system) and not has_explicit_platform:
            return True
        if direct_game and self._active_game_index.filter_for(direct_game) is not None and not has_explicit_platform:
            return True
        return False

    def _compute_cache_context(
        self,
        question: str,
        client_source: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic],
        metrics: Optional[PipelineMetrics] = None,
        traveler: Optional[str] = None,
    ) -> Tuple[str, Optional[List[float]]]:
        active_system, active_game, _ = self._resolve_active_topic(question, history, topic)
        normalized = strip_accents(question.lower())
        is_followup = bool(
            history
            and (
                len(question.split()) <= FOLLOW_UP_MAX_WORDS
                or COREFERENCE_PATTERN.search(normalized) is not None
                or is_reply_to_ignis_question(question, history)
            )
        )
        context_turn = last_substantive_user_turn(history) if (is_followup and history) else None

        config_ver = compute_config_version(
            personality_prompt=getattr(self, "custom_prompt_template", IGNIS_PROMPT_TEMPLATE),
            temperature=self._resolved_temperature(),
            model=str(getattr(self, "model", "default")),
            enable_web_search=bool(getattr(self, "enable_web_search", True)),
        )
        knowledge_ver = f"ep{getattr(self, 'knowledge_epoch', 0)}:s{self._active_system_catalog.system_count}:g{self._active_game_index.title_count}"
        scope_key = build_cache_scope_key(
            client_source="panel" if is_panel_source(client_source) else "app",
            active_system=active_system,
            active_game=active_game,
            context_turn=context_turn,
            config_version=f"{config_ver}:{hashlib.sha256((traveler or '').encode('utf-8')).hexdigest()[:8]}",
            knowledge_version=knowledge_ver,
        )

        query_vec: Optional[List[float]] = None
        emb = self._maybe_embeddings
        if emb is not None:
            t0 = time.perf_counter()
            try:
                query_vec = emb.embed_query(normalize_colloquial_pt(question))
            except Exception:
                query_vec = None
            if metrics is not None:
                metrics.embed_ms += elapsed_ms(t0)

        return scope_key, query_vec

    async def _apre_route_and_intercept(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        topic: Optional[IgnisTopic],
        is_panel: bool,
        metrics: Optional[PipelineMetrics] = None,
    ) -> Tuple[Optional[AskIgnisResponse], Optional[RouteDecision], bool]:
        if is_pure_dice_notation(question):
            if metrics is not None:
                metrics.router_bypassed = True
            return self._intercept_with_topic(question, history, topic, is_panel=is_panel), None, False

        is_casual_fast = self._is_greeting_or_casual(question) and not is_reply_to_ignis_question(question, history)
        decision: Optional[RouteDecision] = None
        routed = False

        if is_casual_fast:
            if metrics is not None:
                metrics.router_bypassed = True
        elif getattr(self, "query_router", None) is not None:
            if self._can_bypass_llm_router(question, history, topic, is_panel):
                routed = True
                if metrics is not None:
                    metrics.router_bypassed = True
            else:
                router_started = time.perf_counter()
                decision = await self._aroute(question, history, topic=topic)
                routed = True
                if metrics is not None:
                    metrics.router_ms += elapsed_ms(router_started)

        if decision is not None and decision.intent == "greeting" and len(question.split()) <= ROUTER_GREETING_MAX_WORDS and not is_reply_to_ignis_question(question, history):
            return None, decision, routed

        intercept = self._intercept_with_topic(question, history, topic, is_panel=is_panel, decision=decision)
        return intercept, decision, routed

    async def aquery(
        self,
        question: str,
        user_id: Optional[str] = None,
        client_source: str = "app",
        history: Optional[List[ChatTurn]] = None,
        topic: Optional[IgnisTopic] = None,
        user_name: Optional[str] = None,
    ) -> AskIgnisResponse:
        self._ensure_provider()
        started_at = time.perf_counter()
        metrics = PipelineMetrics()
        traveler = clean_user_name(user_name)
        is_panel = is_panel_source(client_source)

        cache = getattr(self, "response_cache", None)
        cache_scope: Optional[str] = None
        cache_vec: Optional[List[float]] = None
        if cache is not None and not is_pure_dice_notation(question):
            cache_scope, cache_vec = self._compute_cache_context(
                question, client_source, history, topic, metrics=metrics, traveler=traveler
            )
            cached_reply, cache_status = cache.lookup(cache_scope, question, query_vector=cache_vec)
            metrics.cache_status = cache_status
            if cached_reply is not None:
                self._log_timing(user_id, started_at, 0, 0, len(cached_reply.source_documents), metrics=metrics)
                return personalize_response(cached_reply, traveler)

        intercept, decision, routed = await self._apre_route_and_intercept(
            question, history, topic, is_panel, metrics=metrics
        )
        if intercept is not None:
            self._log_timing(user_id, started_at, 0, 0, 0, metrics=metrics)
            return personalize_response(intercept, traveler)

        context_text, source_docs, resolved_topic = await self._abuild_context(
            question, user_id, client_source, history, topic, decision=decision, _routed=routed, metrics=metrics
        )
        retrieval_ms = elapsed_ms(started_at)
        if context_text is None:
            self._log_timing(user_id, started_at, retrieval_ms, 0, 0, metrics=metrics)
            return personalize_response(self._no_sources_response(question, history, topic), traveler)

        generation_started_at = time.perf_counter()
        fallback_events: List[IgnisModelFallbackEvent] = []
        raw_answer = await self._agenerate(
            context_text,
            question,
            history,
            traveler,
            fallback_events=fallback_events,
            decision=decision,
        )
        gen_ms = elapsed_ms(generation_started_at)
        metrics.ttft_ms = gen_ms
        base_response = self._build_response(raw_answer, source_docs, resolved_topic, fallback_events=fallback_events)
        if cache is not None and cache_scope is not None and context_text != CASUAL_CONTEXT:
            cache.store(cache_scope, question, base_response, query_vector=cache_vec)
        self._log_timing(user_id, started_at, retrieval_ms, gen_ms, len(source_docs), metrics=metrics)
        return personalize_response(base_response, traveler)

    async def astream(
        self,
        question: str,
        user_id: Optional[str] = None,
        client_source: str = "app",
        history: Optional[List[ChatTurn]] = None,
        topic: Optional[IgnisTopic] = None,
        user_name: Optional[str] = None,
    ) -> AsyncIterator[StreamEvent]:
        self._ensure_provider()
        started_at = time.perf_counter()
        metrics = PipelineMetrics()
        traveler = clean_user_name(user_name)
        is_panel = is_panel_source(client_source)

        cache = getattr(self, "response_cache", None)
        cache_scope: Optional[str] = None
        cache_vec: Optional[List[float]] = None
        if cache is not None and not is_pure_dice_notation(question):
            cache_scope, cache_vec = self._compute_cache_context(
                question, client_source, history, topic, metrics=metrics, traveler=traveler
            )
            cached_reply, cache_status = cache.lookup(cache_scope, question, query_vector=cache_vec)
            metrics.cache_status = cache_status
            if cached_reply is not None:
                personalized = personalize_response(cached_reply, traveler)
                metrics.ttft_ms = elapsed_ms(started_at)
                yield "sources", [source.model_dump() for source in personalized.source_documents]
                for seg in personalized.segments:
                    yield "expression", {"expression": seg.expression}
                    yield "delta", {"expression": seg.expression, "text": seg.text}
                self._log_timing(user_id, started_at, 0, 0, len(personalized.source_documents), metrics=metrics)
                yield "done", personalized.model_dump()
                return

        intercept, decision, routed = await self._apre_route_and_intercept(
            question, history, topic, is_panel, metrics=metrics
        )
        if intercept is not None:
            intercept = personalize_response(intercept, traveler)
            metrics.ttft_ms = elapsed_ms(started_at)
            yield "sources", []
            yield "expression", {"expression": intercept.expression}
            yield "delta", {"expression": intercept.expression, "text": intercept.answer}
            self._log_timing(user_id, started_at, 0, 0, 0, metrics=metrics)
            yield "done", intercept.model_dump()
            return

        context_text, source_docs, resolved_topic = await self._abuild_context(
            question, user_id, client_source, history, topic, decision=decision, _routed=routed, metrics=metrics
        )
        retrieval_ms = elapsed_ms(started_at)
        yield "sources", [source.model_dump() for source in source_docs]

        if context_text is None:
            response = personalize_response(self._no_sources_response(question, history, topic), traveler)
            metrics.ttft_ms = elapsed_ms(started_at)
            yield "expression", {"expression": response.expression}
            yield "delta", {"expression": response.expression, "text": response.answer}
            self._log_timing(user_id, started_at, retrieval_ms, 0, 0, metrics=metrics)
            yield "done", response.model_dump()
            return

        raw_chunks: List[str] = []
        fallback_events: List[IgnisModelFallbackEvent] = []
        chain_input = self._chain_input(context_text, question, history, traveler, decision=decision)
        approx_input_tokens = estimate_tokens(context_text) + estimate_tokens(question) + estimate_tokens(chain_input["history"])
        generation_started_at = time.perf_counter()
        first_token_seen = False

        async def capture_chunks() -> AsyncIterator[str]:
            nonlocal first_token_seen
            quota_error: Optional[openai.RateLimitError] = None
            for index, candidate in enumerate(self.llm_chain):
                try:
                    async for chunk in self._rag_chain(candidate.llm).astream(chain_input):
                        if not first_token_seen and chunk:
                            first_token_seen = True
                            metrics.ttft_ms = elapsed_ms(started_at)
                        raw_chunks.append(chunk)
                        yield chunk
                    self._finalize_candidate_completion(
                        candidate,
                        index,
                        approx_input_tokens,
                        "".join(raw_chunks),
                        fallback_events,
                    )
                    return
                except openai.RateLimitError as error:
                    if raw_chunks:
                        raise
                    quota_error = quota_error or error
                    self._log_rate_limited(candidate, error, index, fallback_events)
                except Exception as error:
                    if raw_chunks or quota_error is None:
                        raise
                    logger.error("Contingência %s falhou no streaming: %s", candidate.label, error, exc_info=True)
            raise self._generation_error(quota_error, fallback_events) from quota_error

        async for event in iter_expression_deltas(capture_chunks()):
            yield event

        gen_ms = elapsed_ms(generation_started_at)
        final_response = self._build_response("".join(raw_chunks), source_docs, resolved_topic, fallback_events=fallback_events)
        if cache is not None and cache_scope is not None and context_text != CASUAL_CONTEXT:
            cache.store(cache_scope, question, final_response, query_vector=cache_vec)
        self._log_timing(user_id, started_at, retrieval_ms, gen_ms, len(source_docs), metrics=metrics)
        yield "done", final_response.model_dump()


ForgeMasterAIService = IgnisAIService

_ai_service_instance: Optional[IgnisAIService] = None


def get_ai_service() -> IgnisAIService:
    global _ai_service_instance
    if _ai_service_instance is None:
        _ai_service_instance = IgnisAIService()
    return _ai_service_instance


def peek_ai_service() -> Optional[IgnisAIService]:
    return _ai_service_instance
