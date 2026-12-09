from dataclasses import dataclass, field
import html
import os
import re
from typing import Dict, Iterable, List, Optional, Tuple
import unicodedata
import xml.etree.ElementTree as ET

import httpx
from langchain_core.documents import Document

BGG_BASE_URL = "https://boardgamegeek.com/xmlapi2"
DEFAULT_BGG_USER_AGENT = "TableForge-Ignis/1.1 (+https://tableforge.com.br)"

BGG_QUERY_STOP_WORDS = {
    "como", "funciona", "funcionam", "qual", "quais", "quantos", "quantas", "regra", "regras",
    "manual", "jogo", "jogos", "tabuleiro", "boardgame", "board", "game", "games", "jogar",
    "joga", "jogamos", "partida", "tempo", "duracao", "jogadores", "idade", "peso",
    "complexidade", "dificuldade", "minimo", "maximo", "para", "sobre", "no", "na", "do",
    "da", "de", "em", "um", "uma", "os", "as", "que", "se", "por", "favor", "explica",
    "explique", "fala", "fale", "me", "diz", "diga", "pode", "cabem", "cabe", "leva", "dura",
}

HTML_TAG_PATTERN = re.compile(r"<[^>]+>")
BBCODE_TAG_PATTERN = re.compile(r"\[/?[a-zA-Z0-9=_\"'\s]+\]")


@dataclass(frozen=True)
class BggItemDetails:
    item_id: str
    item_type: str
    primary_name: str
    alternate_names: List[str] = field(default_factory=list)
    year_published: Optional[int] = None
    min_players: Optional[int] = None
    max_players: Optional[int] = None
    playing_time: Optional[int] = None
    min_play_time: Optional[int] = None
    max_play_time: Optional[int] = None
    min_age: Optional[int] = None
    average_weight: Optional[float] = None
    average_rating: Optional[float] = None
    categories: List[str] = field(default_factory=list)
    mechanics: List[str] = field(default_factory=list)
    description: str = ""


def _strip_accents(text: str) -> str:
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def _normalize_token_text(text: str) -> str:
    ascii_text = _strip_accents(text).lower()
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", ascii_text)).strip()


def clean_bgg_text(raw: str) -> str:
    if not raw:
        return ""
    unescaped = html.unescape(html.unescape(raw))
    unescaped = re.sub(r"<br\s*/?>", "\n", unescaped, flags=re.IGNORECASE)
    unescaped = HTML_TAG_PATTERN.sub(" ", unescaped)
    unescaped = BBCODE_TAG_PATTERN.sub(" ", unescaped)
    unescaped = re.sub(r"[ \t]+", " ", unescaped)
    unescaped = re.sub(r"\n{3,}", "\n\n", unescaped)
    return unescaped.strip()


def bgg_headers() -> Dict[str, str]:
    headers = {
        "User-Agent": os.getenv("BGG_USER_AGENT", DEFAULT_BGG_USER_AGENT).strip() or DEFAULT_BGG_USER_AGENT,
        "Accept": "application/xml, text/xml, */*",
    }
    token = os.getenv("BGG_API_TOKEN", "").strip()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def bgg_base_url() -> str:
    return (os.getenv("BGG_API_BASE_URL", BGG_BASE_URL).strip() or BGG_BASE_URL).rstrip("/")


def extract_bgg_search_term(question: str, game_title: Optional[str] = None) -> str:
    if game_title and game_title.strip():
        return game_title.strip()
    normalized = _normalize_token_text(question)
    tokens = [tok for tok in normalized.split() if tok not in BGG_QUERY_STOP_WORDS and len(tok) >= 2]
    if not tokens:
        return question.strip()[:80]
    return " ".join(tokens[:6])


def _int_attr(element: Optional[ET.Element], attr: str = "value") -> Optional[int]:
    if element is None:
        return None
    raw = (element.attrib.get(attr) or "").strip()
    try:
        value = int(raw)
        return value if value > 0 else None
    except ValueError:
        return None


def _float_attr(element: Optional[ET.Element], attr: str = "value") -> Optional[float]:
    if element is None:
        return None
    raw = (element.attrib.get(attr) or "").strip()
    try:
        value = float(raw)
        return value if value > 0 else None
    except ValueError:
        return None


def parse_bgg_search_xml(xml_text: str, target_query: str = "", query: str = "") -> List[Tuple[str, str, str]]:
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    target_norm = _normalize_token_text(target_query or query)
    scored: List[Tuple[int, int, str, str, str]] = []

    for index, item in enumerate(root.findall("item")):
        item_id = (item.attrib.get("id") or "").strip()
        item_type = (item.attrib.get("type") or "boardgame").strip()
        name_el = item.find("name")
        name_val = (name_el.attrib.get("value") if name_el is not None else "") or ""
        name_val = name_val.strip()
        if not item_id or not name_val:
            continue
        name_norm = _normalize_token_text(name_val)
        if target_norm and name_norm == target_norm:
            rank = 0
        elif target_norm and name_norm.startswith(target_norm):
            rank = 1
        elif target_norm and target_norm in name_norm:
            rank = 2
        else:
            rank = 3
        type_rank = 0 if item_type == "boardgame" else (1 if item_type == "rpgitem" else 2)
        scored.append((rank, type_rank * 1000 + index, item_id, item_type, name_val))

    scored.sort(key=lambda entry: (entry[0], entry[1]))
    return [(item_id, item_type, name_val) for _, _, item_id, item_type, name_val in scored]


def parse_bgg_thing_xml(xml_text: str) -> List[BggItemDetails]:
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    items: List[BggItemDetails] = []
    for item_el in root.findall("item"):
        item_id = (item_el.attrib.get("id") or "").strip()
        item_type = (item_el.attrib.get("type") or "boardgame").strip()
        if not item_id:
            continue

        primary_name = ""
        alternate_names: List[str] = []
        for name_el in item_el.findall("name"):
            val = (name_el.attrib.get("value") or "").strip()
            if not val:
                continue
            if name_el.attrib.get("type") == "primary" and not primary_name:
                primary_name = val
            elif val not in alternate_names and val != primary_name:
                alternate_names.append(val)

        if not primary_name and alternate_names:
            primary_name = alternate_names.pop(0)
        if not primary_name:
            continue

        categories: List[str] = []
        mechanics: List[str] = []
        for link_el in item_el.findall("link"):
            link_type = (link_el.attrib.get("type") or "").strip().lower()
            link_val = (link_el.attrib.get("value") or "").strip()
            if not link_val:
                continue
            if "category" in link_type and link_val not in categories:
                categories.append(link_val)
            elif "mechanic" in link_type and link_val not in mechanics:
                mechanics.append(link_val)

        ratings_el = item_el.find("statistics/ratings")
        avg_weight = _float_attr(ratings_el.find("averageweight") if ratings_el is not None else None)
        avg_rating = _float_attr(ratings_el.find("average") if ratings_el is not None else None)
        desc_el = item_el.find("description")
        description = clean_bgg_text(desc_el.text or "") if desc_el is not None else ""

        items.append(
            BggItemDetails(
                item_id=item_id,
                item_type=item_type,
                primary_name=primary_name,
                alternate_names=alternate_names,
                year_published=_int_attr(item_el.find("yearpublished")),
                min_players=_int_attr(item_el.find("minplayers")),
                max_players=_int_attr(item_el.find("maxplayers")),
                playing_time=_int_attr(item_el.find("playingtime")),
                min_play_time=_int_attr(item_el.find("minplaytime")),
                max_play_time=_int_attr(item_el.find("maxplaytime")),
                min_age=_int_attr(item_el.find("minage")),
                average_weight=avg_weight,
                average_rating=avg_rating,
                categories=categories,
                mechanics=mechanics,
                description=description,
            )
        )
    return items


def _item_route(item_type: str) -> str:
    if item_type == "rpgitem":
        return "rpgitem"
    if item_type == "boardgameexpansion":
        return "boardgameexpansion"
    return "boardgame"


def format_bgg_item_document(item: BggItemDetails) -> Document:
    lines = [f"[Fonte Oficial BoardGameGeek (BGG) - Ficha Técnica: {item.primary_name}]"]
    if item.alternate_names:
        lines.append(f"Títulos alternativos / traduções: {', '.join(item.alternate_names[:10])}")
    specs: List[str] = []
    if item.min_players and item.max_players:
        players_label = (
            f"{item.min_players} jogadores"
            if item.min_players == item.max_players
            else f"{item.min_players} a {item.max_players} jogadores"
        )
        specs.append(f"Jogadores: {players_label}")
    elif item.min_players:
        specs.append(f"Jogadores: a partir de {item.min_players}")

    if item.min_play_time and item.max_play_time and item.min_play_time != item.max_play_time:
        specs.append(f"Tempo de partida: {item.min_play_time} a {item.max_play_time} min")
    elif item.playing_time:
        specs.append(f"Tempo de partida: {item.playing_time} min")

    if item.min_age:
        specs.append(f"Idade mínima recomendada: {item.min_age}+ anos")
    if item.average_weight is not None:
        specs.append(f"Peso / Complexidade (BGG): {item.average_weight:.2f} / 5.00")
    if item.average_rating is not None:
        specs.append(f"Nota média (BGG): {item.average_rating:.2f} / 10")
    if item.year_published:
        specs.append(f"Ano de lançamento: {item.year_published}")

    if specs:
        lines.append(" | ".join(specs))
    if item.categories:
        lines.append(f"Categorias: {', '.join(item.categories[:8])}")
    if item.mechanics:
        lines.append(f"Mecânicas: {', '.join(item.mechanics[:10])}")
    if item.description:
        lines.append(f"Descrição e visão geral:\n{item.description[:1400]}")

    url = f"https://boardgamegeek.com/{_item_route(item.item_type)}/{item.item_id}"
    return Document(
        page_content="\n".join(lines),
        metadata={
            "source": url,
            "book_title": f"{item.primary_name} (BGG)",
            "bgg_id": item.item_id,
            "alternate_names": item.alternate_names,
            "page": None,
        },
    )


def parse_bgg_forumlist_xml(xml_text: str) -> Optional[str]:
    if not xml_text or not xml_text.strip():
        return None
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return None
    for forum in root.findall("forum"):
        title = (forum.attrib.get("title") or "").strip().lower()
        forum_id = (forum.attrib.get("id") or "").strip()
        if forum_id and ("rules" in title or "regras" in title):
            return forum_id
    return None


def parse_bgg_forum_threads_xml(xml_text: str, question: str, limit: int = 2) -> List[Tuple[str, str]]:
    if not xml_text or not xml_text.strip():
        return []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return []

    query_tokens = {
        tok
        for tok in _normalize_token_text(question).split()
        if len(tok) >= 3 and tok not in BGG_QUERY_STOP_WORDS
    }
    scored: List[Tuple[int, int, str, str]] = []
    threads_container = root.find("threads")
    thread_elements = threads_container.findall("thread") if threads_container is not None else root.findall(".//thread")

    for idx, thread_el in enumerate(thread_elements):
        thread_id = (thread_el.attrib.get("id") or "").strip()
        subject = (thread_el.attrib.get("subject") or "").strip()
        num_articles = _int_attr(thread_el, "numarticles") or 1
        if not thread_id or not subject or num_articles < 2:
            continue
        subject_tokens = set(_normalize_token_text(subject).split())
        overlap = len(query_tokens & subject_tokens) if query_tokens else 0
        if query_tokens and overlap == 0 and idx >= 5:
            continue
        scored.append((overlap, num_articles, thread_id, subject))

    scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
    return [(thread_id, subject) for _, _, thread_id, subject in scored[:limit]]


def parse_bgg_thread_xml(xml_text: str, max_articles: int = 4) -> Tuple[str, List[str]]:
    if not xml_text or not xml_text.strip():
        return "", []
    try:
        root = ET.fromstring(xml_text)
    except ET.ParseError:
        return "", []

    subject = clean_bgg_text(root.findtext("subject") or "")
    posts: List[str] = []
    for article_el in root.findall(".//article")[:max_articles]:
        username = (article_el.attrib.get("username") or "usuário").strip()
        body = clean_bgg_text(article_el.findtext("body") or "")
        if len(body) >= 15:
            posts.append(f"- {username}: {body[:500]}")
    return subject, posts


async def fetch_bgg_item_details(
    client: httpx.AsyncClient,
    search_term: str,
) -> Optional[BggItemDetails]:
    base = bgg_base_url()
    headers = bgg_headers()
    search_resp = await client.get(
        f"{base}/search",
        params={"query": search_term, "type": "boardgame,boardgameexpansion,rpgitem"},
        headers=headers,
    )
    search_resp.raise_for_status()
    candidates = parse_bgg_search_xml(search_resp.text, target_query=search_term)
    if not candidates:
        return None

    top_ids = ",".join(item_id for item_id, _, _ in candidates[:3])
    thing_resp = await client.get(
        f"{base}/thing",
        params={"id": top_ids, "stats": 1},
        headers=headers,
    )
    thing_resp.raise_for_status()
    items = parse_bgg_thing_xml(thing_resp.text)
    if not items:
        return None

    target_norm = _normalize_token_text(search_term)
    for item in items:
        all_names = [item.primary_name, *item.alternate_names]
        if any(_normalize_token_text(name) == target_norm for name in all_names):
            return item
    return items[0]


async def fetch_bgg_rules_forum_docs(
    client: httpx.AsyncClient,
    item: BggItemDetails,
    question: str,
) -> List[Document]:
    if item.item_type == "rpgitem":
        return []
    base = bgg_base_url()
    headers = bgg_headers()
    forumlist_resp = await client.get(
        f"{base}/forumlist",
        params={"type": "thing", "id": item.item_id},
        headers=headers,
    )
    if forumlist_resp.status_code != 200:
        return []
    forum_id = parse_bgg_forumlist_xml(forumlist_resp.text)
    if not forum_id:
        return []

    forum_resp = await client.get(
        f"{base}/forum",
        params={"id": forum_id},
        headers=headers,
    )
    if forum_resp.status_code != 200:
        return []
    threads = parse_bgg_forum_threads_xml(forum_resp.text, question=question, limit=2)
    docs: List[Document] = []
    for thread_id, fallback_subject in threads:
        thread_resp = await client.get(
            f"{base}/thread",
            params={"id": thread_id, "count": 4},
            headers=headers,
        )
        if thread_resp.status_code != 200:
            continue
        subject, posts = parse_bgg_thread_xml(thread_resp.text, max_articles=4)
        if not posts:
            continue
        topic_title = subject or fallback_subject
        thread_url = f"https://boardgamegeek.com/thread/{thread_id}"
        docs.append(
            Document(
                page_content=(
                    f"[Fórum Oficial de Regras BGG ({item.primary_name}) - Tópico: {topic_title}]\n"
                    + "\n".join(posts)
                ),
                metadata={
                    "source": thread_url,
                    "book_title": f"{item.primary_name} - Fórum de Regras BGG",
                    "page": None,
                },
            )
        )
    return docs


async def search_bgg(
    question: str,
    timeout_seconds: float,
    game_title: Optional[str] = None,
    include_rules_forum: bool = True,
) -> List[Document]:
    search_term = extract_bgg_search_term(question, game_title=game_title)
    if len(search_term) < 2:
        return []
    async with httpx.AsyncClient(timeout=timeout_seconds, follow_redirects=True) as client:
        item = await fetch_bgg_item_details(client, search_term)
        if item is None:
            return []
        docs: List[Document] = [format_bgg_item_document(item)]
        if include_rules_forum:
            try:
                forum_docs = await fetch_bgg_rules_forum_docs(client, item, question)
                docs.extend(forum_docs)
            except Exception:
                pass
        return docs
