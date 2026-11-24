import asyncio
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Iterable, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage

from models.schemas import ChatTurn

logger = logging.getLogger("ignis.query_router")

ROUTE_INTENTS = ("greeting", "platform", "rules", "character_creation", "other")
ROUTER_HISTORY_TURNS = 4
MAX_SEARCH_QUERY_LENGTH = 300

ROUTER_SYSTEM_PROMPT = """You classify messages sent to Ignis, the rules assistant of the TableForge tabletop app (RPG systems and board games).
Reply ONLY with a JSON object with exactly these keys:
{{"intent": "greeting" | "platform" | "rules" | "character_creation" | "other",
 "system": <one of the known RPG system keys> | null,
 "game_title": <board game title mentioned by the user> | null,
 "search_query": <self-contained search query>}}

Known RPG system keys: {systems}

Rules:
- "platform": how to use the TableForge app or web panel (campaigns, bookings, profile, settings, app theme/dark/light mode, language, dice appearance/skins, app experience settings like haptics/vibration, sound effects, floating Ignis button, forge visual effects, feedback).
- "rules": rules, mechanics, lore, spells, monsters, items or setup of an RPG system or board game.
- "character_creation": help to build a character or character sheet.
- "greeting": greetings, small talk, thanks, goodbyes.
- Fix typos in system and game names. Only use system keys from the list; otherwise null.
- "game_title" is only for board games, never for RPG systems.
- "search_query" must be written in the user's language, resolve pronouns and short follow-ups using the conversation, and include the system or game name when known."""


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    system: Optional[str]
    game_title: Optional[str]
    search_query: str


def format_router_history(history: Optional[List[ChatTurn]]) -> str:
    if not history:
        return "(none)"
    recent = history[-ROUTER_HISTORY_TURNS:]
    return "\n".join(f"{'User' if turn.role == 'user' else 'Ignis'}: {turn.text.strip()[:400]}" for turn in recent)


def parse_route_decision(raw: str, system_keys: Iterable[str]) -> Optional[RouteDecision]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        payload: Any = json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    intent = str(payload.get("intent") or "other").strip().lower()
    if intent not in ROUTE_INTENTS:
        intent = "other"
    allowed = set(system_keys)
    system = payload.get("system")
    system = str(system).strip().lower() if system else None
    if system not in allowed:
        system = None
    game_title = payload.get("game_title")
    game_title = str(game_title).strip()[:100] if game_title else None
    search_query = payload.get("search_query")
    search_query = re.sub(r"\s+", " ", str(search_query)).strip()[:MAX_SEARCH_QUERY_LENGTH] if search_query else ""
    return RouteDecision(intent=intent, system=system, game_title=game_title, search_query=search_query)


class QueryRouter:
    def __init__(self, llm: Any, timeout_seconds: float) -> None:
        self._llm = llm
        self._timeout_seconds = timeout_seconds

    async def aroute(self, question: str, history: Optional[List[ChatTurn]], system_keys: List[str]) -> Optional[RouteDecision]:
        messages = [
            SystemMessage(content=ROUTER_SYSTEM_PROMPT.format(systems=", ".join(system_keys))),
            HumanMessage(content=f"Conversation:\n{format_router_history(history)}\n\nUser message:\n{question}"),
        ]
        try:
            response = await asyncio.wait_for(self._llm.ainvoke(messages), timeout=self._timeout_seconds)
        except Exception as error:
            logger.warning("Roteador de intenção indisponível; seguindo com as heurísticas locais: %s", error)
            return None
        content = response.content if isinstance(response.content, str) else str(response.content)
        decision = parse_route_decision(content, system_keys)
        if decision is None:
            logger.warning("Roteador de intenção devolveu uma resposta ilegível: %s", content[:200])
        return decision
