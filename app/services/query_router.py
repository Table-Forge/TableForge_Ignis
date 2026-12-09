import asyncio
from dataclasses import dataclass
import json
import logging
import re
from typing import Any, Dict, Iterable, List, Optional

from langchain_core.messages import HumanMessage, SystemMessage
import openai

from app.schemas import ChatTurn, IgnisTopic
from app.clients.quota_tracker import estimate_tokens

logger = logging.getLogger("ignis.query_router")

ROUTE_INTENTS = (
    "greeting",
    "platform",
    "rules",
    "character_creation",
    "system_list",
    "boardgame_capability",
    "game_lookup",
    "negation",
    "ambiguous_mechanic",
    "tool_dice",
    "tool_coin",
    "tool_turn_order",
    "tool_pick_option",
    "tool_name",
    "version",
    "other",
)
RESPONSE_DEPTHS = ("casual", "concise", "detailed", "hands_on")
ROUTER_HISTORY_TURNS = 4
MAX_SEARCH_QUERY_LENGTH = 300

ROUTER_SYSTEM_PROMPT = """You are the NLU interpreter for Ignis, the tabletop RPG and board game assistant of TableForge.
Interpret the user's meaning even when the message has bad grammar, typos, phonetic spelling, slang, abbreviations, or scrambled word order.
Reply ONLY with a JSON object containing these keys:
{{"intent": "greeting" | "platform" | "rules" | "character_creation" | "system_list" | "boardgame_capability" | "game_lookup" | "negation" | "ambiguous_mechanic" | "tool_dice" | "tool_coin" | "tool_turn_order" | "tool_pick_option" | "tool_name" | "version" | "other",
 "depth": "casual" | "concise" | "detailed" | "hands_on",
 "system": <one of the known RPG system keys> | null,
 "negated_system": <one of the known RPG system keys rejected by user> | null,
 "game_title": <corrected board game title> | null,
 "lookup_term": <franchise or theme searched in board game catalog> | null,
 "mechanic_topic": <short Portuguese label like "combate", "magias", "teste de morte", "descanso", "iniciativa", "cálculo de dano", "pontuação e vitória", "ações no turno", "progressão de nível", "classes e raças"> | null,
 "tool_args": {{"sides": int, "count": int, "modifier": int, "mode": "advantage"|"disadvantage"|"keep_highest"|"keep_lowest"|"attributes"|null, "category": str|null, "gender": "male"|"female"|null, "items": [str]}} | null,
 "search_query": <clean, grammatically correct, self-contained search query in the user's language>}}

Known RPG system keys: {systems}

Rules:
- "depth":
  - "casual": greetings, small talk, thanks, goodbyes.
  - "concise": narrow/specific point questions (single spell/item damage/cost, player count, where a single button/setting is in the app).
  - "detailed": broad how-to, full mechanic workflows (combat, spellcasting, character creation steps), game overviews, edition comparisons, or multi-step platform tutorials.
  - "hands_on": user asks Ignis to actively build, generate, choose, or assemble something ready-to-use for them (e.g. "monta um personagem pra mim", "cria um aleatório pra eu usar", "faz uma ficha pronta", "cria um encontro/NPC").
- "platform": how to use the TableForge mobile app or web panel (menus, creating campaigns/tables in the app, bookings, profile, theme/dark mode, dice 3D skins, sound/haptics/vibration settings, feedback). Never classify RPG adventure lore (e.g. Curse of Strahd) as "platform".
- "rules": rules, mechanics, lore, spells, monsters, adventures, items or setup of an RPG system or board game.
- "character_creation": asking help to build a character/sheet when NO RPG system is specified and NOT asking about the app UI. If an RPG system is named (even misspelled), use "rules" and set "system".
- "ambiguous_mechanic": asking how a game mechanic works when NO RPG system or board game is active or mentioned. Fill "mechanic_topic".
- "system_list": asking which RPG systems Ignis knows.
- "boardgame_capability": asking generally if Ignis knows board games.
- "game_lookup": asking which board games of a franchise/theme Ignis has (fill "lookup_term").
- "negation": user rejects the current RPG system or says they meant a board game instead without naming the new one (fill "negated_system").
- "tool_dice" / "tool_coin" / "tool_turn_order" / "tool_pick_option" / "tool_name": user asks Ignis to roll dice, flip a coin, shuffle turn order, pick one option among items, or generate a character/tavern/place name (fill "tool_args").
- "greeting": greetings, small talk, thanks, goodbyes.
- Fix typos and phonetic spellings in system and board game names. Only use system keys from the list; otherwise null.
- "game_title" is only for board games, never for RPG systems.
- "search_query" must resolve pronouns/follow-ups from conversation/active topic, fix typos, and include the canonical system or game name when known."""


@dataclass(frozen=True)
class RouteDecision:
    intent: str
    system: Optional[str]
    game_title: Optional[str]
    search_query: str
    negated_system: Optional[str] = None
    lookup_term: Optional[str] = None
    mechanic_topic: Optional[str] = None
    tool_args: Optional[Dict[str, Any]] = None
    depth: Optional[str] = None


def format_router_history(history: Optional[List[ChatTurn]], topic: Optional[IgnisTopic] = None) -> str:
    lines: List[str] = []
    if topic and (topic.system_name or topic.system or topic.game_title):
        active_label = topic.game_title or topic.system_name or topic.system
        lines.append(f"[Active topic: {active_label}]")
    if history:
        recent = history[-ROUTER_HISTORY_TURNS:]
        lines.extend(f"{'User' if turn.role == 'user' else 'Ignis'}: {turn.text.strip()[:400]}" for turn in recent)
    return "\n".join(lines) if lines else "(none)"


def _clean_optional_system(raw_val: Any, allowed: set) -> Optional[str]:
    if not raw_val:
        return None
    cleaned = str(raw_val).strip().lower()
    return cleaned if cleaned in allowed else None


def _clean_optional_str(raw_val: Any, max_len: int = 100) -> Optional[str]:
    if not raw_val:
        return None
    cleaned = re.sub(r"\s+", " ", str(raw_val)).strip()[:max_len]
    return cleaned or None


def parse_route_decision(raw: str, system_keys: Iterable[str]) -> Optional[RouteDecision]:
    text = raw.strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1:
        return None
    try:
        payload: Any = json.loads(text[start : end + 1])
    except json.JSONDecodeError:
        return None
    if not isinstance(payload, dict):
        return None
    intent = str(payload.get("intent") or "other").strip().lower()
    if intent not in ROUTE_INTENTS:
        intent = "other"
    allowed = set(system_keys)
    system = _clean_optional_system(payload.get("system"), allowed)
    negated_system = _clean_optional_system(payload.get("negated_system"), allowed)
    game_title = _clean_optional_str(payload.get("game_title"), 100)
    lookup_term = _clean_optional_str(payload.get("lookup_term"), 60)
    mechanic_topic = _clean_optional_str(payload.get("mechanic_topic"), 60)
    raw_tool_args = payload.get("tool_args")
    tool_args = raw_tool_args if isinstance(raw_tool_args, dict) and raw_tool_args else None
    raw_depth = str(payload.get("depth") or "").strip().lower()
    depth = raw_depth if raw_depth in RESPONSE_DEPTHS else None
    search_query = _clean_optional_str(payload.get("search_query"), MAX_SEARCH_QUERY_LENGTH) or ""
    return RouteDecision(
        intent=intent,
        system=system,
        game_title=game_title,
        search_query=search_query,
        negated_system=negated_system,
        lookup_term=lookup_term,
        mechanic_topic=mechanic_topic,
        tool_args=tool_args,
        depth=depth,
    )


class QueryRouter:
    def __init__(
        self,
        llm: Any,
        timeout_seconds: float,
        quota_tracker: Optional[Any] = None,
        model_label: str = "router",
    ) -> None:
        self._llm = llm
        self._timeout_seconds = timeout_seconds
        self._quota_tracker = quota_tracker
        self._model_label = model_label

    async def aroute(
        self,
        question: str,
        history: Optional[List[ChatTurn]],
        system_keys: List[str],
        topic: Optional[IgnisTopic] = None,
    ) -> Optional[RouteDecision]:
        prompt_text = ROUTER_SYSTEM_PROMPT.format(systems=", ".join(system_keys))
        human_text = f"Conversation:\n{format_router_history(history, topic)}\n\nUser message:\n{question}"
        messages = [
            SystemMessage(content=prompt_text),
            HumanMessage(content=human_text),
        ]
        try:
            response = await asyncio.wait_for(self._llm.ainvoke(messages), timeout=self._timeout_seconds)
        except openai.RateLimitError as error:
            if self._quota_tracker is not None:
                reason, retry_after = self._quota_tracker.record_rate_limit(self._model_label, error)
                usage = self._quota_tracker.describe_usage(self._model_label)
                retry_txt = f" | retry-after: {retry_after}" if retry_after else ""
                logger.warning(
                    "Limite de tokens/cota esgotado no roteador NLU (%s%s | uso: %s | motivo: %s); seguindo com o motor semântico local.",
                    self._model_label,
                    retry_txt,
                    usage,
                    reason,
                )
            else:
                logger.warning("Roteador NLU atingiu limite de cota (%s); seguindo com o motor semântico local: %s", self._model_label, error)
            return None
        except Exception as error:
            logger.warning("Roteador de intenção indisponível; seguindo com o motor semântico local: %s", error)
            return None
        content = response.content if isinstance(response.content, str) else str(response.content)
        if self._quota_tracker is not None:
            self._quota_tracker.record_completion(
                self._model_label,
                estimate_tokens(prompt_text) + estimate_tokens(human_text) + estimate_tokens(content),
            )
        decision = parse_route_decision(content, system_keys)
        if decision is None:
            logger.warning("Roteador de intenção devolveu uma resposta ilegível: %s", content[:200])
        return decision
