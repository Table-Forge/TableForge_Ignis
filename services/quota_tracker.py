from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
import re
import time
from typing import Any, Callable, Deque, Dict, List, Mapping, Optional, Tuple

import httpx

from models.schemas import IgnisModelFallbackEvent

RETRY_DELAY_REGEX = re.compile(r"(?:retry(?:\s+in|Delay['\"]?\s*[:=]\s*['\"]?)|aguarde\s+)(\d+(?:\.\d+)?s?)", re.IGNORECASE)
QUOTA_METRIC_REGEX = re.compile(
    r"(RequestsPerDay|TokensPerMinute|RequestsPerMinute|tokens_per_minute|requests_per_day|tokens|requests|quota)",
    re.IGNORECASE,
)


@dataclass
class ProviderHeaderQuota:
    remaining_tokens: Optional[str] = None
    limit_tokens: Optional[str] = None
    reset_tokens: Optional[str] = None
    remaining_requests: Optional[str] = None
    limit_requests: Optional[str] = None
    reset_requests: Optional[str] = None
    retry_after: Optional[str] = None
    updated_at_utc: Optional[str] = None

    def has_quota_headers(self) -> bool:
        return bool(
            self.remaining_tokens is not None
            or self.limit_tokens is not None
            or self.remaining_requests is not None
            or self.limit_requests is not None
        )


@dataclass
class ModelUsageState:
    day_utc: str = ""
    requests_today: int = 0
    tokens_today: int = 0
    rate_limits_today: int = 0
    recent_calls: Deque[Tuple[float, int]] = field(default_factory=deque)
    headers: ProviderHeaderQuota = field(default_factory=ProviderHeaderQuota)
    last_exhausted_reason: Optional[str] = None


def _current_utc_day() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%d")


def _current_utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    return max(1, (len(text) + 3) // 4)


def _header_value(headers: Mapping[str, Any], *names: str) -> Optional[str]:
    lowered = {str(k).lower(): str(v).strip() for k, v in headers.items() if v is not None}
    for name in names:
        val = lowered.get(name.lower())
        if val:
            return val
    return None


def extract_rate_limit_details(error: BaseException) -> Tuple[str, Optional[str], Optional[Mapping[str, Any]]]:
    raw_msg = str(error).strip()
    headers: Optional[Mapping[str, Any]] = None
    response = getattr(error, "response", None)
    if response is not None and getattr(response, "headers", None) is not None:
        headers = response.headers

    retry_after = _header_value(headers, "retry-after", "x-ratelimit-reset-tokens", "x-ratelimit-reset-requests") if headers else None
    if not retry_after:
        delay_match = RETRY_DELAY_REGEX.search(raw_msg)
        if delay_match:
            retry_after = delay_match.group(1)
            if not retry_after.endswith("s"):
                retry_after = f"{retry_after}s"

    metric_match = QUOTA_METRIC_REGEX.search(raw_msg)
    metric_hint = metric_match.group(1) if metric_match else "429 RateLimit"
    short_msg = re.sub(r"\s+", " ", raw_msg)[:160] if raw_msg else "cota/tokens esgotados"
    reason = f"{metric_hint}: {short_msg}" if metric_hint.lower() not in short_msg.lower() else short_msg
    return reason, retry_after, headers


class ModelQuotaTracker:
    def __init__(self) -> None:
        self._states: Dict[str, ModelUsageState] = {}

    def _state_for(self, label: str) -> ModelUsageState:
        today = _current_utc_day()
        state = self._states.get(label)
        if state is None:
            state = ModelUsageState(day_utc=today)
            self._states[label] = state
        elif state.day_utc != today:
            state.day_utc = today
            state.requests_today = 0
            state.tokens_today = 0
            state.rate_limits_today = 0
        self._prune_minute_window(state)
        return state

    @staticmethod
    def _prune_minute_window(state: ModelUsageState, now: Optional[float] = None) -> None:
        current = time.monotonic() if now is None else now
        cutoff = current - 60.0
        while state.recent_calls and state.recent_calls[0][0] <= cutoff:
            state.recent_calls.popleft()

    def update_from_headers(self, label: str, headers: Optional[Mapping[str, Any]]) -> None:
        if not headers:
            return
        state = self._state_for(label)
        rem_tok = _header_value(headers, "x-ratelimit-remaining-tokens")
        lim_tok = _header_value(headers, "x-ratelimit-limit-tokens")
        rst_tok = _header_value(headers, "x-ratelimit-reset-tokens")
        rem_req = _header_value(headers, "x-ratelimit-remaining-requests")
        lim_req = _header_value(headers, "x-ratelimit-limit-requests")
        rst_req = _header_value(headers, "x-ratelimit-reset-requests")
        retry = _header_value(headers, "retry-after")

        if any(v is not None for v in (rem_tok, lim_tok, rst_tok, rem_req, lim_req, rst_req, retry)):
            if rem_tok is not None:
                state.headers.remaining_tokens = rem_tok
            if lim_tok is not None:
                state.headers.limit_tokens = lim_tok
            if rst_tok is not None:
                state.headers.reset_tokens = rst_tok
            if rem_req is not None:
                state.headers.remaining_requests = rem_req
            if lim_req is not None:
                state.headers.limit_requests = lim_req
            if rst_req is not None:
                state.headers.reset_requests = rst_req
            if retry is not None:
                state.headers.retry_after = retry
            state.headers.updated_at_utc = _current_utc_iso()

    def build_httpx_client(self, label: str, timeout_seconds: float) -> httpx.AsyncClient:
        async def _on_response(response: httpx.Response) -> None:
            self.update_from_headers(label, response.headers)

        return httpx.AsyncClient(
            timeout=timeout_seconds,
            event_hooks={"response": [_on_response]},
        )

    def record_completion(self, label: str, tokens_used: int) -> None:
        state = self._state_for(label)
        now = time.monotonic()
        safe_tokens = max(1, int(tokens_used))
        state.requests_today += 1
        state.tokens_today += safe_tokens
        state.recent_calls.append((now, safe_tokens))
        self._prune_minute_window(state, now)

    def record_rate_limit(self, label: str, error: BaseException) -> Tuple[str, Optional[str]]:
        state = self._state_for(label)
        state.rate_limits_today += 1
        reason, retry_after, headers = extract_rate_limit_details(error)
        if headers is not None:
            self.update_from_headers(label, headers)
        state.last_exhausted_reason = reason
        return reason, retry_after

    def describe_usage(self, label: str) -> str:
        state = self._state_for(label)
        req_min = len(state.recent_calls)
        tok_min = sum(tok for _, tok in state.recent_calls)
        return (
            f"{req_min} req (~{tok_min} tok) no último min | "
            f"{state.requests_today} req (~{state.tokens_today} tok) hoje"
        )

    def describe_availability(self, label: str, next_index: int, total_chain: int) -> str:
        state = self._state_for(label)
        remaining_after = max(0, total_chain - (next_index + 1))
        parts: List[str] = []
        hdr = state.headers
        if hdr.has_quota_headers():
            quota_bits: List[str] = []
            if hdr.remaining_tokens is not None or hdr.limit_tokens is not None:
                tok_pair = f"{hdr.remaining_tokens or '?'}/{hdr.limit_tokens or '?'} tokens"
                if hdr.reset_tokens:
                    tok_pair += f" (reset {hdr.reset_tokens})"
                quota_bits.append(tok_pair)
            if hdr.remaining_requests is not None or hdr.limit_requests is not None:
                req_pair = f"{hdr.remaining_requests or '?'}/{hdr.limit_requests or '?'} req"
                if hdr.reset_requests:
                    req_pair += f" (reset {hdr.reset_requests})"
                quota_bits.append(req_pair)
            parts.append("saldo reportado pelo provedor: " + ", ".join(quota_bits))
        else:
            parts.append("saldo prévio não exposto via header pelo provedor")
        parts.append("consumo na instância: " + self.describe_usage(label))
        parts.append(f"cadeia {next_index + 1}/{total_chain} (mais {remaining_after} contingência(s) após este)")
        return " | ".join(parts)

    def build_fallback_event(
        self,
        exhausted_label: str,
        exhausted_index: int,
        next_label: Optional[str],
        total_chain: int,
        reason: str,
        retry_after: Optional[str],
    ) -> IgnisModelFallbackEvent:
        exhausted_usage = self.describe_usage(exhausted_label)
        remaining_models = max(0, total_chain - (exhausted_index + 1))
        retry_suffix = f" (retry-after: {retry_after})" if retry_after else ""
        if next_label is not None:
            next_index = exhausted_index + 1
            activated_quota = self.describe_availability(next_label, next_index, total_chain)
            chain_position = f"{exhausted_index + 1}/{total_chain} -> {next_index + 1}/{total_chain}"
            summary = (
                f"Limite de tokens/cota esgotado em {exhausted_label}{retry_suffix} "
                f"[uso: {exhausted_usage}]. "
                f"Trocando para {next_label} [{activated_quota}]."
            )
        else:
            activated_quota = None
            chain_position = f"{exhausted_index + 1}/{total_chain} (fim da cadeia)"
            summary = (
                f"Limite de tokens/cota esgotado em {exhausted_label}{retry_suffix} "
                f"[uso: {exhausted_usage}]. "
                f"Não há mais modelos disponíveis na cadeia (0 restantes de {total_chain})."
            )
        return IgnisModelFallbackEvent(
            exhausted_model=exhausted_label,
            activated_model=next_label,
            chain_position=chain_position,
            remaining_models_in_chain=remaining_models,
            exhausted_reason=reason,
            retry_after=retry_after,
            exhausted_usage=exhausted_usage,
            activated_quota=activated_quota,
            summary=summary,
        )

    def refresh_event_after_activation(
        self,
        event: IgnisModelFallbackEvent,
        activated_label: str,
        activated_index: int,
        total_chain: int,
    ) -> IgnisModelFallbackEvent:
        updated_quota = self.describe_availability(activated_label, activated_index, total_chain)
        retry_suffix = f" (retry-after: {event.retry_after})" if event.retry_after else ""
        updated_summary = (
            f"Limite de tokens/cota esgotado em {event.exhausted_model}{retry_suffix} "
            f"[uso: {event.exhausted_usage}]. "
            f"Ativado {activated_label} [{updated_quota}]."
        )
        return event.model_copy(
            update={
                "activated_quota": updated_quota,
                "summary": updated_summary,
            }
        )
