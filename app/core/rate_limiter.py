from collections import defaultdict, deque
import os
import time

from app.core.exceptions import RateLimitExceededError


class SlidingWindowRateLimiter:
    def __init__(self, window_seconds: float = 60.0) -> None:
        self._ip_hits: dict[str, deque[float]] = defaultdict(deque)
        self._user_hits: dict[str, deque[float]] = defaultdict(deque)
        self._window_seconds = window_seconds

    def _prune_and_check(
        self,
        bucket: deque[float],
        limit: int,
        now: float,
    ) -> int | None:
        cutoff = now - self._window_seconds
        while bucket and bucket[0] <= cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            retry_after = int(self._window_seconds - (now - bucket[0])) + 1
            return max(1, retry_after)
        bucket.append(now)
        return None

    def check(self, client_ip: str | None, user_id: str | None) -> None:
        now = time.monotonic()
        ip_limit = int(os.getenv("RATE_LIMIT_PER_IP_MINUTE", "30"))
        user_limit = int(os.getenv("RATE_LIMIT_PER_USER_MINUTE", "15"))

        if client_ip:
            ip_retry = self._prune_and_check(self._ip_hits[client_ip], ip_limit, now)
            if ip_retry is not None:
                raise RateLimitExceededError(
                    retry_after_seconds=ip_retry,
                    message="Requisições demais a partir deste endereço em pouco tempo. Aguarde antes de consultar a forja novamente.",
                )

        if user_id:
            user_retry = self._prune_and_check(self._user_hits[user_id], user_limit, now)
            if user_retry is not None:
                raise RateLimitExceededError(
                    retry_after_seconds=user_retry,
                    message="As chamas da forja precisam respirar. Aguarde alguns segundos antes de enviar uma nova pergunta.",
                )
