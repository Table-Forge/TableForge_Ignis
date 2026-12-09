import os

from app.core.exceptions import RateLimitExceededError
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.core.security import extract_client_ip
from app.main import app, create_app

__all__ = [
    "RateLimitExceededError",
    "SlidingWindowRateLimiter",
    "app",
    "create_app",
    "extract_client_ip",
]

if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    host = os.getenv("HOST", "0.0.0.0")
    uvicorn.run("app.main:app", host=host, port=port, reload=True)
