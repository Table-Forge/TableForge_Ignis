from dataclasses import dataclass
import os
from pathlib import Path


def _parse_csv(raw_value: str) -> list[str]:
    return [item.strip() for item in raw_value.split(",") if item.strip()]


def resolve_swagger_prefix(raw_prefix: str | None = None) -> str | None:
    value = (raw_prefix if raw_prefix is not None else os.getenv("SWAGGER_ROUTE_PREFIX", "swagger")).strip().strip("/")
    if not value or value.lower() in ("none", "false", "disabled"):
        return None
    if value.endswith("/index.html"):
        value = value[: -len("/index.html")].strip("/")
    return f"/{value}"


@dataclass(frozen=True)
class Settings:
    app_name: str
    log_level: str
    port: int
    host: str
    request_deadline_seconds: float
    startup_wait_seconds: float
    health_max_wait_seconds: float
    chroma_db_dir: Path
    chroma_bucket_mount: Path
    cors_allowed_origins: list[str]
    swagger_prefix: str | None
    ignis_api_key: str
    rate_limit_per_ip_minute: int
    rate_limit_per_user_minute: int


def get_settings() -> Settings:
    base_dir = Path(__file__).resolve().parent.parent.parent
    raw_origins = os.getenv("CORS_ALLOWED_ORIGINS", "*").strip()
    origins = _parse_csv(raw_origins) or ["*"]
    return Settings(
        app_name="TableForge_Ignis",
        log_level=os.getenv("LOG_LEVEL", "INFO").upper(),
        port=int(os.getenv("PORT", "8000")),
        host=os.getenv("HOST", "0.0.0.0"),
        request_deadline_seconds=float(os.getenv("REQUEST_DEADLINE_SECONDS", "45")),
        startup_wait_seconds=float(os.getenv("STARTUP_WAIT_SECONDS", "25")),
        health_max_wait_seconds=240.0,
        chroma_db_dir=Path(os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db"))),
        chroma_bucket_mount=Path(os.getenv("CHROMA_BUCKET_MOUNT", "/mnt/chroma_bucket")),
        cors_allowed_origins=origins,
        swagger_prefix=resolve_swagger_prefix(),
        ignis_api_key=os.getenv("IGNIS_API_KEY", "").strip(),
        rate_limit_per_ip_minute=int(os.getenv("RATE_LIMIT_PER_IP_MINUTE", "30")),
        rate_limit_per_user_minute=int(os.getenv("RATE_LIMIT_PER_USER_MINUTE", "15")),
    )
