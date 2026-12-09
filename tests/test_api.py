import asyncio
import json
import os
from pathlib import Path
import time
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
import httpx
import openai
from starlette.requests import Request

from app.core import dependencies
from app.core.config import Settings, get_settings
from app.core.exceptions import RateLimitExceededError
from app.core.rate_limiter import SlidingWindowRateLimiter
from app.core.security import extract_client_ip
from app.main import create_app
from app.repositories.chroma_repository import ChromaVectorRepository
from app.schemas.chat import AskIgnisResponse, SpeechSegment
from app.services.chat_service import ChatService
from app.services.health_service import HealthService
from app.services.ai_service import NO_PROVIDER_MESSAGE, NoProviderConfiguredError
from app.services.version import IGNIS_VERSION

CANNED = "[focused-on-paper] Consultando o compêndio.\n\n[confident] A regra vale.\n\n[wink] Boa sorte!"


class FakeService:
    def __init__(self, delay=0.0, fail=None):
        self.delay = delay
        self.fail = fail
        self.chroma_dir = Path(".")
        self.vector_store = object()
        self.calls = []

    async def arefresh_config(self):
        return None

    def get_config(self):
        raise NotImplementedError

    def update_config(self, config):
        raise NotImplementedError

    async def aquery(self, **kwargs):
        self.calls.append(kwargs)
        await asyncio.sleep(self.delay)
        if self.fail:
            raise self.fail
        return AskIgnisResponse(
            answer="A regra vale.",
            expression="confident",
            segments=[SpeechSegment(expression="confident", text="A regra vale.")],
            source_documents=[],
        )

    async def astream(self, **kwargs):
        self.calls.append(kwargs)
        yield "sources", []
        if self.fail:
            raise self.fail
        for word in CANNED.split(" "):
            yield "delta", {"expression": "confident", "text": word + " "}
        yield "done", (await self.aquery(**kwargs)).model_dump()


def make_request(headers):
    scope = {
        "type": "http",
        "headers": [(key.lower().encode(), value.encode()) for key, value in headers.items()],
        "client": ("10.0.0.9", 1234),
        "method": "POST",
        "path": "/",
        "query_string": b"",
        "server": ("server", 80),
        "scheme": "http",
    }
    return Request(scope)


def rate_limit_error():
    return openai.RateLimitError(
        "quota",
        response=httpx.Response(429, request=httpx.Request("POST", "https://example")),
        body=None,
    )


def make_test_container(
    ready_event: asyncio.Event | None = None,
    startup_wait_seconds: float = 0.05,
    request_deadline_seconds: float = 45.0,
) -> dependencies.AppContainer:
    base = get_settings()
    settings = Settings(
        app_name=base.app_name,
        log_level=base.log_level,
        port=base.port,
        host=base.host,
        request_deadline_seconds=request_deadline_seconds,
        startup_wait_seconds=startup_wait_seconds,
        health_max_wait_seconds=base.health_max_wait_seconds,
        chroma_db_dir=base.chroma_db_dir,
        chroma_bucket_mount=base.chroma_bucket_mount,
        cors_allowed_origins=base.cors_allowed_origins,
        swagger_prefix=base.swagger_prefix,
        ignis_api_key=base.ignis_api_key,
        rate_limit_per_ip_minute=base.rate_limit_per_ip_minute,
        rate_limit_per_user_minute=base.rate_limit_per_user_minute,
    )
    return dependencies.AppContainer(
        settings=settings,
        ready_event=ready_event or asyncio.Event(),
        rate_limiter=SlidingWindowRateLimiter(),
        vector_repository=ChromaVectorRepository(chroma_dir=settings.chroma_db_dir),
    )


class ClientIpTests(unittest.TestCase):
    def test_forwarded_end_user_ip_wins(self):
        with patch.dict(os.environ, {"IGNIS_API_KEY": "secret"}):
            self.assertEqual(extract_client_ip(make_request({"X-Client-IP": "189.1.2.3", "X-Forwarded-For": "34.1.1.1"})), "189.1.2.3")
            self.assertIsNone(extract_client_ip(make_request({"X-Forwarded-For": "34.1.1.1"})))

    def test_without_api_key_falls_back_to_forwarded_for_and_socket(self):
        with patch.dict(os.environ, {"IGNIS_API_KEY": ""}):
            self.assertEqual(extract_client_ip(make_request({"X-Forwarded-For": "34.1.1.1, 10.0.0.1"})), "34.1.1.1")
            self.assertEqual(extract_client_ip(make_request({})), "10.0.0.9")


class RateLimiterTests(unittest.TestCase):
    def test_ip_window_is_skipped_when_ip_is_unknown(self):
        limiter = SlidingWindowRateLimiter()
        with patch.dict(os.environ, {"RATE_LIMIT_PER_IP_MINUTE": "2", "RATE_LIMIT_PER_USER_MINUTE": "100"}):
            for _ in range(10):
                limiter.check(None, "user-1")
            limiter.check("1.1.1.1", "user-2")
            limiter.check("1.1.1.1", "user-3")
            with self.assertRaises(RateLimitExceededError):
                limiter.check("1.1.1.1", "user-4")


class AskEndpointTests(unittest.TestCase):
    def client_for(self, service, deadline_seconds: float = 45.0):
        test_app = create_app()
        container = make_test_container(request_deadline_seconds=deadline_seconds)
        container.ready_event.set()
        test_app.dependency_overrides[dependencies.get_container] = lambda: container
        test_app.dependency_overrides[dependencies.get_ready_engine] = lambda: service
        test_app.dependency_overrides[dependencies.get_health_service] = lambda: HealthService(
            ready_event=container.ready_event,
            peek_engine=lambda: service,
            max_wait_seconds=container.settings.health_max_wait_seconds,
        )
        test_app.dependency_overrides[dependencies.get_chat_service] = lambda: ChatService(
            engine=service,
            request_deadline_seconds=deadline_seconds,
        )
        return TestClient(test_app)

    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)

    def test_ask_returns_answer_and_forwards_history(self):
        service = FakeService()
        client = self.client_for(service)
        response = client.post(
            "/ask-ignis",
            json={"question": "E na versão 2024?", "history": [{"role": "user", "text": "Teste contra a morte?"}, {"role": "ignis", "text": "Três sucessos."}]},
        )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["expression"], "confident")
        self.assertEqual([turn.role for turn in service.calls[0]["history"]], ["user", "ignis"])

    def test_history_keeps_only_the_most_recent_turns(self):
        service = FakeService()
        history = [{"role": "user", "text": f"pergunta {index}"} for index in range(10)]
        client = self.client_for(service)
        client.post("/ask-ignis", json={"question": "Como funciona?", "history": history})
        self.assertEqual([turn.text for turn in service.calls[0]["history"]], [f"pergunta {index}" for index in range(4, 10)])

    def test_deadline_returns_504(self):
        service = FakeService(delay=1.0)
        client = self.client_for(service, deadline_seconds=0.05)
        response = client.post("/ask-ignis", json={"question": "pergunta lenta"})
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["title"], "GatewayTimeout")

    def test_provider_rate_limit_returns_503(self):
        service = FakeService(fail=rate_limit_error())
        client = self.client_for(service)
        response = client.post("/ask-ignis", json={"question": "pergunta qualquer"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["title"], "ServiceUnavailable")

    def test_stream_emits_sources_deltas_and_done(self):
        service = FakeService()
        client = self.client_for(service)
        with client.stream("POST", "/ask-ignis/stream", json={"question": "Como funciona?"}) as response:
            self.assertEqual(response.status_code, 200)
            self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
            body = "".join(response.iter_text())
        events = [line.removeprefix("event: ") for line in body.splitlines() if line.startswith("event: ")]
        self.assertEqual(events[0], "sources")
        self.assertEqual(events[-1], "done")
        self.assertIn("delta", events)
        done_payload = json.loads([line for line in body.splitlines() if line.startswith("data: ")][-1].removeprefix("data: "))
        self.assertEqual(done_payload["expression"], "confident")

    def test_stream_reports_provider_rate_limit_as_error_event(self):
        service = FakeService(fail=rate_limit_error())
        client = self.client_for(service)
        with client.stream("POST", "/ask-ignis/stream", json={"question": "Como funciona?"}) as response:
            body = "".join(response.iter_text())
        self.assertIn("event: error", body)
        self.assertIn('"code": 503', body)

    def test_missing_provider_returns_503_with_setup_message(self):
        service = FakeService(fail=NoProviderConfiguredError(NO_PROVIDER_MESSAGE))
        client = self.client_for(service)
        response = client.post("/ask-ignis", json={"question": "pergunta qualquer"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["message"], NO_PROVIDER_MESSAGE)

    def test_providers_catalog_lists_gemini_and_groq(self):
        client = self.client_for(FakeService())
        response = client.get("/providers")
        self.assertEqual(response.status_code, 200)
        catalog = {entry["provider"]: entry for entry in response.json()}
        self.assertIn("gemini", catalog)
        self.assertIn("groq", catalog)
        self.assertIn("llama-3.3-70b-versatile", [model["id"] for model in catalog["groq"]["models"]])

    def test_health_reports_service_state(self):
        service = FakeService()
        client = self.client_for(service)
        response = client.get("/health")
        self.assertEqual(response.json()["status"], "healthy")
        self.assertTrue(response.json()["chroma_connected"])


class WarmUpTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)

    def _app_with_container(self, ready_event: asyncio.Event, startup_wait: float = 0.01, peek_service=None):
        test_app = create_app()
        container = make_test_container(ready_event=ready_event, startup_wait_seconds=startup_wait)
        test_app.dependency_overrides[dependencies.get_container] = lambda: container
        test_app.dependency_overrides[dependencies.get_health_service] = lambda: HealthService(
            ready_event=container.ready_event,
            peek_engine=peek_service or (lambda: None),
            max_wait_seconds=container.settings.health_max_wait_seconds,
        )
        return test_app

    def test_ask_answers_503_while_the_service_is_still_warming_up(self):
        ready_event = asyncio.Event()
        test_app = self._app_with_container(ready_event, startup_wait=0.01)
        with patch.object(dependencies, "peek_ai_service", return_value=None):
            response = TestClient(test_app).post("/ask-ignis", json={"question": "regras de combate"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("aquecendo", response.json()["message"])

    def test_health_reports_starting_until_the_service_exists(self):
        ready_event = asyncio.Event()
        test_app = self._app_with_container(ready_event)
        response = TestClient(test_app).get("/health")
        self.assertEqual(response.json()["status"], "starting")

    def test_health_wait_holds_the_request_while_still_warming_up(self):
        ready_event = asyncio.Event()
        test_app = self._app_with_container(ready_event)
        started = time.perf_counter()
        response = TestClient(test_app).get("/health", params={"wait": 0.3})
        self.assertGreaterEqual(time.perf_counter() - started, 0.3)
        self.assertEqual(response.json()["status"], "starting")

    def test_health_wait_returns_immediately_once_ready(self):
        ready_event = asyncio.Event()
        ready_event.set()
        service = FakeService()
        test_app = self._app_with_container(ready_event, peek_service=lambda: service)
        started = time.perf_counter()
        response = TestClient(test_app).get("/health", params={"wait": 5})
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(response.json()["status"], "healthy")

    def test_health_reports_failed_when_warm_up_ended_without_a_service(self):
        ready_event = asyncio.Event()
        ready_event.set()
        test_app = self._app_with_container(ready_event)
        response = TestClient(test_app).get("/health")
        self.assertEqual(response.json()["status"], "failed")

    def test_ask_proceeds_once_warm_up_finishes(self):
        service = FakeService()
        ready_event = asyncio.Event()
        ready_event.set()
        test_app = self._app_with_container(ready_event)
        with patch.object(dependencies, "peek_ai_service", return_value=None), patch.object(dependencies, "get_ai_service", return_value=service):
            response = TestClient(test_app).post("/ask-ignis", json={"question": "regras de combate"})
        self.assertEqual(response.status_code, 200)


class HealthVersionTests(unittest.TestCase):
    def _client_with_service(self):
        test_app = create_app()
        ready_event = asyncio.Event()
        ready_event.set()
        service = FakeService()
        test_app.dependency_overrides[dependencies.get_health_service] = lambda: HealthService(
            ready_event=ready_event,
            peek_engine=lambda: service,
            max_wait_seconds=240.0,
        )
        return TestClient(test_app)

    def test_health_exposes_version_and_short_build(self):
        with patch.dict(os.environ, {"GIT_SHA": "8f94a0d1234567"}):
            payload = self._client_with_service().get("/health").json()
        self.assertEqual(payload["version"], IGNIS_VERSION)
        self.assertEqual(payload["build"], "8f94a0d")

    def test_health_build_is_null_without_git_sha(self):
        with patch.dict(os.environ, {"GIT_SHA": ""}):
            payload = self._client_with_service().get("/health").json()
        self.assertIsNone(payload["build"])


class TravelerNameForwardingTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)

    def test_user_name_reaches_the_service(self):
        service = FakeService()
        test_app = create_app()
        container = make_test_container()
        container.ready_event.set()
        test_app.dependency_overrides[dependencies.get_container] = lambda: container
        test_app.dependency_overrides[dependencies.get_ready_engine] = lambda: service
        response = TestClient(test_app).post("/ask-ignis", json={"question": "regras de combate", "user_name": "Manu"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(service.calls[0]["user_name"], "Manu")


if __name__ == "__main__":
    unittest.main()
