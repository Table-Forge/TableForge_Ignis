import asyncio
import json
import os
import time
import unittest
from pathlib import Path
from unittest.mock import patch

import httpx
import openai
from fastapi.testclient import TestClient
from starlette.requests import Request

import main
from services.ai_service import NO_PROVIDER_MESSAGE, NoProviderConfiguredError
from models.schemas import AskIgnisResponse, SpeechSegment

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


class ClientIpTests(unittest.TestCase):
    def test_forwarded_end_user_ip_wins(self):
        with patch.dict(os.environ, {"IGNIS_API_KEY": "secret"}):
            self.assertEqual(main.extract_client_ip(make_request({"X-Client-IP": "189.1.2.3", "X-Forwarded-For": "34.1.1.1"})), "189.1.2.3")
            self.assertIsNone(main.extract_client_ip(make_request({"X-Forwarded-For": "34.1.1.1"})))

    def test_without_api_key_falls_back_to_forwarded_for_and_socket(self):
        with patch.dict(os.environ, {"IGNIS_API_KEY": ""}):
            self.assertEqual(main.extract_client_ip(make_request({"X-Forwarded-For": "34.1.1.1, 10.0.0.1"})), "34.1.1.1")
            self.assertEqual(main.extract_client_ip(make_request({})), "10.0.0.9")


class RateLimiterTests(unittest.TestCase):
    def test_ip_window_is_skipped_when_ip_is_unknown(self):
        limiter = main.SlidingWindowRateLimiter()
        with patch.dict(os.environ, {"RATE_LIMIT_PER_IP_MINUTE": "2", "RATE_LIMIT_PER_USER_MINUTE": "100"}):
            for _ in range(10):
                limiter.check(None, "user-1")
            limiter.check("1.1.1.1", "user-2")
            limiter.check("1.1.1.1", "user-3")
            with self.assertRaises(main.RateLimitExceededError):
                limiter.check("1.1.1.1", "user-4")


class AskEndpointTests(unittest.TestCase):
    def client_for(self, service):
        patcher = patch.multiple(main, get_ai_service=lambda: service, peek_ai_service=lambda: service)
        patcher.start()
        self.addCleanup(patcher.stop)
        return TestClient(main.app)

    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)

    def test_ask_returns_answer_and_forwards_history(self):
        service = FakeService()
        with self.client_for(service) as client:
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
        with self.client_for(service) as client:
            client.post("/ask-ignis", json={"question": "Como funciona?", "history": history})
        self.assertEqual([turn.text for turn in service.calls[0]["history"]], [f"pergunta {index}" for index in range(4, 10)])

    def test_deadline_returns_504(self):
        service = FakeService(delay=1.0)
        with patch.object(main, "REQUEST_DEADLINE_SECONDS", 0.05), self.client_for(service) as client:
            response = client.post("/ask-ignis", json={"question": "pergunta lenta"})
        self.assertEqual(response.status_code, 504)
        self.assertEqual(response.json()["title"], "GatewayTimeout")

    def test_provider_rate_limit_returns_503(self):
        service = FakeService(fail=rate_limit_error())
        with self.client_for(service) as client:
            response = client.post("/ask-ignis", json={"question": "pergunta qualquer"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["title"], "ServiceUnavailable")

    def test_stream_emits_sources_deltas_and_done(self):
        service = FakeService()
        with self.client_for(service) as client, client.stream("POST", "/ask-ignis/stream", json={"question": "Como funciona?"}) as response:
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
        with self.client_for(service) as client, client.stream("POST", "/ask-ignis/stream", json={"question": "Como funciona?"}) as response:
            body = "".join(response.iter_text())
        self.assertIn("event: error", body)
        self.assertIn('"code": 503', body)

    def test_missing_provider_returns_503_with_setup_message(self):
        service = FakeService(fail=NoProviderConfiguredError(NO_PROVIDER_MESSAGE))
        with self.client_for(service) as client:
            response = client.post("/ask-ignis", json={"question": "pergunta qualquer"})
        self.assertEqual(response.status_code, 503)
        self.assertEqual(response.json()["message"], NO_PROVIDER_MESSAGE)

    def test_providers_catalog_lists_gemini_and_groq(self):
        with self.client_for(FakeService()) as client:
            response = client.get("/providers")
        self.assertEqual(response.status_code, 200)
        catalog = {entry["provider"]: entry for entry in response.json()}
        self.assertIn("gemini", catalog)
        self.assertIn("groq", catalog)
        self.assertIn("llama-3.3-70b-versatile", [model["id"] for model in catalog["groq"]["models"]])

    def test_health_reports_service_state(self):
        service = FakeService()
        with self.client_for(service) as client:
            response = client.get("/health")
        self.assertEqual(response.json()["status"], "healthy")
        self.assertTrue(response.json()["chroma_connected"])


if __name__ == "__main__":
    unittest.main()


class WarmUpTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)
        fresh_event = patch.object(main, "service_ready", asyncio.Event())
        fresh_event.start()
        self.addCleanup(fresh_event.stop)

    def test_ask_answers_503_while_the_service_is_still_warming_up(self):
        main.service_ready.clear()
        with patch.multiple(main, peek_ai_service=lambda: None, STARTUP_WAIT_SECONDS=0.01):
            response = TestClient(main.app).post("/ask-ignis", json={"question": "regras de combate"})
        self.assertEqual(response.status_code, 503)
        self.assertIn("aquecendo", response.json()["message"])

    def test_health_reports_starting_until_the_service_exists(self):
        main.service_ready.clear()
        with patch.multiple(main, peek_ai_service=lambda: None):
            response = TestClient(main.app).get("/health")
        self.assertEqual(response.json()["status"], "starting")

    def test_health_wait_holds_the_request_while_still_warming_up(self):
        main.service_ready.clear()
        started = time.perf_counter()
        with patch.multiple(main, peek_ai_service=lambda: None):
            response = TestClient(main.app).get("/health", params={"wait": 0.3})
        self.assertGreaterEqual(time.perf_counter() - started, 0.3)
        self.assertEqual(response.json()["status"], "starting")

    def test_health_wait_returns_immediately_once_ready(self):
        main.service_ready.set()
        started = time.perf_counter()
        with patch.multiple(main, peek_ai_service=lambda: FakeService()):
            response = TestClient(main.app).get("/health", params={"wait": 5})
        self.assertLess(time.perf_counter() - started, 1.0)
        self.assertEqual(response.json()["status"], "healthy")

    def test_health_reports_failed_when_warm_up_ended_without_a_service(self):
        main.service_ready.set()
        with patch.multiple(main, peek_ai_service=lambda: None):
            response = TestClient(main.app).get("/health")
        self.assertEqual(response.json()["status"], "failed")

    def test_ask_proceeds_once_warm_up_finishes(self):
        service = FakeService()
        main.service_ready.set()
        with patch.multiple(main, peek_ai_service=lambda: None, get_ai_service=lambda: service):
            response = TestClient(main.app).post("/ask-ignis", json={"question": "regras de combate"})
        self.assertEqual(response.status_code, 200)


class HealthVersionTests(unittest.TestCase):
    def test_health_exposes_version_and_short_build(self):
        with patch.multiple(main, peek_ai_service=lambda: FakeService()), patch.dict(os.environ, {"GIT_SHA": "8f94a0d1234567"}):
            payload = TestClient(main.app).get("/health").json()
        self.assertEqual(payload["version"], main.IGNIS_VERSION)
        self.assertEqual(payload["build"], "8f94a0d")

    def test_health_build_is_null_without_git_sha(self):
        with patch.multiple(main, peek_ai_service=lambda: FakeService()), patch.dict(os.environ, {"GIT_SHA": ""}):
            payload = TestClient(main.app).get("/health").json()
        self.assertIsNone(payload["build"])


class TravelerNameForwardingTests(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ, {"IGNIS_API_KEY": "", "RATE_LIMIT_PER_USER_MINUTE": "1000", "RATE_LIMIT_PER_IP_MINUTE": "1000"})
        env.start()
        self.addCleanup(env.stop)

    def test_user_name_reaches_the_service(self):
        service = FakeService()
        with patch.multiple(main, get_ai_service=lambda: service, peek_ai_service=lambda: service):
            response = TestClient(main.app).post("/ask-ignis", json={"question": "regras de combate", "user_name": "Manu"})
        self.assertEqual(response.status_code, 200)
        self.assertEqual(service.calls[0]["user_name"], "Manu")
