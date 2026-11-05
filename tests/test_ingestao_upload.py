import importlib.util
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import requests

SCRIPT_PATH = Path(__file__).resolve().parent.parent / "scripts" / "ingestao.py"
spec = importlib.util.spec_from_file_location("ingestao", SCRIPT_PATH)
ingestao = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ingestao)

SESSION_RESPONSE = {"Location": "https://upload/session"}


class FakeResponse:
    def __init__(self, status_code, headers=None, payload=None):
        self.status_code = status_code
        self.headers = headers or {}
        self._payload = payload or {}

    def json(self):
        return self._payload

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"HTTP {self.status_code}")


class ResumableUploadTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "chroma.sqlite3"
        self.file_path.write_bytes(bytes(range(256)) * 10)
        self.patches = [
            patch.object(ingestao, "UPLOAD_CHUNK_BYTES", 1024),
            patch.object(ingestao.time, "sleep", lambda _seconds: None),
            patch.object(ingestao.requests, "post", return_value=FakeResponse(200, SESSION_RESPONSE)),
            patch("sys.stdout", new=io.StringIO()),
        ]
        for active in self.patches:
            active.start()

    def tearDown(self):
        for active in self.patches:
            active.stop()
        self.temp_dir.cleanup()

    def test_sends_chunks_in_order_and_resumes_after_a_connection_reset(self):
        received = []
        calls = {"count": 0}

        def fake_put(url, headers=None, data=b"", timeout=None):
            calls["count"] += 1
            sent = sum(len(piece) for piece in received)
            if headers["Content-Range"].startswith("bytes */"):
                return FakeResponse(308, {"Range": f"bytes=0-{sent - 1}"} if sent else {})
            if calls["count"] == 2:
                raise ConnectionResetError(10054, "reset")
            self.assertTrue(headers["Content-Range"].startswith(f"bytes {sent}-"))
            received.append(data)
            if sent + len(data) == self.file_path.stat().st_size:
                return FakeResponse(200)
            return FakeResponse(308, {"Range": f"bytes=0-{sent + len(data) - 1}"})

        with patch.object(ingestao.requests, "put", side_effect=fake_put):
            ingestao._upload_file_resumable("bucket", "chroma_db/chroma.sqlite3", self.file_path, "token")

        self.assertEqual(b"".join(received), self.file_path.read_bytes())
        self.assertEqual(len(received), 3)

    def test_gives_up_after_the_retry_limit(self):
        def failing_put(url, headers=None, data=b"", timeout=None):
            if headers["Content-Range"].startswith("bytes */"):
                return FakeResponse(308)
            raise ConnectionResetError(10054, "reset")

        with patch.object(ingestao, "UPLOAD_MAX_RETRIES", 2), \
             patch.object(ingestao.requests, "put", side_effect=failing_put), \
             self.assertRaises(ConnectionResetError):
            ingestao._upload_file_resumable("bucket", "chroma_db/chroma.sqlite3", self.file_path, "token")


class RemoteObjectMatchTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.file_path = Path(self.temp_dir.name) / "length.bin"
        self.file_path.write_bytes(b"forja" * 100)

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_matches_when_size_and_md5_are_equal(self):
        payload = {"size": str(self.file_path.stat().st_size), "md5Hash": ingestao._md5_base64(self.file_path)}
        with patch.object(ingestao.requests, "get", return_value=FakeResponse(200, payload=payload)):
            self.assertTrue(ingestao._remote_object_matches("bucket", "chroma_db/length.bin", self.file_path, "token"))

    def test_does_not_match_when_the_object_is_missing_or_differs(self):
        with patch.object(ingestao.requests, "get", return_value=FakeResponse(404)):
            self.assertFalse(ingestao._remote_object_matches("bucket", "chroma_db/length.bin", self.file_path, "token"))
        payload = {"size": str(self.file_path.stat().st_size), "md5Hash": "outro"}
        with patch.object(ingestao.requests, "get", return_value=FakeResponse(200, payload=payload)):
            self.assertFalse(ingestao._remote_object_matches("bucket", "chroma_db/length.bin", self.file_path, "token"))


if __name__ == "__main__":
    unittest.main()
