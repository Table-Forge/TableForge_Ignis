import json
import sys
import tempfile
import types
import unittest
from pathlib import Path

try:
    from google.api_core.exceptions import NotFound
except Exception:
    import google

    api_core = types.ModuleType("google.api_core")
    exceptions = types.ModuleType("google.api_core.exceptions")

    class NotFound(Exception):
        pass

    exceptions.NotFound = NotFound
    api_core.exceptions = exceptions
    google.api_core = api_core
    sys.modules["google.api_core"] = api_core
    sys.modules["google.api_core.exceptions"] = exceptions

from app.repositories.config_store import ConfigStore


class FakeBlob:
    def __init__(self):
        self.exists = False
        self.generation = None
        self.data = b""

    def reload(self):
        if not self.exists:
            raise NotFound("missing")

    def download_as_bytes(self):
        return self.data

    def upload_from_string(self, serialized, content_type=None):
        self.data = serialized.encode()
        self.generation = (self.generation or 0) + 1
        self.exists = True


class LocalConfigStoreTests(unittest.TestCase):
    def setUp(self):
        self.local_path = Path(tempfile.mkdtemp()) / "ignis_config.json"

    def test_round_trip_on_local_file(self):
        store = ConfigStore(self.local_path, gcs_uri=None, refresh_seconds=0)
        self.assertIsNone(store.load())
        store.save({"temperature": 0.5})
        self.assertEqual(store.load(), {"temperature": 0.5})
        self.assertIsNone(store.fetch_if_changed())
        self.assertFalse(store.is_remote)


class RemoteConfigStoreTests(unittest.TestCase):
    def setUp(self):
        self.local_path = Path(tempfile.mkdtemp()) / "ignis_config.json"
        self.store = ConfigStore(self.local_path, gcs_uri="gs://bucket/ignis/ignis_config.json", refresh_seconds=0)
        self.blob = FakeBlob()
        self.store._blob = self.blob

    def test_falls_back_to_local_when_remote_object_is_missing(self):
        self.local_path.write_text(json.dumps({"temperature": 0.5}), encoding="utf-8")
        self.assertEqual(self.store.load(), {"temperature": 0.5})

    def test_save_uploads_and_refresh_detects_new_generation(self):
        self.store.save({"temperature": 0.7})
        self.assertEqual(self.blob.generation, 1)
        self.assertIsNone(self.store.fetch_if_changed())

        self.blob.data = json.dumps({"temperature": 0.9}).encode()
        self.blob.generation = 2
        self.assertEqual(self.store.fetch_if_changed(), {"temperature": 0.9})
        self.assertIsNone(self.store.fetch_if_changed())

    def test_refresh_respects_interval(self):
        self.store.save({"temperature": 0.7})
        self.store.refresh_seconds = 600
        self.blob.generation = 5
        self.assertIsNone(self.store.fetch_if_changed())


if __name__ == "__main__":
    unittest.main()
