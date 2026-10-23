import json
import logging
import time
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger("ignis.config_store")


class ConfigStore:
    def __init__(self, local_path: Path, gcs_uri: Optional[str], refresh_seconds: float) -> None:
        self.local_path = local_path
        self.gcs_uri = (gcs_uri or "").strip() or None
        self.refresh_seconds = refresh_seconds
        self._blob = self._build_blob(self.gcs_uri) if self.gcs_uri else None
        self._loaded_generation: Optional[int] = None
        self._last_check = 0.0

    @property
    def is_remote(self) -> bool:
        return self._blob is not None

    @property
    def location(self) -> str:
        return self.gcs_uri if self._blob is not None else str(self.local_path)

    @staticmethod
    def _build_blob(uri: str):
        bucket_name, _, object_name = uri.removeprefix("gs://").partition("/")
        if not bucket_name or not object_name:
            logger.error("IGNIS_CONFIG_GCS_URI inválida (%s); usando apenas o arquivo local.", uri)
            return None
        try:
            from google.cloud import storage

            return storage.Client().bucket(bucket_name).blob(object_name)
        except Exception as error:
            logger.error("Falha ao preparar o armazenamento remoto da configuração (%s): %s", uri, error)
            return None

    def _load_local(self) -> Optional[Dict[str, Any]]:
        if not self.local_path.exists():
            return None
        with open(self.local_path, "r", encoding="utf-8") as file:
            return json.load(file)

    def _remote_exists(self) -> bool:
        from google.api_core.exceptions import NotFound

        try:
            self._blob.reload()
        except NotFound:
            self._loaded_generation = None
            return False
        return True

    def _download_remote(self) -> Dict[str, Any]:
        payload = json.loads(self._blob.download_as_bytes())
        self._loaded_generation = self._blob.generation
        self._last_check = time.monotonic()
        return payload

    def load(self) -> Optional[Dict[str, Any]]:
        if self._blob is None:
            return self._load_local()
        try:
            if self._remote_exists():
                return self._download_remote()
            logger.info("Configuração remota ainda não existe em %s; usando o arquivo local se houver.", self.gcs_uri)
        except Exception as error:
            logger.error("Falha ao carregar a configuração remota (%s): %s", self.gcs_uri, error)
        self._last_check = time.monotonic()
        return self._load_local()

    def save(self, payload: Dict[str, Any]) -> None:
        serialized = json.dumps(payload, ensure_ascii=False, indent=2)
        with open(self.local_path, "w", encoding="utf-8") as file:
            file.write(serialized)
        if self._blob is None:
            return
        self._blob.upload_from_string(serialized, content_type="application/json")
        self._loaded_generation = self._blob.generation
        self._last_check = time.monotonic()

    def fetch_if_changed(self) -> Optional[Dict[str, Any]]:
        if self._blob is None:
            return None
        now = time.monotonic()
        if now - self._last_check < self.refresh_seconds:
            return None
        self._last_check = now
        if not self._remote_exists():
            return None
        if self._blob.generation == self._loaded_generation:
            return None
        return self._download_remote()
