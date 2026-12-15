import os
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from app.core import dependencies
from app.main import create_app
from app.schemas.ingestion import IngestCollectionStatus, IngestTextRequest
from app.services.ingestion_service import IngestionService


class FakeVectorRepository:
    def __init__(self) -> None:
        self.collections: dict[str, list[str]] = {"tableforge_rules": ["chunk-a"]}
        self.metadatas: dict[str, list[dict[str, str | int | float | bool]]] = {}

    def is_connected(self) -> bool:
        return True

    def list_collections(self) -> list[IngestCollectionStatus]:
        return [
            IngestCollectionStatus(collection_name=name, document_count=len(docs))
            for name, docs in self.collections.items()
        ]

    def upsert_texts(
        self,
        collection_name: str,
        texts: list[str],
        metadatas: list[dict[str, str | int | float | bool]],
        ids: list[str],
    ) -> int:
        bucket = self.collections.setdefault(collection_name, [])
        bucket.extend(texts)
        meta_bucket = self.metadatas.setdefault(collection_name, [])
        meta_bucket.extend(metadatas)
        return len(texts)


class IngestionServiceTests(unittest.TestCase):
    def test_ingest_text_chunks_and_upserts(self) -> None:
        repo = FakeVectorRepository()
        called = []
        service = IngestionService(vector_repository=repo, on_ingested=lambda: called.append(True))
        result = service.ingest_text(
            IngestTextRequest(
                source="PHB 2014",
                content="A" * 1500,
                system="dnd5e",
            )
        )
        self.assertGreater(result.chunks_indexed, 2)
        self.assertEqual(len(repo.collections["tableforge_rules"]), 1 + result.chunks_indexed)
        metas = repo.metadatas["tableforge_rules"]
        self.assertTrue(all("parent_id" in meta and "parent_text" in meta for meta in metas))
        self.assertEqual(len({meta["parent_id"] for meta in metas}), 1)
        self.assertEqual(called, [True])

    def test_ingestion_router_lists_and_ingests(self) -> None:
        repo = FakeVectorRepository()
        test_app = create_app()
        test_app.dependency_overrides[dependencies.get_ingestion_service] = lambda: IngestionService(
            vector_repository=repo
        )
        with patch.dict(os.environ, {"IGNIS_API_KEY": ""}):
            client = TestClient(test_app)

            list_response = client.get("/ingestion/collections")
            self.assertEqual(list_response.status_code, 200)
            self.assertEqual(list_response.json()[0]["collection_name"], "tableforge_rules")

            post_response = client.post(
                "/ingestion/documents",
                json={"source": "SRD", "content": "Regra de iniciativa em combate.", "system": "dnd5e"},
            )
            self.assertEqual(post_response.status_code, 201)
            self.assertEqual(post_response.json()["chunks_indexed"], 1)


if __name__ == "__main__":
    unittest.main()
