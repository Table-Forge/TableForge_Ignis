import os
from pathlib import Path
import tempfile
import unittest

from app.clients.chroma_sync import copy_file, resolve_bucket_source, sync_chroma_from_bucket


class ChromaSyncTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp())
        self.mount = self.root / "mount"
        self.target = self.root / "chroma_db"

    def write_source(self, base: Path):
        (base / "segment").mkdir(parents=True)
        (base / "chroma.sqlite3").write_bytes(os.urandom(4096))
        (base / "segment" / "data_level0.bin").write_bytes(os.urandom(10_000))
        (base / "segment" / "header.bin").write_bytes(b"hdr")

    def assert_same_tree(self, source: Path):
        for path in source.rglob("*"):
            if path.is_file():
                self.assertEqual((self.target / path.relative_to(source)).read_bytes(), path.read_bytes())

    def test_resolves_nested_or_flat_bucket_layout(self):
        self.assertIsNone(resolve_bucket_source(self.mount))
        self.write_source(self.mount / "chroma_db")
        self.assertEqual(resolve_bucket_source(self.mount), self.mount / "chroma_db")

    def test_copies_everything_and_skips_when_already_present(self):
        self.write_source(self.mount / "chroma_db")
        self.assertTrue(sync_chroma_from_bucket(self.mount, self.target))
        self.assert_same_tree(self.mount / "chroma_db")
        self.assertFalse(list(self.target.rglob("*.part")))
        self.assertFalse(sync_chroma_from_bucket(self.mount, self.target))

    def test_returns_false_without_bucket(self):
        self.assertFalse(sync_chroma_from_bucket(self.mount, self.target))
        self.assertFalse(self.target.exists())

    def test_copy_file_writes_through_a_partial_file(self):
        source = self.root / "big.bin"
        payload = os.urandom(1_000_003)
        source.write_bytes(payload)
        copy_file(source, self.target / "big.bin")
        self.assertEqual((self.target / "big.bin").read_bytes(), payload)
        self.assertFalse((self.target / "big.bin.part").exists())


if __name__ == "__main__":
    unittest.main()
