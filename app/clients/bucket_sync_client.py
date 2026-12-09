from pathlib import Path

from services.chroma_sync import sync_chroma_from_bucket


class BucketSyncClient:
    def sync(self, mount_dir: Path, target_dir: Path) -> None:
        sync_chroma_from_bucket(mount_dir, target_dir)
