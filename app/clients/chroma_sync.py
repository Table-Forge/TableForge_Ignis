import logging
import os
from pathlib import Path
import shutil
import time
from typing import List, Optional

logger = logging.getLogger("ignis.chroma_sync")

DATABASE_FILE = "chroma.sqlite3"
COPY_BUFFER_BYTES = 64 * 1024 * 1024


def resolve_bucket_source(mount_dir: Path) -> Optional[Path]:
    for candidate in (mount_dir / "chroma_db", mount_dir):
        if (candidate / DATABASE_FILE).is_file():
            return candidate
    return None


def copy_file(source: Path, target: Path) -> float:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    started_at = time.perf_counter()
    with open(source, "rb") as reader, open(partial, "wb") as writer:
        shutil.copyfileobj(reader, writer, COPY_BUFFER_BYTES)
    os.replace(partial, target)
    return time.perf_counter() - started_at


def _ordered_for_copy(files: List[Path]) -> List[Path]:
    return sorted(files, key=lambda path: (path.name == DATABASE_FILE, path.stat().st_size))


def sync_chroma_from_bucket(mount_dir: Path, chroma_dir: Path) -> bool:
    if (chroma_dir / DATABASE_FILE).is_file():
        return False
    source = resolve_bucket_source(mount_dir)
    if source is None:
        logger.info("Nenhum ChromaDB encontrado no mount %s; usando o diretório local %s", mount_dir, chroma_dir)
        return False
    files = _ordered_for_copy([path for path in source.rglob("*") if path.is_file()])
    total_bytes = sum(path.stat().st_size for path in files)
    logger.info("Sincronizando ChromaDB de %s para %s (%d arquivos, %.2f GB)...", source, chroma_dir, len(files), total_bytes / 2**30)
    started_at = time.perf_counter()
    for index, path in enumerate(files, start=1):
        size_mb = path.stat().st_size / 2**20
        elapsed = copy_file(path, chroma_dir / path.relative_to(source))
        logger.info("[%d/%d] %s copiado: %.0f MB em %.0f s (%.0f MB/s)", index, len(files), path.name, size_mb, elapsed, size_mb / elapsed if elapsed else 0.0)
    elapsed = time.perf_counter() - started_at
    logger.info("ChromaDB sincronizado em %.0f s (%.0f MB/s)", elapsed, total_bytes / 2**20 / elapsed if elapsed else 0.0)
    return True
