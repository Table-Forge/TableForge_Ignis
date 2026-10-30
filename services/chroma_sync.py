from concurrent.futures import ThreadPoolExecutor
import logging
import os
from pathlib import Path
import shutil
import time
from typing import List, Optional

logger = logging.getLogger("ignis.chroma_sync")

DATABASE_FILE = "chroma.sqlite3"
READ_CHUNK_BYTES = 64 * 1024 * 1024
PARALLEL_FILE_THRESHOLD_BYTES = 512 * 1024 * 1024
DEFAULT_WORKERS = 4


def resolve_bucket_source(mount_dir: Path) -> Optional[Path]:
    for candidate in (mount_dir / "chroma_db", mount_dir):
        if (candidate / DATABASE_FILE).is_file():
            return candidate
    return None


def _copy_range(source: Path, target: Path, offset: int, length: int) -> None:
    with open(source, "rb") as reader, open(target, "r+b") as writer:
        reader.seek(offset)
        writer.seek(offset)
        remaining = length
        while remaining > 0:
            data = reader.read(min(READ_CHUNK_BYTES, remaining))
            if not data:
                break
            writer.write(data)
            remaining -= len(data)


def copy_file(source: Path, target: Path, workers: int = DEFAULT_WORKERS, parallel_threshold: int = PARALLEL_FILE_THRESHOLD_BYTES) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    size = source.stat().st_size
    if size < parallel_threshold or workers <= 1:
        shutil.copyfile(source, partial)
    else:
        with open(partial, "wb") as writer:
            writer.truncate(size)
        part_size = -(-size // workers)
        ranges = [(index * part_size, min(part_size, size - index * part_size)) for index in range(workers)]
        with ThreadPoolExecutor(max_workers=workers) as pool:
            list(pool.map(lambda span: _copy_range(source, partial, span[0], span[1]), ranges))
    os.replace(partial, target)


def _ordered_for_copy(files: List[Path]) -> List[Path]:
    return sorted(files, key=lambda path: (path.name == DATABASE_FILE, path.stat().st_size))


def sync_chroma_from_bucket(mount_dir: Path, chroma_dir: Path, workers: int = DEFAULT_WORKERS) -> bool:
    if (chroma_dir / DATABASE_FILE).is_file():
        return False
    source = resolve_bucket_source(mount_dir)
    if source is None:
        logger.info("Nenhum ChromaDB encontrado no mount %s; usando o diretório local %s", mount_dir, chroma_dir)
        return False
    files = [path for path in source.rglob("*") if path.is_file()]
    total_bytes = sum(path.stat().st_size for path in files)
    logger.info("Sincronizando ChromaDB de %s para %s (%d arquivos, %.2f GB)...", source, chroma_dir, len(files), total_bytes / 2**30)
    started_at = time.perf_counter()
    for path in _ordered_for_copy(files):
        copy_file(path, chroma_dir / path.relative_to(source), workers=workers)
    elapsed = time.perf_counter() - started_at
    logger.info("ChromaDB sincronizado em %.0f s (%.0f MB/s)", elapsed, total_bytes / 2**20 / elapsed if elapsed else 0.0)
    return True
