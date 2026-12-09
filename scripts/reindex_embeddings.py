import argparse
import json
import logging
import os
from pathlib import Path
import sqlite3
import sys
import time
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

from app.clients.embeddings import LOCAL_EMBEDDING_MODEL, passage_prompt_for  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger("ignis.reindex")
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
for noisy_logger in ("httpx", "httpcore", "sentence_transformers", "transformers", "urllib3"):
    logging.getLogger(noisy_logger).setLevel(logging.WARNING)

DOCUMENT_KEY = "chroma:document"
DEFAULT_MODEL = "intfloat/multilingual-e5-small"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reindexa o ChromaDB do Ignis com outro modelo de embeddings, de forma resumível.")
    parser.add_argument("--source-db", default="./chroma_db/chroma.sqlite3")
    parser.add_argument("--output-dir", default="./chroma_db_multilingual")
    parser.add_argument("--collection", default=os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules"))
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--max-seq-length", type=int, default=512)
    parser.add_argument("--limit", type=int, default=0, help="Processa só os N primeiros trechos (teste).")
    parser.add_argument("--include-prefix", action="append", default=[], help="Só fontes que começam com o prefixo (repetível).")
    parser.add_argument("--exclude-prefix", action="append", default=[], help="Ignora fontes que começam com o prefixo (repetível).")
    parser.add_argument("--checkpoint", default=None, help="Arquivo de checkpoint (padrão: <output-dir>/reindex_checkpoint.json).")
    parser.add_argument("--device", default="cpu")
    return parser.parse_args()


def load_checkpoint(path: Path) -> Dict[str, Any]:
    if path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    return {"last_id": 0, "written": 0, "skipped": 0}


def save_checkpoint(path: Path, state: Dict[str, Any]) -> None:
    path.write_text(json.dumps(state), encoding="utf-8")


def metadata_value(row: Sequence[Any]) -> Any:
    _, _, string_value, int_value, float_value, bool_value = row
    if string_value is not None:
        return string_value
    if bool_value is not None:
        return bool(bool_value)
    if int_value is not None:
        return int(int_value)
    if float_value is not None:
        return float(float_value)
    return None


def iter_chunks(connection: sqlite3.Connection, last_id: int, batch_size: int) -> Iterator[List[Tuple[int, str, str, Dict[str, Any]]]]:
    while True:
        rows = connection.execute(
            "SELECT id, embedding_id FROM embeddings WHERE id > ? ORDER BY id LIMIT ?",
            (last_id, batch_size),
        ).fetchall()
        if not rows:
            return
        ids = [row[0] for row in rows]
        placeholders = ",".join("?" * len(ids))
        metadata_rows = connection.execute(
            f"SELECT id, key, string_value, int_value, float_value, bool_value FROM embedding_metadata WHERE id IN ({placeholders})",
            ids,
        ).fetchall()
        grouped: Dict[int, Dict[str, Any]] = {row_id: {} for row_id in ids}
        for row in metadata_rows:
            value = metadata_value(row)
            if value is not None:
                grouped[row[0]][row[1]] = value
        batch = []
        for row_id, embedding_id in rows:
            metadata = grouped[row_id]
            document = metadata.pop(DOCUMENT_KEY, None)
            if document:
                batch.append((row_id, embedding_id, document, metadata))
        last_id = ids[-1]
        yield batch


def source_allowed(source: str, include: List[str], exclude: List[str]) -> bool:
    if include and not any(source.startswith(prefix) for prefix in include):
        return False
    return not any(source.startswith(prefix) for prefix in exclude)


def load_model(model_class, model_name: str, device: str):
    try:
        return model_class(model_name, device=device, local_files_only=True)
    except OSError:
        logger.info("Modelo não está em cache, baixando do Hugging Face Hub.")
        return model_class(model_name, device=device)


def main() -> None:
    args = parse_args()
    source_db = Path(args.source_db)
    if not source_db.exists():
        raise SystemExit(f"Banco de origem não encontrado: {source_db}")
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(args.checkpoint) if args.checkpoint else output_dir / "reindex_checkpoint.json"
    state = load_checkpoint(checkpoint_path)

    import chromadb
    from sentence_transformers import SentenceTransformer

    logger.info("Carregando modelo %s (%s)", args.model, args.device)
    model = load_model(SentenceTransformer, args.model, args.device)
    model.max_seq_length = args.max_seq_length
    prompt = passage_prompt_for(args.model)

    client = chromadb.PersistentClient(path=str(output_dir))
    collection = client.get_or_create_collection(
        name=args.collection,
        metadata={"hnsw:space": "cosine", "embedding_model": args.model},
    )

    connection = sqlite3.connect(source_db.resolve().as_uri() + "?mode=ro", uri=True)
    total = connection.execute("SELECT COUNT(*) FROM embeddings WHERE id > ?", (state["last_id"],)).fetchone()[0]
    logger.info(
        "Retomando do id %d | restam %d trechos | já gravados %d | destino %s/%s",
        state["last_id"], total, state["written"], output_dir, args.collection,
    )

    processed = 0
    started_at = time.perf_counter()
    for batch in iter_chunks(connection, state["last_id"], args.batch_size):
        selected = [item for item in batch if source_allowed(str(item[3].get("source", "")), args.include_prefix, args.exclude_prefix)]
        state["skipped"] += len(batch) - len(selected)
        if selected:
            embeddings = model.encode(
                [item[2] for item in selected],
                batch_size=args.batch_size,
                prompt=prompt,
                normalize_embeddings=True,
                show_progress_bar=False,
            )
            collection.upsert(
                ids=[item[1] for item in selected],
                embeddings=embeddings.tolist(),
                documents=[item[2] for item in selected],
                metadatas=[item[3] for item in selected],
            )
            state["written"] += len(selected)
        state["last_id"] = batch[-1][0]
        processed += len(batch)
        save_checkpoint(checkpoint_path, state)

        if processed % (args.batch_size * 10) < args.batch_size:
            elapsed = time.perf_counter() - started_at
            rate = processed / elapsed if elapsed else 0.0
            remaining = (total - processed) / rate if rate else 0.0
            logger.info(
                "%d/%d trechos | %.1f trechos/s | gravados %d | restante ~%.1f h",
                processed, total, rate, state["written"], remaining / 3600,
            )
        if args.limit and processed >= args.limit:
            logger.info("Limite de %d trechos atingido.", args.limit)
            break

    connection.close()
    logger.info("Concluído: %d trechos gravados, %d ignorados, checkpoint em %s", state["written"], state["skipped"], checkpoint_path)


if __name__ == "__main__":
    main()
