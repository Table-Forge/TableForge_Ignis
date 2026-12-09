import argparse
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Dict, List, Optional, Set

from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from scripts.ingestao import (
    format_book_title,
    format_progress_bar,
    get_folder_size_mb,
)
from app.clients.embeddings import build_embeddings

load_dotenv(override=True)


def clean_extracted_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = raw_text.replace("\x00", "")
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def extract_pdf_documents(pdf_path: Path, enable_ocr: bool = False) -> List[Document]:
    documents: List[Document] = []

    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        for page_idx in range(len(doc)):
            page = doc[page_idx]
            text = clean_extracted_text(page.get_text("text") or "")
            if len(text) >= 15:
                documents.append(Document(page_content=text, metadata={"page": page_idx}))
        doc.close()
        if documents:
            return documents
    except Exception:
        pass

    try:
        import pypdfium2 as pdfium

        pdf = pdfium.PdfDocument(str(pdf_path))
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            textpage = page.get_textpage()
            text = clean_extracted_text(textpage.get_text_range() or "")
            if len(text) >= 15:
                documents.append(Document(page_content=text, metadata={"page": page_idx}))
        pdf.close()
        if documents:
            return documents
    except Exception:
        pass

    try:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path), strict=False)
        if reader.is_encrypted:
            try:
                reader.decrypt("")
            except Exception:
                pass
        for page_idx, page in enumerate(reader.pages):
            try:
                text = clean_extracted_text(page.extract_text() or "")
                if len(text) >= 15:
                    documents.append(Document(page_content=text, metadata={"page": page_idx}))
            except Exception:
                continue
        if documents:
            return documents
    except Exception:
        pass

    if enable_ocr:
        try:
            from scripts.ingestao import ocr_pdf_pages

            total_pages = 0
            try:
                import fitz

                with fitz.open(str(pdf_path)) as d:
                    total_pages = len(d)
            except Exception:
                pass

            if total_pages > 0 and total_pages <= 15:
                ocr_dict = ocr_pdf_pages(pdf_path, list(range(total_pages)), total_pages)
                for p_idx in sorted(ocr_dict.keys()):
                    ocr_text = clean_extracted_text(ocr_dict[p_idx])
                    if len(ocr_text) >= 15:
                        documents.append(Document(page_content=ocr_text, metadata={"page": p_idx}))
        except Exception:
            pass

    return documents


def load_checkpoint(checkpoint_file: Path) -> Set[str]:
    if not checkpoint_file.exists():
        return set()
    try:
        with open(checkpoint_file, "r", encoding="utf-8") as f:
            data = json.load(f)
            return set(data.get("ingested_ids", []))
    except Exception:
        return set()


def save_checkpoint(checkpoint_file: Path, ingested_ids: Set[str]) -> None:
    try:
        checkpoint_file.parent.mkdir(parents=True, exist_ok=True)
        with open(checkpoint_file, "w", encoding="utf-8") as f:
            json.dump({"ingested_ids": sorted(list(ingested_ids))}, f, indent=2)
    except Exception as err:
        print(f"⚠️ Erro ao salvar checkpoint: {err}", file=sys.stderr)


def log_error(error_file: Path, item: Dict[str, str], error_msg: str) -> None:
    try:
        error_file.parent.mkdir(parents=True, exist_ok=True)
        errors = []
        if error_file.exists():
            with open(error_file, "r", encoding="utf-8") as f:
                errors = json.load(f)
        errors.append(
            {
                "id": item.get("id"),
                "title": item.get("title"),
                "game": item.get("game"),
                "url": item.get("downloadUrl"),
                "error": error_msg,
                "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
            }
        )
        with open(error_file, "w", encoding="utf-8") as f:
            json.dump(errors, f, indent=2, ensure_ascii=False)
    except Exception:
        pass


def download_file(url: str, target_path: Path, headers: Dict[str, str], timeout: int = 60) -> bool:
    try:
        with requests.get(url, headers=headers, stream=True, timeout=timeout, allow_redirects=True) as resp:
            resp.raise_for_status()
            target_path.parent.mkdir(parents=True, exist_ok=True)
            with open(target_path, "wb") as f:
                for chunk in resp.iter_content(chunk_size=32768):
                    if chunk:
                        f.write(chunk)
        return target_path.exists() and target_path.stat().st_size > 500
    except Exception:
        if target_path.exists():
            target_path.unlink(missing_ok=True)
        return False


def format_eta(seconds: float) -> str:
    if seconds <= 0:
        return "0s"
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    if hours > 0:
        return f"{hours}h {minutes:02d}m"
    return f"{minutes}m {int(seconds % 60):02d}s"


def run_ludopedia_ingestion(
    json_path: Path,
    docs_directory: Path,
    chroma_directory: Path,
    collection_name: str,
    cookie: str,
    user_agent: str,
    batch_size: int = 500,
    enable_ocr: bool = False,
    ingest_existing_docs: bool = True,
) -> None:
    print("=" * 70)
    print("🎲 TableForge Ignis - Ingestão Contínua da Ludopedia (Otimizada)")
    print("=" * 70)

    if not json_path.exists():
        print(f"❌ Arquivo JSON não encontrado em: {json_path.resolve()}")
        print("Certifique-se de salvar o arquivo gerado pelo console na pasta correta.")
        return

    with open(json_path, "r", encoding="utf-8") as f:
        items: List[Dict[str, str]] = json.load(f)

    print(f"📋 Total de manuais no arquivo JSON: {len(items)}")

    docs_directory.mkdir(parents=True, exist_ok=True)
    chroma_directory.mkdir(parents=True, exist_ok=True)

    checkpoint_file = chroma_directory / "ludopedia_checkpoint.json"
    error_file = chroma_directory / "ludopedia_errors.json"
    ingested_ids = load_checkpoint(checkpoint_file)

    embeddings = build_embeddings()
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(chroma_directory),
    )

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    headers = {
        "User-Agent": user_agent,
        "Referer": "https://ludopedia.com.br/arquivos",
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
    }
    if cookie:
        headers["Cookie"] = cookie

    if ingest_existing_docs:
        existing_pdfs = sorted(docs_directory.glob("*.pdf"))
        if existing_pdfs:
            print(f"\n📦 Encontrados {len(existing_pdfs)} PDFs existentes em {docs_directory.name}. Processando...")
            for idx, pdf_path in enumerate(existing_pdfs, start=1):
                pdf_id = None
                for part in pdf_path.stem.split("_"):
                    if part.isdigit() and len(part) >= 5:
                        pdf_id = part
                        break

                if pdf_id and pdf_id in ingested_ids:
                    print(f"  [{idx}/{len(existing_pdfs)}] ⏭️ Já indexado no checkpoint ({pdf_id}): {pdf_path.name}")
                    pdf_path.unlink(missing_ok=True)
                    continue

                print(f"  [{idx}/{len(existing_pdfs)}] 📖 Indexando arquivo local: {pdf_path.name}")
                try:
                    docs = extract_pdf_documents(pdf_path, enable_ocr=enable_ocr)
                    if docs:
                        book_chunks = text_splitter.split_documents(docs)
                        book_title = format_book_title(pdf_path.name)
                        clean_chunks: List[Document] = []
                        clean_ids: List[str] = []

                        for c_idx, chunk in enumerate(book_chunks):
                            content = str(chunk.page_content or "").replace("\x00", "").strip()
                            if len(content) >= 15:
                                page_num = int(chunk.metadata.get("page", 0)) + 1
                                chunk.metadata["source"] = pdf_path.name
                                chunk.metadata["book_title"] = book_title
                                chunk.page_content = f"[Sistema/Livro: {book_title} | Página: {page_num}]\n{content}"
                                clean_chunks.append(chunk)
                                clean_ids.append(f"{pdf_path.name}::chunk_{c_idx}")

                        total_chunks = len(clean_chunks)
                        for b_idx in range(0, total_chunks, batch_size):
                            batch = clean_chunks[b_idx : b_idx + batch_size]
                            b_ids = clean_ids[b_idx : b_idx + batch_size]
                            vector_store.add_documents(batch, ids=b_ids)

                        if pdf_id:
                            ingested_ids.add(pdf_id)
                            save_checkpoint(checkpoint_file, ingested_ids)
                        print(f"     ✅ {total_chunks} chunks indexados. Apagando arquivo local...")
                        pdf_path.unlink(missing_ok=True)
                    else:
                        pdf_path.unlink(missing_ok=True)
                except Exception as err:
                    print(f"     ⚠️ Falha ao processar {pdf_path.name}: {err}")

    total_items = len(items)
    processed_count = 0
    skipped_count = 0
    failed_count = 0

    print(f"\n🚀 Iniciando ciclo contínuo (PyMuPDF ultrarrápido -> ChromaDB -> Apagar PDF)...\n")

    start_time = time.time()
    recent_durations: List[float] = []

    for idx, item in enumerate(items, start=1):
        item_id = str(item.get("id", ""))
        item_title = item.get("title", f"Manual {item_id}")
        item_game = item.get("game", "")
        item_category = item.get("category", "Regras")
        download_url = item.get("downloadUrl", "")

        prefix = f"[{idx}/{total_items} - {(idx / total_items) * 100:5.1f}%]"

        if item_id in ingested_ids:
            skipped_count += 1
            continue

        if not download_url:
            failed_count += 1
            continue

        item_start = time.time()
        temp_pdf = docs_directory / f"temp_{item_id}.pdf"

        success = download_file(download_url, temp_pdf, headers=headers)
        if not success:
            print(f"{prefix} ❌ Falha no download: {item_game} - {item_title}")
            log_error(error_file, item, "Falha no download via downloadUrl")
            failed_count += 1
            continue

        file_size_mb = temp_pdf.stat().st_size / (1024 * 1024)

        try:
            docs = extract_pdf_documents(temp_pdf, enable_ocr=enable_ocr)
            if not docs:
                log_error(error_file, item, "Nenhum texto legível extraído do PDF")
                temp_pdf.unlink(missing_ok=True)
                ingested_ids.add(item_id)
                save_checkpoint(checkpoint_file, ingested_ids)
                failed_count += 1
                continue

            book_chunks = text_splitter.split_documents(docs)
            source_name = f"ludopedia_{item_id}"
            full_title = f"{item_game} - {item_title}".strip(" -")

            clean_chunks: List[Document] = []
            clean_ids: List[str] = []

            for c_idx, chunk in enumerate(book_chunks):
                content = str(chunk.page_content or "").replace("\x00", "").strip()
                if len(content) >= 15:
                    page_num = int(chunk.metadata.get("page", 0)) + 1
                    chunk.metadata["source"] = source_name
                    chunk.metadata["book_title"] = full_title
                    chunk.metadata["category"] = item_category
                    chunk.page_content = (
                        f"[Jogo: {item_game} | Manual: {item_title} | Categoria: {item_category} | Página: {page_num}]\n"
                        f"{content}"
                    )
                    clean_chunks.append(chunk)
                    clean_ids.append(f"{source_name}::chunk_{c_idx}")

            total_chunks = len(clean_chunks)
            if total_chunks > 0:
                for b_idx in range(0, total_chunks, batch_size):
                    batch = clean_chunks[b_idx : b_idx + batch_size]
                    b_ids = clean_ids[b_idx : b_idx + batch_size]
                    vector_store.add_documents(batch, ids=b_ids)

            temp_pdf.unlink(missing_ok=True)
            ingested_ids.add(item_id)
            save_checkpoint(checkpoint_file, ingested_ids)
            processed_count += 1

            item_elapsed = time.time() - item_start
            recent_durations.append(item_elapsed)
            if len(recent_durations) > 20:
                recent_durations.pop(0)

            avg_duration = sum(recent_durations) / len(recent_durations)
            remaining_items = total_items - idx
            eta_str = format_eta(remaining_items * avg_duration)

            display_title = (full_title[:45] + "...") if len(full_title) > 48 else full_title
            print(
                f"{prefix} ✅ {display_title} "
                f"({total_chunks} chunks | {file_size_mb:.1f}MB) ⏱️ {item_elapsed:.1f}s | ETA: {eta_str}"
            )

        except Exception as err:
            print(f"{prefix} ❌ Erro durante ingestão: {err}")
            log_error(error_file, item, str(err))
            temp_pdf.unlink(missing_ok=True)
            failed_count += 1

    db_size = get_folder_size_mb(chroma_directory)
    print("\n" + "=" * 70)
    print("📊 Resumo da Ingestão da Ludopedia:")
    print(f"   Novos manuais indexados : {processed_count}")
    print(f"   Manuais pulados (já ok) : {skipped_count}")
    print(f"   Falhas / Erros          : {failed_count}")
    print(f"   Total no checkpoint     : {len(ingested_ids)}")
    print(f"   Tamanho final do banco  : {db_size:.2f} MB")
    print("=" * 70)
    print("Para sincronizar o chroma_db com o Firebase Storage, execute:")
    print("  python scripts/ingestao.py --upload-firebase\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingestão contínua de manuais da Ludopedia para o TableForge Ignis")
    parser.add_argument(
        "--json",
        type=str,
        default="ludopedia_regras.json",
        help="Caminho do arquivo JSON com a lista de manuais exportados pelo console",
    )
    parser.add_argument(
        "--cookie",
        type=str,
        default=os.getenv("LUDOPEDIA_COOKIE", ""),
        help="Header Cookie do navegador para autenticação de download na Ludopedia",
    )
    parser.add_argument(
        "--user-agent",
        type=str,
        default="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36",
        help="User-Agent do navegador para as requisições",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="Tamanho do lote de chunks inseridos por vez no ChromaDB",
    )
    parser.add_argument(
        "--ocr",
        action="store_true",
        help="Habilita OCR para PDFs sem camada de texto (muito mais lento)",
    )
    parser.add_argument(
        "--no-existing",
        action="store_true",
        help="Desativa o processamento dos PDFs já existentes na pasta docs",
    )

    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    docs_dir = Path(os.getenv("DOCS_DIR", str(base_dir / "docs")))
    chroma_dir = Path(os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db")))
    collection = os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")

    json_input = Path(args.json)
    if not json_input.is_absolute():
        if (base_dir / json_input).exists():
            json_input = base_dir / json_input
        elif (base_dir / "scripts" / json_input).exists():
            json_input = base_dir / "scripts" / json_input

    run_ludopedia_ingestion(
        json_path=json_input,
        docs_directory=docs_dir,
        chroma_directory=chroma_dir,
        collection_name=collection,
        cookie=args.cookie,
        user_agent=args.user_agent,
        batch_size=args.batch_size,
        enable_ocr=args.ocr,
        ingest_existing_docs=not args.no_existing,
    )
