import os
import re
import sys
import time
import shutil
import logging
import argparse
from pathlib import Path
from typing import Dict, List, Optional, Set, Tuple

import numpy as np
from pypdf import PdfReader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma

logging.getLogger("pypdf").setLevel(logging.ERROR)

_ocr_engine = None


def format_progress_bar(current: int, total: int, width: int = 20) -> str:
    if total <= 0:
        return "[--------------------] 0.0%"
    ratio = min(max(current / total, 0.0), 1.0)
    filled = int(round(width * ratio))
    bar = "█" * filled + "░" * (width - filled)
    percent = ratio * 100
    return f"[{bar}] {percent:5.1f}% ({current}/{total})"


def get_folder_size_mb(folder_path: Path) -> float:
    if not folder_path.exists():
        return 0.0
    total_bytes = sum(f.stat().st_size for f in folder_path.rglob("*") if f.is_file())
    return total_bytes / (1024 * 1024)


def clean_extracted_text(raw_text: str) -> str:
    if not raw_text:
        return ""
    text = re.sub(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", raw_text)
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def format_book_title(filename: str) -> str:
    stem = Path(filename).stem
    cleaned = re.sub(r"[-_]+", " ", stem)
    cleaned = re.sub(r"\b(compressed|compress|biblioteca elfica|box)\b", "", cleaned, flags=re.IGNORECASE)
    return re.sub(r"\s{2,}", " ", cleaned).strip() or stem


def get_ocr_engine():
    global _ocr_engine
    if _ocr_engine is None:
        try:
            from rapidocr_onnxruntime import RapidOCR

            _ocr_engine = RapidOCR()
        except ImportError:
            print(
                "\n     ⚠️ Biblioteca de OCR não encontrada. Rode: pip install pypdfium2 rapidocr-onnxruntime pillow",
                file=sys.stderr,
            )
            _ocr_engine = False
    return _ocr_engine if _ocr_engine is not False else None


def ocr_pdf_pages(pdf_path: Path, page_indices: List[int], total_pages: int) -> Dict[int, str]:
    ocr_engine = get_ocr_engine()
    if ocr_engine is None or not page_indices:
        return {}

    ocr_results: Dict[int, str] = {}
    total_to_ocr = len(page_indices)

    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        try:
            for idx_pos, page_idx in enumerate(page_indices, start=1):
                progress = format_progress_bar(idx_pos, total_to_ocr)
                print(
                    f"\r     🔍 OCR (imagens): {progress} | Pág. {page_idx + 1}/{total_pages}   ",
                    end="",
                    flush=True,
                )
                try:
                    page = doc[page_idx]
                    pix = page.get_pixmap(dpi=150)
                    img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, pix.n)
                    result, _ = ocr_engine(img_array)
                    if result:
                        lines = [line[1] for line in result if len(line) > 1 and line[1]]
                        extracted = clean_extracted_text("\n".join(lines))
                        if extracted:
                            ocr_results[page_idx] = extracted
                except Exception:
                    continue
            print()
        finally:
            doc.close()
        return ocr_results
    except ImportError:
        pass

    try:
        import pypdfium2 as pdfium
    except ImportError:
        print(
            "\n     ⚠️ pypdfium2 ou pymupdf não instalado. Rode: pip install pymupdf pypdfium2 rapidocr-onnxruntime pillow",
            file=sys.stderr,
        )
        return {}

    pdf_doc = pdfium.PdfDocument(str(pdf_path))
    try:
        for idx_pos, page_idx in enumerate(page_indices, start=1):
            progress = format_progress_bar(idx_pos, total_to_ocr)
            print(
                f"\r     🔍 OCR (imagens): {progress} | Pág. {page_idx + 1}/{total_pages}   ",
                end="",
                flush=True,
            )
            try:
                page = pdf_doc[page_idx]
                bitmap = page.render(scale=1.75)
                pil_image = bitmap.to_pil()
                img_array = np.array(pil_image)

                result, _ = ocr_engine(img_array)
                if result:
                    lines = [line[1] for line in result if len(line) > 1 and line[1]]
                    extracted = clean_extracted_text("\n".join(lines))
                    if extracted:
                        ocr_results[page_idx] = extracted
            except Exception:
                continue
        print()
    finally:
        pdf_doc.close()

    return ocr_results


def extract_digital_text_pages(pdf_path: Path, min_chars_per_page: int = 25) -> Tuple[int, Dict[int, str], List[int]]:
    page_texts: Dict[int, str] = {}
    pages_needing_ocr: List[int] = []

    try:
        import fitz

        doc = fitz.open(str(pdf_path))
        total_pages = len(doc)
        try:
            for page_index in range(total_pages):
                current_page = page_index + 1
                if current_page == 1 or current_page % 10 == 0 or current_page == total_pages:
                    progress = format_progress_bar(current_page, total_pages)
                    print(
                        f"\r     ⏳ Lendo páginas (PyMuPDF 2-colunas): {progress}   ",
                        end="",
                        flush=True,
                    )
                try:
                    page = doc[page_index]
                    blocks = page.get_text("blocks", sort=True)
                    block_texts = [b[4].strip() for b in blocks if len(b) > 4 and isinstance(b[4], str) and b[4].strip()]
                    text = clean_extracted_text("\n\n".join(block_texts))
                except Exception:
                    text = ""

                if len(text) >= min_chars_per_page:
                    page_texts[page_index] = text
                else:
                    pages_needing_ocr.append(page_index)
        finally:
            doc.close()

        if total_pages > 0:
            print()
        return total_pages, page_texts, pages_needing_ocr
    except ImportError:
        pass

    reader = PdfReader(str(pdf_path))
    if reader.is_encrypted:
        reader.decrypt("")

    total_pages = len(reader.pages)
    for page_index, page in enumerate(reader.pages):
        current_page = page_index + 1
        if current_page == 1 or current_page % 5 == 0 or current_page == total_pages:
            progress = format_progress_bar(current_page, total_pages)
            print(
                f"\r     ⏳ Lendo páginas: {progress}   ",
                end="",
                flush=True,
            )

        try:
            text = clean_extracted_text(page.extract_text() or "")
        except Exception:
            text = ""

        if len(text) >= min_chars_per_page:
            page_texts[page_index] = text
        else:
            pages_needing_ocr.append(page_index)

    if total_pages > 0:
        print()
    return total_pages, page_texts, pages_needing_ocr


def load_pdf_documents(pdf_path: Path, min_chars_per_page: int = 25) -> List[Document]:
    start_time = time.time()
    total_pages, page_texts, pages_needing_ocr = extract_digital_text_pages(pdf_path, min_chars_per_page)
    digital_count = len(page_texts)
    ocr_count = 0

    if pages_needing_ocr:
        ocr_extracted = ocr_pdf_pages(pdf_path, pages_needing_ocr, total_pages)
        ocr_count = len(ocr_extracted)
        page_texts.update(ocr_extracted)

    book_title = format_book_title(pdf_path.name)
    documents: List[Document] = []
    for page_index in sorted(page_texts.keys()):
        documents.append(
            Document(
                page_content=page_texts[page_index],
                metadata={
                    "source": pdf_path.name,
                    "book_title": book_title,
                    "page": page_index,
                },
            )
        )

    elapsed = time.time() - start_time
    extraction_pct = (len(documents) / total_pages * 100) if total_pages > 0 else 0.0
    print(
        f"     ✅ Extraídas: {len(documents)}/{total_pages} págs ({extraction_pct:.1f}%) "
        f"[Digital: {digital_count} | OCR: {ocr_count}] ⏱️ {elapsed:.1f}s"
    )
    return documents


def get_indexed_stats(vector_store: Chroma) -> Tuple[Dict[str, int], Dict[str, int], int]:
    try:
        existing_data = vector_store.get(include=["metadatas"])
        metadatas = existing_data.get("metadatas") or []
        pages_by_source: Dict[str, Set[int]] = {}
        chunks_by_source: Dict[str, int] = {}
        for meta in metadatas:
            if meta and "source" in meta:
                source_name = Path(str(meta["source"])).name
                page_num = meta.get("page", 0)
                if source_name not in pages_by_source:
                    pages_by_source[source_name] = set()
                    chunks_by_source[source_name] = 0
                chunks_by_source[source_name] += 1
                if isinstance(page_num, int):
                    pages_by_source[source_name].add(page_num)
        page_counts = {src: len(pages) for src, pages in pages_by_source.items()}
        return page_counts, chunks_by_source, len(metadatas)
    except Exception:
        return {}, {}, 0


def get_pdf_total_pages(pdf_path: Path) -> Optional[int]:
    try:
        import fitz

        with fitz.open(str(pdf_path)) as doc:
            return len(doc)
    except Exception:
        pass
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            reader.decrypt("")
        return len(reader.pages)
    except Exception:
        return None


def show_database_status(chroma_directory: Path, collection_name: str) -> None:
    print("=" * 70)
    print("📊 TableForge_Ignis - Status Atual do Banco de Conhecimento")
    print("=" * 70)

    if not chroma_directory.exists():
        print("⚠️ O banco vetorial ainda não existe em:", chroma_directory.resolve())
        return

    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(chroma_directory),
    )

    page_counts, chunk_counts, total_chunks = get_indexed_stats(vector_store)
    db_size_mb = get_folder_size_mb(chroma_directory)

    if not page_counts:
        print("📭 Nenhum livro indexado até o momento.")
        print("=" * 70)
        return

    print(f"📚 Total de livros indexados: {len(page_counts)}")
    print(f"🧩 Total de chunks no banco : {total_chunks}")
    print(f"💿 Tamanho em disco         : {db_size_mb:.2f} MB\n")
    print(f"{'#':<4} {'Livro (Arquivo PDF)':<46} {'Páginas':<9} {'Chunks':<8}")
    print("-" * 70)

    for idx, source_name in enumerate(sorted(page_counts.keys()), start=1):
        display_name = (source_name[:43] + "...") if len(source_name) > 46 else source_name
        print(f"{idx:<4} {display_name:<46} {page_counts[source_name]:<9} {chunk_counts[source_name]:<8}")

    print("=" * 70)


def run_ingestion(
    docs_directory: Path,
    chroma_directory: Path,
    collection_name: str = "tableforge_rules",
    batch_size: int = 500,
    reset: bool = False,
) -> None:
    print("=" * 70)
    print("🔥 TableForge - Ingestão de Conhecimento para o Ignis")
    print("=" * 70)

    if reset and chroma_directory.exists():
        print(f"🗑️ Limpando banco vetorial existente em: {chroma_directory.resolve()}...")
        shutil.rmtree(chroma_directory)
        print("✅ Banco vetorial zerado com sucesso!\n")

    if not docs_directory.exists():
        docs_directory.mkdir(parents=True, exist_ok=True)
        print(f"⚠️ Diretório de documentos criado em: {docs_directory.resolve()}")
        print("Adicione arquivos .pdf nesse diretório e reexecute a ingestão.")
        return

    pdf_files = sorted(docs_directory.glob("**/*.pdf"))
    if not pdf_files:
        print(f"⚠️ Nenhum arquivo .pdf encontrado no diretório: {docs_directory.resolve()}")
        print("Coloque os manuais de sistemas (ex: D&D 5e, Call of Cthulhu) em ./docs.")
        return

    print("🧠 Inicializando HuggingFaceEmbeddings (modelo all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    chroma_directory.mkdir(parents=True, exist_ok=True)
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

    indexed_page_counts, _, initial_total_chunks = get_indexed_stats(vector_store)
    if indexed_page_counts:
        print(f"📚 Livros já presentes no banco: {len(indexed_page_counts)} ({initial_total_chunks} chunks)")

    total_files = len(pdf_files)
    print(f"\n📄 Arquivos PDF na pasta docs: {total_files}\n")
    total_new_chunks = 0
    processed_books = 0
    skipped_count = 0
    failed_books: List[str] = []

    for file_idx, pdf_path in enumerate(pdf_files, start=1):
        file_pct = (file_idx / total_files) * 100
        prefix = f"[{file_idx}/{total_files} - {file_pct:5.1f}%]"

        indexed_pages = indexed_page_counts.get(pdf_path.name, 0)
        total_pdf_pages = get_pdf_total_pages(pdf_path)

        if indexed_pages > 0:
            is_incomplete_scan = (
                total_pdf_pages is not None
                and total_pdf_pages > 10
                and (indexed_pages / total_pdf_pages) < 0.20
            )
            if not is_incomplete_scan:
                pages_label = f"{indexed_pages}/{total_pdf_pages}" if total_pdf_pages else str(indexed_pages)
                print(f"{prefix} ⏭️ Pulando (já indexado: {pages_label} págs): {pdf_path.name}")
                skipped_count += 1
                continue
            else:
                print(
                    f"{prefix} 🔄 Reprocessando com OCR ({indexed_pages}/{total_pdf_pages} págs antes): {pdf_path.name}"
                )
                try:
                    vector_store._collection.delete(where={"source": pdf_path.name})
                except Exception:
                    pass
        else:
            pages_info = f" ({total_pdf_pages} págs)" if total_pdf_pages is not None else ""
            print(f"{prefix} 📖 Carregando: {pdf_path.name}{pages_info}")

        try:
            docs = load_pdf_documents(pdf_path)
            if not docs:
                failed_books.append(pdf_path.name)
                continue

            book_chunks = text_splitter.split_documents(docs)
            book_title = format_book_title(pdf_path.name)

            for chunk in book_chunks:
                page_num = int(chunk.metadata.get("page", 0)) + 1
                chunk.page_content = f"[Sistema/Livro: {book_title} | Página: {page_num}]\n{chunk.page_content}"

            total_book_chunks = len(book_chunks)

            for batch_idx in range(0, total_book_chunks, batch_size):
                batch = book_chunks[batch_idx : batch_idx + batch_size]
                done_chunks = min(batch_idx + len(batch), total_book_chunks)
                save_progress = format_progress_bar(done_chunks, total_book_chunks)
                print(
                    f"\r     💾 Salvando vetores no ChromaDB: {save_progress}   ",
                    end="",
                    flush=True,
                )
                vector_store.add_documents(batch)
            print()

            total_new_chunks += total_book_chunks
            processed_books += 1
        except Exception as error:
            failed_books.append(pdf_path.name)
            print(f"\n❌ Erro ao ler {pdf_path.name}: {error}", file=sys.stderr)

    final_page_counts, _, final_total_chunks = get_indexed_stats(vector_store)
    db_size_mb = get_folder_size_mb(chroma_directory)

    print("\n" + "=" * 70)
    print("✨ RELATÓRIO FINAL DA FORJA DO IGNIS")
    print("=" * 70)
    print(f"  ✅ Livros processados agora : {processed_books}")
    print(f"  ⏭️ Livros pulados (já prontos): {skipped_count}")
    print(f"  🧩 Novos chunks adicionados : {total_new_chunks}")
    print(f"  📚 Total de livros no banco : {len(final_page_counts)}")
    print(f"  🧠 Total de chunks no banco : {final_total_chunks}")
    print(f"  💿 Tamanho do banco (disco) : {db_size_mb:.2f} MB")
    if failed_books:
        print(f"  ⚠️ Livros sem texto extraído: {len(failed_books)} ({', '.join(failed_books)})")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script de ingestão de PDFs para o TableForge_Ignis")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Apaga o banco vetorial existente antes de iniciar e reindexa todos os PDFs do zero",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Exibe a tabela de todos os livros já indexados no banco vetorial e encerra",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    default_docs = Path(os.getenv("DOCS_DIR", str(base_dir / "docs")))
    default_chroma = Path(os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db")))
    collection = os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")

    if args.status:
        show_database_status(default_chroma, collection)
    else:
        run_ingestion(
            docs_directory=default_docs,
            chroma_directory=default_chroma,
            collection_name=collection,
            reset=args.reset,
        )
