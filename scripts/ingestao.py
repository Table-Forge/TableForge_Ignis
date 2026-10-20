import os
import sys
from pathlib import Path
from typing import List

from langchain_community.document_loaders import PyPDFLoader
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma


def run_ingestion(
    docs_directory: Path,
    chroma_directory: Path,
    collection_name: str = "tableforge_rules",
) -> None:
    print("=" * 60)
    print("🔥 TableForge - Ingestão de Conhecimento para o Ignis")
    print("=" * 60)

    if not docs_directory.exists():
        docs_directory.mkdir(parents=True, exist_ok=True)
        print(f"⚠️ Diretório de documentos criado em: {docs_directory.resolve()}")
        print("Adicione arquivos .pdf nesse diretório e reexecute a ingestão.")
        return

    pdf_files = list(docs_directory.glob("**/*.pdf"))
    if not pdf_files:
        print(f"⚠️ Nenhum arquivo .pdf encontrado no diretório: {docs_directory.resolve()}")
        print("Coloque os manuais de sistemas (ex: D&D 5e, Call of Cthulhu) em ./docs.")
        return

    print(f"📄 Arquivos PDF encontrados: {len(pdf_files)}")
    all_documents: List[Document] = []

    for pdf_path in pdf_files:
        print(f"  -> Carregando: {pdf_path.name}")
        try:
            loader = PyPDFLoader(str(pdf_path))
            docs = loader.load()
            all_documents.extend(docs)
            print(f"     Páginas extraídas: {len(docs)}")
        except Exception as error:
            print(f"❌ Erro ao ler {pdf_path.name}: {error}", file=sys.stderr)

    if not all_documents:
        print("❌ Nenhum documento pôde ser processado.")
        return

    print(f"\n✂️ Fragmentando {len(all_documents)} páginas com chunk_size=1000 e overlap=150...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
    chunks = text_splitter.split_documents(all_documents)
    print(f"🧩 Total de chunks gerados: {len(chunks)}")

    print("\n🧠 Inicializando HuggingFaceEmbeddings (modelo all-MiniLM-L6-v2)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )

    print(f"💾 Persistindo vetores no ChromaDB em: {chroma_directory.resolve()}...")
    chroma_directory.mkdir(parents=True, exist_ok=True)

    Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=str(chroma_directory),
        collection_name=collection_name,
    )

    print("✨ Ingestão concluída com sucesso na forja do Ignis!")
    print(f"Coleção: '{collection_name}' | Chunks indexados: {len(chunks)}")
    print("=" * 60)


if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent
    default_docs = Path(os.getenv("DOCS_DIR", str(base_dir / "docs")))
    default_chroma = Path(os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db")))
    collection = os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")

    run_ingestion(
        docs_directory=default_docs,
        chroma_directory=default_chroma,
        collection_name=collection,
    )
