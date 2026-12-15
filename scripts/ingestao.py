import argparse
import base64
import hashlib
import json
import logging
import os
from pathlib import Path
import re
import shutil
import sys
import time
from typing import Any, Dict, List, Optional, Set, Tuple
from urllib.parse import quote

from bs4 import BeautifulSoup
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import numpy as np
from pypdf import PdfReader
import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.clients.embeddings import build_embeddings, resolve_embeddings_provider
from app.services.chunking import build_hierarchical_chunks


def split_documents_into_parent_child(
    docs: List[Document],
    header_builder: Any,
    source_override: Optional[str] = None,
) -> Tuple[List[Document], List[str]]:
    child_docs: List[Document] = []
    child_ids: List[str] = []
    for doc_idx, doc in enumerate(docs):
        source = source_override or str(doc.metadata.get("source", f"doc_{doc_idx}"))
        page_tag = doc.metadata.get("page", doc_idx)
        header = header_builder(doc)
        hierarchical = build_hierarchical_chunks(
            source=f"{source}:d{doc_idx}:p{page_tag}",
            text=doc.page_content,
            parent_size=1800,
            parent_overlap=200,
            child_size=480,
            child_overlap=80,
            header_prefix=header,
        )
        for h_chunk in hierarchical:
            meta = dict(doc.metadata)
            meta["source"] = source
            meta["parent_id"] = h_chunk.parent_id
            meta["parent_text"] = h_chunk.parent_text
            meta["chunk_index"] = h_chunk.child_index
            if h_chunk.section_title:
                meta["section_title"] = h_chunk.section_title
            child_docs.append(Document(page_content=h_chunk.child_text, metadata=meta))
            child_ids.append(f"{source}::d{doc_idx}_p{page_tag}_c{h_chunk.child_index}_{h_chunk.child_id[:10]}")
    return child_docs, child_ids

load_dotenv(override=True)

logging.getLogger("pypdf").setLevel(logging.ERROR)

_ocr_engine = None
OPEN5E_SOURCE_KEY = "api:open5e.com/srd-5e"
FIVETOOLS_SOURCE_PREFIX = "5etools:"
PF2ETOOLS_SOURCE_PREFIX = "pf2etools:"
LANCER_SOURCE_PREFIX = "lancer:"

FIVETOOLS_BASE_URL = "https://raw.githubusercontent.com/5etools-mirror-3/5etools-src/main/data"
PF2ETOOLS_BASE_URL = "https://raw.githubusercontent.com/Pf2eToolsOrg/Pf2eTools/master/data"
LANCER_BASE_URL = "https://raw.githubusercontent.com/massif-press/lancer-data/master/lib"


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


def clean_5etools_tags(text: str) -> str:
    if not text or not isinstance(text, str):
        return ""
    text = re.sub(r"\{@dc\s+([^}]+)\}", r"DC \1", text)
    text = re.sub(r"\{@hit\s+([^}]+)\}", r"+\1 to hit", text)
    text = re.sub(r"\{@atk\s+mw\}", "Melee Weapon Attack:", text)
    text = re.sub(r"\{@atk\s+rw\}", "Ranged Weapon Attack:", text)
    text = re.sub(r"\{@atk\s+ms\}", "Melee Spell Attack:", text)
    text = re.sub(r"\{@atk\s+rs\}", "Ranged Spell Attack:", text)
    text = re.sub(r"\{@h\}", "Hit: ", text)
    text = re.sub(r"\{@\w+\s+([^}|]+)(?:\|[^}]*)?\}", r"\1", text)
    text = re.sub(r"\{@\w+\}", "", text)
    return text.strip()


def flatten_5etools_entries(entries: Any) -> str:
    if not entries:
        return ""
    if isinstance(entries, str):
        return clean_5etools_tags(entries)
    if isinstance(entries, list):
        parts = [flatten_5etools_entries(item) for item in entries]
        return "\n".join(p for p in parts if p)
    if isinstance(entries, dict):
        lines: List[str] = []
        name = entries.get("name")
        if name:
            lines.append(f"### {clean_5etools_tags(str(name))}")

        entry_type = entries.get("type", "")
        if entry_type == "table":
            caption = entries.get("caption")
            if caption:
                lines.append(f"Tabela: {clean_5etools_tags(str(caption))}")
            col_labels = entries.get("colLabels") or []
            if col_labels:
                lines.append(" | ".join(clean_5etools_tags(str(c)) for c in col_labels))
            for row in entries.get("rows") or []:
                if isinstance(row, list):
                    lines.append(" | ".join(flatten_5etools_entries(cell) for cell in row))

        if "tables" in entries and isinstance(entries["tables"], list):
            for tbl in entries["tables"]:
                if isinstance(tbl, dict):
                    opt = tbl.get("option", "")
                    results = [
                        clean_5etools_tags(str(r.get("result", "")).strip())
                        for r in (tbl.get("table") or [])
                        if isinstance(r, dict) and r.get("result")
                    ]
                    if results:
                        if opt:
                            lines.append(f"### {clean_5etools_tags(str(opt))}")
                        lines.append(", ".join(results))
        if "entries" in entries:
            sub = flatten_5etools_entries(entries["entries"])
            if sub:
                lines.append(sub)
        if "items" in entries:
            sub_items = entries["items"]
            if isinstance(sub_items, list):
                for item in sub_items:
                    rendered = flatten_5etools_entries(item)
                    if rendered:
                        lines.append(f"- {rendered}")
        if "entry" in entries:
            rendered = flatten_5etools_entries(entries["entry"])
            if rendered:
                lines.append(rendered)
        return "\n".join(lines)
    return clean_5etools_tags(str(entries))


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


def ingest_5etools_database(
    vector_store: Chroma,
    text_splitter: RecursiveCharacterTextSplitter,
    indexed_sources: Set[str],
    batch_size: int = 500,
) -> int:
    datasets = [
        ("5etools:actions", "Ações de Combate e Jogo", "actions.json", ["action"]),
        ("5etools:conditions", "Condições, Doenças e Status", "conditionsdiseases.json", ["condition", "disease", "status"]),
        ("5etools:skills-senses", "Perícias e Sentidos", "skills.json", ["skill"]),
        ("5etools:variantrules", "Regras Variantes e do Mestre", "variantrules.json", ["variantrule"]),
        ("5etools:feats", "Talentos (Feats)", "feats.json", ["feat"]),
        ("5etools:races", "Raças e Sub-raças", "races.json", ["race", "subrace"]),
        ("5etools:fluff-races", "Lore e Nomes de Raças (Fluff)", "fluff-races.json", ["raceFluff"]),
        ("5etools:names", "Tabelas de Nomes de Raças e Culturas (Xanathar's Guide)", "names.json", ["name"]),
        ("5etools:backgrounds", "Antecedentes (Backgrounds)", "backgrounds.json", ["background"]),
        ("5etools:optionalfeatures", "Habilidades Opcionais (Invocações, Manobras, Metamagia)", "optionalfeatures.json", ["optionalfeature"]),
        ("5etools:items-base", "Armas, Armaduras e Equipamentos Base", "items-base.json", ["baseitem"]),
        ("5etools:spells-phb", "Magias (Player's Handbook 2014)", "spells/spells-phb.json", ["spell"]),
        ("5etools:spells-xphb", "Magias (Player's Handbook 2024)", "spells/spells-xphb.json", ["spell"]),
        ("5etools:spells-xge", "Magias (Xanathar's Guide)", "spells/spells-xge.json", ["spell"]),
        ("5etools:spells-tce", "Magias (Tasha's Cauldron)", "spells/spells-tce.json", ["spell"]),
        ("5etools:bestiary-mm", "Bestiário (Monster Manual 2014)", "bestiary/bestiary-mm.json", ["monster"]),
        ("5etools:bestiary-xmm", "Bestiário (Monster Manual 2024)", "bestiary/bestiary-xmm.json", ["monster"]),
        ("5etools:class-barbarian", "Classe Bárbaro (Barbarian)", "class/class-barbarian.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-bard", "Classe Bardo (Bard)", "class/class-bard.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-cleric", "Classe Clérigo (Cleric)", "class/class-cleric.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-druid", "Classe Druida (Druid)", "class/class-druid.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-fighter", "Classe Guerreiro (Fighter)", "class/class-fighter.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-monk", "Classe Monge (Monk)", "class/class-monk.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-paladin", "Classe Paladino (Paladin)", "class/class-paladin.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-ranger", "Classe Patrulheiro (Ranger)", "class/class-ranger.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-rogue", "Classe Ladino (Rogue)", "class/class-rogue.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-sorcerer", "Classe Feiticeiro (Sorcerer)", "class/class-sorcerer.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-warlock", "Classe Bruxo (Warlock)", "class/class-warlock.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-wizard", "Classe Mago (Wizard)", "class/class-wizard.json", ["class", "subclass", "classFeature", "subclassFeature"]),
        ("5etools:class-artificer", "Classe Artífice (Artificer)", "class/class-artificer.json", ["class", "subclass", "classFeature", "subclassFeature"]),
    ]

    print(f"\n⚔️ Verificando Base de Dados Oficial do 5e.tools ({len(datasets)} módulos):")
    total_added_chunks = 0

    for idx, (source_key, label, rel_path, json_keys) in enumerate(datasets, start=1):
        if source_key in indexed_sources:
            print(f"  [{idx}/{len(datasets)}] ⏭️ Pulando (já indexado): {label}")
            continue

        url = f"{FIVETOOLS_BASE_URL}/{rel_path}"
        print(f"  [{idx}/{len(datasets)}] 📥 Baixando 5e.tools: {label}...")
        try:
            resp = requests.get(url, timeout=30)
            if resp.status_code != 200:
                alt_url = f"https://raw.githubusercontent.com/5etools-mirror-3/5etools-2014-src/main/data/{rel_path}"
                resp = requests.get(alt_url, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            docs: List[Document] = []
            for key in json_keys:
                items = data.get(key) or []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name", "Item 5e.tools")
                    source_book = item.get("source", "5e")
                    page_num = item.get("page", 0)

                    meta_lines = [f"# {name} (Fonte: {source_book})"]
                    if "level" in item and key == "spell":
                        meta_lines.append(f"Nível de Magia (Spell Level): {item.get('level')}")
                    if "className" in item:
                        meta_lines.append(
                            f"Classe: {item.get('className')} | Subclasse: {item.get('subclassShortName', '')} | Nível: {item.get('level', '')}"
                        )
                    if key == "monster":
                        hp = item.get("hp", {})
                        ac = item.get("ac", [])
                        cr = item.get("cr", "")
                        meta_lines.append(f"Monstro — AC: {ac} | HP: {hp} | CR: {cr}")
                        for section_key in ("trait", "action", "bonus", "reaction", "legendary"):
                            if section_key in item:
                                meta_lines.append(flatten_5etools_entries(item[section_key]))

                    body_text = flatten_5etools_entries(item.get("entries", []))
                    if body_text:
                        meta_lines.append(body_text)
                    if "tables" in item:
                        tables_text = flatten_5etools_entries({"tables": item["tables"]})
                        if tables_text:
                            meta_lines.append(tables_text)

                    full_content = clean_extracted_text("\n\n".join(meta_lines))
                    if len(full_content) >= 25:
                        docs.append(
                            Document(
                                page_content=full_content,
                                metadata={
                                    "source": source_key,
                                    "book_title": f"5e.tools - {label} ({source_book})",
                                    "page": int(page_num) if isinstance(page_num, int) else 0,
                                },
                            )
                        )

            if not docs:
                continue

            chunks, chunk_ids = split_documents_into_parent_child(
                docs,
                header_builder=lambda d: f"[Sistema/Livro: D&D 5e ({d.metadata.get('book_title', f'5e.tools - {label}')}) | Pág: {d.metadata.get('page', 0)}]\n",
                source_override=source_key,
            )

            total_mod_chunks = len(chunks)
            for b_idx in range(0, total_mod_chunks, batch_size):
                batch = chunks[b_idx : b_idx + batch_size]
                batch_ids = chunk_ids[b_idx : b_idx + batch_size]
                done = min(b_idx + len(batch), total_mod_chunks)
                prog = format_progress_bar(done, total_mod_chunks)
                print(f"\r     💾 Salvando {label}: {prog}   ", end="", flush=True)
                vector_store.add_documents(batch, ids=batch_ids)
            print()
            total_added_chunks += total_mod_chunks
        except Exception as err:
            print(f"\n     ⚠️ Aviso ao importar {label} do 5e.tools: {err}")

    return total_added_chunks


def ingest_pf2etools_database(
    vector_store: Chroma,
    text_splitter: RecursiveCharacterTextSplitter,
    indexed_sources: Set[str],
    batch_size: int = 500,
) -> int:
    datasets = [
        ("pf2etools:actions", "Pathfinder 2e - Ações", "actions.json", ["action"]),
        ("pf2etools:conditions", "Pathfinder 2e - Condições", "conditions.json", ["condition"]),
        ("pf2etools:skills", "Pathfinder 2e - Perícias", "skills.json", ["skill"]),
        ("pf2etools:traits", "Pathfinder 2e - Traços (Traits)", "traits.json", ["trait"]),
        ("pf2etools:ancestries", "Pathfinder 2e - Ancestralidades (CRB)", "ancestries/ancestries-crb.json", ["ancestry", "versatileHeritage"]),
        ("pf2etools:backgrounds", "Pathfinder 2e - Antecedentes (CRB)", "backgrounds/backgrounds-crb.json", ["background"]),
        ("pf2etools:spells-crb", "Pathfinder 2e - Magias (Core Rulebook)", "spells/spells-crb.json", ["spell"]),
        ("pf2etools:feats-crb", "Pathfinder 2e - Talentos (Core Rulebook)", "feats/feats-crb.json", ["feat"]),
        ("pf2etools:bestiary-b1", "Pathfinder 2e - Bestiário 1", "bestiary/bestiary-b1.json", ["creature"]),
    ]

    print(f"\n🛡️ Verificando Base de Dados Pf2eTools (Pathfinder 2e - {len(datasets)} módulos):")
    total_added_chunks = 0

    for idx, (source_key, label, rel_path, json_keys) in enumerate(datasets, start=1):
        if source_key in indexed_sources:
            print(f"  [{idx}/{len(datasets)}] ⏭️ Pulando (já indexado): {label}")
            continue

        url = f"{PF2ETOOLS_BASE_URL}/{rel_path}"
        print(f"  [{idx}/{len(datasets)}] 📥 Baixando Pf2eTools: {label}...")
        try:
            resp = requests.get(url, timeout=30)
            resp.raise_for_status()
            data = resp.json()

            docs: List[Document] = []
            for key in json_keys:
                items = data.get(key.strip()) or []
                for item in items:
                    if not isinstance(item, dict):
                        continue
                    name = item.get("name", "Item PF2e")
                    source_book = item.get("source", "PF2e CRB")
                    page_num = item.get("page", 0)
                    level = item.get("level", "")

                    meta_lines = [f"# {name} (Pathfinder 2e - Fonte: {source_book})"]
                    if level != "":
                        meta_lines.append(f"Nível: {level}")

                    body_text = flatten_5etools_entries(item.get("entries", []))
                    if body_text:
                        meta_lines.append(body_text)
                    if "tables" in item:
                        tables_text = flatten_5etools_entries({"tables": item["tables"]})
                        if tables_text:
                            meta_lines.append(tables_text)

                    full_content = clean_extracted_text("\n\n".join(meta_lines))
                    if len(full_content) >= 25:
                        docs.append(
                            Document(
                                page_content=full_content,
                                metadata={
                                    "source": source_key,
                                    "book_title": f"Pf2eTools - {label} ({source_book})",
                                    "page": int(page_num) if isinstance(page_num, int) else 0,
                                },
                            )
                        )

            if not docs:
                continue

            chunks, chunk_ids = split_documents_into_parent_child(
                docs,
                header_builder=lambda d: f"[Sistema/Livro: Pathfinder 2e ({d.metadata.get('book_title', label)}) | Pág: {d.metadata.get('page', 0)}]\n",
                source_override=source_key,
            )

            total_mod_chunks = len(chunks)
            for b_idx in range(0, total_mod_chunks, batch_size):
                batch = chunks[b_idx : b_idx + batch_size]
                batch_ids = chunk_ids[b_idx : b_idx + batch_size]
                done = min(b_idx + len(batch), total_mod_chunks)
                prog = format_progress_bar(done, total_mod_chunks)
                print(f"\r     💾 Salvando {label}: {prog}   ", end="", flush=True)
                vector_store.add_documents(batch, ids=batch_ids)
            print()
            total_added_chunks += total_mod_chunks
        except Exception as err:
            print(f"\n     ⚠️ Aviso ao importar {label} do Pf2eTools: {err}")

    return total_added_chunks


def ingest_lancer_database(
    vector_store: Chroma,
    text_splitter: RecursiveCharacterTextSplitter,
    indexed_sources: Set[str],
    batch_size: int = 500,
) -> int:
    datasets = [
        ("lancer:actions", "Lancer RPG - Ações de Combate e Piloto", "actions.json"),
        ("lancer:statuses", "Lancer RPG - Status e Condições", "statuses.json"),
        ("lancer:talents", "Lancer RPG - Talentos de Piloto", "talents.json"),
        ("lancer:frames", "Lancer RPG - Mechs e Frames", "frames.json"),
        ("lancer:core_bonuses", "Lancer RPG - Core Bonuses", "core_bonuses.json"),
        ("lancer:skills", "Lancer RPG - Perícias (Triggers)", "skills.json"),
    ]

    print(f"\n🤖 Verificando Base de Dados Oficial Lancer RPG ({len(datasets)} módulos):")
    total_added_chunks = 0

    for idx, (source_key, label, rel_path) in enumerate(datasets, start=1):
        if source_key in indexed_sources:
            print(f"  [{idx}/{len(datasets)}] ⏭️ Pulando (já indexado): {label}")
            continue

        url = f"{LANCER_BASE_URL}/{rel_path}"
        print(f"  [{idx}/{len(datasets)}] 📥 Baixando Lancer RPG: {label}...")
        try:
            resp = requests.get(url, timeout=25)
            resp.raise_for_status()
            items = resp.json()
            if not isinstance(items, list):
                continue

            docs: List[Document] = []
            for item in items:
                if not isinstance(item, dict):
                    continue
                name = item.get("name") or item.get("id") or "Item Lancer"
                detail = (
                    item.get("detail")
                    or item.get("effects")
                    or item.get("description")
                    or item.get("terse")
                    or ""
                )
                extra_parts = []
                if "ranks" in item and isinstance(item["ranks"], list):
                    for r_idx, rank in enumerate(item["ranks"], start=1):
                        if isinstance(rank, dict):
                            r_name = rank.get("name", f"Rank {r_idx}")
                            r_desc = rank.get("description", "")
                            extra_parts.append(f"Rank {r_idx} ({r_name}): {r_desc}")
                if "core_system" in item and isinstance(item["core_system"], dict):
                    cs = item["core_system"]
                    extra_parts.append(f"Core System ({cs.get('name', '')}): {cs.get('active_effect', '')}")

                raw_body = "\n\n".join(filter(None, [f"# {name}", str(detail)] + extra_parts))
                cleaned_body = re.sub(r"<[^>]+>", " ", raw_body)
                cleaned_body = clean_extracted_text(cleaned_body)

                if len(cleaned_body) >= 25:
                    docs.append(
                        Document(
                            page_content=cleaned_body,
                            metadata={
                                "source": source_key,
                                "book_title": label,
                                "page": 0,
                            },
                        )
                    )

            if not docs:
                continue

            chunks, chunk_ids = split_documents_into_parent_child(
                docs,
                header_builder=lambda _: f"[Sistema/Livro: {label} | Fonte: Massif Press Official]\n",
                source_override=source_key,
            )

            total_mod_chunks = len(chunks)
            for b_idx in range(0, total_mod_chunks, batch_size):
                batch = chunks[b_idx : b_idx + batch_size]
                batch_ids = chunk_ids[b_idx : b_idx + batch_size]
                done = min(b_idx + len(batch), total_mod_chunks)
                prog = format_progress_bar(done, total_mod_chunks)
                print(f"\r     💾 Salvando {label}: {prog}   ", end="", flush=True)
                vector_store.add_documents(batch, ids=batch_ids)
            print()
            total_added_chunks += total_mod_chunks
        except Exception as err:
            print(f"\n     ⚠️ Aviso ao importar {label}: {err}")

    return total_added_chunks


def fetch_url_content(url: str, headers: Dict[str, str]) -> Tuple[str, str]:
    from urllib.parse import unquote

    fandom_match = re.match(r"^(https?://[^/]+\.fandom\.com(?:/[a-z-]+)?)/wiki/(.+)$", url, flags=re.IGNORECASE)
    if fandom_match:
        base_wiki_url = fandom_match.group(1)
        page_slug = unquote(fandom_match.group(2))
        api_url = f"{base_wiki_url}/api.php"
        resp = requests.get(
            api_url,
            params={
                "action": "parse",
                "page": page_slug,
                "prop": "text",
                "format": "json",
                "redirects": "1",
            },
            headers=headers,
            timeout=25,
        )
        resp.raise_for_status()
        payload = resp.json().get("parse") or {}
        title = payload.get("title") or page_slug
        html_body = (payload.get("text") or {}).get("*", "")
        soup = BeautifulSoup(html_body, "html.parser")
        for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
            tag.decompose()
        return str(title).strip(), clean_extracted_text(soup.get_text(separator="\n"))

    resp = requests.get(url, headers=headers, timeout=25)
    resp.raise_for_status()
    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "noscript"]):
        tag.decompose()
    title = soup.title.string.strip() if soup.title and soup.title.string else url
    return title, clean_extracted_text(soup.get_text(separator="\n"))


def ingest_url_links(
    links_file: Path,
    vector_store: Chroma,
    text_splitter: RecursiveCharacterTextSplitter,
    indexed_sources: Set[str],
    batch_size: int = 500,
) -> int:
    if not links_file.exists():
        return 0

    raw_lines = links_file.read_text(encoding="utf-8", errors="ignore").splitlines()
    urls = [line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#")]
    if not urls:
        return 0

    print(f"\n🌐 Verificando {len(urls)} links de SRDs/Wikis em {links_file.name}:")
    added_chunks = 0
    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/131.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/json;q=0.8,*/*;q=0.7",
        "Accept-Language": "pt-BR,pt;q=0.9,en-US;q=0.8,en;q=0.7",
    }

    for idx, url in enumerate(urls, start=1):
        if url in indexed_sources:
            print(f"  [{idx}/{len(urls)}] ⏭️ Pulando link (já indexado): {url}")
            continue

        print(f"  [{idx}/{len(urls)}] 🌍 Baixando link: {url}")
        try:
            title, cleaned_text = fetch_url_content(url, headers)

            if len(cleaned_text) < 50:
                print(f"     ⚠️ Conteúdo muito curto ou vazio em {url}")
                continue

            doc = Document(
                page_content=cleaned_text,
                metadata={"source": url, "book_title": title, "page": 0},
            )
            chunks, chunk_ids = split_documents_into_parent_child(
                [doc],
                header_builder=lambda _: f"[Fonte Web: {title} | URL: {url}]\n",
                source_override=url,
            )

            for b_idx in range(0, len(chunks), batch_size):
                batch = chunks[b_idx : b_idx + batch_size]
                batch_ids = chunk_ids[b_idx : b_idx + batch_size]
                vector_store.add_documents(batch, ids=batch_ids)

            added_chunks += len(chunks)
            print(f"     ✅ Link indexado ({title}): {len(chunks)} chunks salvos.")
        except Exception as err:
            print(f"     ❌ Erro ao carregar link {url}: {err}")

    return added_chunks


def ingest_open5e_free_api(
    vector_store: Chroma,
    text_splitter: RecursiveCharacterTextSplitter,
    indexed_sources: Set[str],
    batch_size: int = 500,
) -> int:
    if OPEN5E_SOURCE_KEY in indexed_sources:
        print(f"\n⏭️ API Gratuita Open5e (D&D 5e SRD) já está indexada no banco ({OPEN5E_SOURCE_KEY}).")
        return 0

    print("\n🐉 Consultando API Oficial Gratuita Open5e (D&D 5e SRD)...")
    endpoints = [
        ("Regras & Mecânicas D&D 5e", "https://api.open5e.com/v1/sections/?limit=100"),
        ("Condições D&D 5e", "https://api.open5e.com/v1/conditions/?limit=100"),
        ("Classes D&D 5e", "https://api.open5e.com/v1/classes/?limit=100"),
        ("Raças D&D 5e", "https://api.open5e.com/v1/races/?limit=100"),
    ]

    docs: List[Document] = []
    for label, api_url in endpoints:
        try:
            print(f"  -> Baixando {label}...")
            resp = requests.get(api_url, timeout=20)
            resp.raise_for_status()
            payload = resp.json()
            results = payload.get("results") or []

            for item in results:
                name = item.get("name", "Regra D&D 5e")
                desc = item.get("desc", "")
                extra = []
                if "hit_dice" in item:
                    extra.append(f"Dado de Vida (Hit Dice): {item.get('hit_dice')}")
                if "prof_saving_throws" in item:
                    extra.append(f"Testes de Resistência: {item.get('prof_saving_throws')}")
                if "asi_desc" in item:
                    extra.append(str(item.get("asi_desc")))

                full_body = "\n\n".join(filter(None, [f"# {name}", desc] + extra)).strip()
                if len(full_body) >= 30:
                    docs.append(
                        Document(
                            page_content=clean_extracted_text(full_body),
                            metadata={
                                "source": OPEN5E_SOURCE_KEY,
                                "book_title": f"D&D 5e SRD (Open5e API) - {name}",
                                "page": 0,
                            },
                        )
                    )
        except Exception as err:
            print(f"  ⚠️ Aviso ao consultar {label}: {err}")

    if not docs:
        return 0

    chunks, chunk_ids = split_documents_into_parent_child(
        docs,
        header_builder=lambda d: f"[Sistema/Livro: {d.metadata.get('book_title', 'D&D 5e SRD')} | Fonte: Open5e API]\n",
        source_override=OPEN5E_SOURCE_KEY,
    )

    total_chunks = len(chunks)
    for batch_idx in range(0, total_chunks, batch_size):
        batch = chunks[batch_idx : batch_idx + batch_size]
        batch_ids = chunk_ids[batch_idx : batch_idx + batch_size]
        done_chunks = min(batch_idx + len(batch), total_chunks)
        progress = format_progress_bar(done_chunks, total_chunks)
        print(f"\r     💾 Salvando D&D 5e SRD (API) no ChromaDB: {progress}   ", end="", flush=True)
        vector_store.add_documents(batch, ids=batch_ids)
    print(f"\n     ✅ Open5e API indexada com sucesso ({total_chunks} chunks)!")
    return total_chunks


def get_indexed_stats(vector_store: Chroma) -> Tuple[Dict[str, int], Dict[str, int], int]:
    pages_by_source: Dict[str, Set[int]] = {}
    chunks_by_source: Dict[str, int] = {}
    special_prefixes = (
        "http://",
        "https://",
        "api:",
        FIVETOOLS_SOURCE_PREFIX,
        PF2ETOOLS_SOURCE_PREFIX,
        LANCER_SOURCE_PREFIX,
    )
    try:
        collection = vector_store._collection
        total_records = collection.count()
        page_size = 5000

        for offset in range(0, total_records, page_size):
            batch_data = collection.get(
                include=["metadatas"],
                limit=page_size,
                offset=offset,
            )
            metadatas = batch_data.get("metadatas") or []
            for meta in metadatas:
                if meta and "source" in meta:
                    raw_source = str(meta["source"]).strip()
                    source_name = (
                        raw_source
                        if raw_source.startswith(special_prefixes)
                        else Path(raw_source).name
                    )
                    page_num = meta.get("page", 0)
                    if source_name not in pages_by_source:
                        pages_by_source[source_name] = set()
                        chunks_by_source[source_name] = 0
                    chunks_by_source[source_name] += 1
                    if isinstance(page_num, int):
                        pages_by_source[source_name].add(page_num)

        page_counts = {src: len(pages) for src, pages in pages_by_source.items()}
        return page_counts, chunks_by_source, total_records
    except Exception as err:
        print(f"⚠️ Aviso ao consultar índice existente: {err}", file=sys.stderr)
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

    embeddings = build_embeddings()
    vector_store = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=str(chroma_directory),
    )

    page_counts, chunk_counts, total_chunks = get_indexed_stats(vector_store)
    db_size_mb = get_folder_size_mb(chroma_directory)

    if not page_counts:
        print("📭 Nenhuma fonte indexada até o momento.")
        print("=" * 70)
        return

    print(f"📚 Total de fontes indexadas: {len(page_counts)}")
    print(f"🧩 Total de chunks no banco : {total_chunks}")
    print(f"💿 Tamanho em disco         : {db_size_mb:.2f} MB\n")
    print(f"{'#':<4} {'Fonte (PDF / 5e.tools / PF2e / Lancer / SRD)':<46} {'Páginas':<9} {'Chunks':<8}")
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
    only_web: bool = False,
    reprocess: Optional[List[str]] = None,
) -> None:
    print("=" * 70)
    print("🔥 TableForge - Ingestão de Conhecimento para o Ignis")
    print("=" * 70)

    if reset and chroma_directory.exists():
        print(f"🗑️ Limpando banco vetorial existente em: {chroma_directory.resolve()}...")
        shutil.rmtree(chroma_directory)
        print("✅ Banco vetorial zerado com sucesso!\n")

    docs_directory.mkdir(parents=True, exist_ok=True)
    chroma_directory.mkdir(parents=True, exist_ok=True)

    print(f"🧠 Inicializando embeddings (EMBEDDINGS_PROVIDER={resolve_embeddings_provider()})...")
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

    indexed_page_counts, _, initial_total_chunks = get_indexed_stats(vector_store)
    indexed_sources_set = set(indexed_page_counts.keys())
    if indexed_page_counts:
        print(f"📚 Fontes já presentes no banco: {len(indexed_page_counts)} ({initial_total_chunks} chunks)")

    total_new_chunks = 0
    processed_books = 0
    skipped_count = 0
    failed_books: List[str] = []

    total_new_chunks += ingest_5etools_database(
        vector_store=vector_store,
        text_splitter=text_splitter,
        indexed_sources=indexed_sources_set,
        batch_size=batch_size,
    )

    total_new_chunks += ingest_pf2etools_database(
        vector_store=vector_store,
        text_splitter=text_splitter,
        indexed_sources=indexed_sources_set,
        batch_size=batch_size,
    )

    total_new_chunks += ingest_lancer_database(
        vector_store=vector_store,
        text_splitter=text_splitter,
        indexed_sources=indexed_sources_set,
        batch_size=batch_size,
    )

    total_new_chunks += ingest_open5e_free_api(
        vector_store=vector_store,
        text_splitter=text_splitter,
        indexed_sources=indexed_sources_set,
        batch_size=batch_size,
    )

    links_file = docs_directory / "links.txt"
    total_new_chunks += ingest_url_links(
        links_file=links_file,
        vector_store=vector_store,
        text_splitter=text_splitter,
        indexed_sources=indexed_sources_set,
        batch_size=batch_size,
    )

    if not only_web:
        pdf_files = sorted(docs_directory.glob("**/*.pdf"))
        total_files = len(pdf_files)
        print(f"\n📄 Arquivos PDF na pasta docs: {total_files}\n")

        for file_idx, pdf_path in enumerate(pdf_files, start=1):
            file_pct = (file_idx / total_files) * 100
            prefix = f"[{file_idx}/{total_files} - {file_pct:5.1f}%]"

            indexed_pages = indexed_page_counts.get(pdf_path.name, 0)
            total_pdf_pages = get_pdf_total_pages(pdf_path)

            reprocess_targets = {Path(name).name for name in (reprocess or [])}

            if indexed_pages > 0:
                is_incomplete_scan = (
                    total_pdf_pages is not None
                    and total_pdf_pages > 10
                    and (indexed_pages / total_pdf_pages) < 0.20
                )
                if pdf_path.name in reprocess_targets:
                    print(f"{prefix} 🔄 Reprocessando (--reprocess): {pdf_path.name}")
                    try:
                        vector_store._collection.delete(where={"source": pdf_path.name})
                    except Exception:
                        pass
                elif not is_incomplete_scan:
                    pages_label = f"{indexed_pages}/{total_pdf_pages}" if total_pdf_pages else str(indexed_pages)
                    print(f"{prefix} ⏭️ Pulando (já indexado: {pages_label} págs): {pdf_path.name}")
                    pdf_path.unlink(missing_ok=True)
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

                book_title = format_book_title(pdf_path.name)
                book_chunks, book_chunk_ids = split_documents_into_parent_child(
                    docs,
                    header_builder=lambda d: f"[Sistema/Livro: {book_title} | Página: {int(d.metadata.get('page', 0)) + 1}]\n",
                    source_override=pdf_path.name,
                )

                total_book_chunks = len(book_chunks)

                for batch_idx in range(0, total_book_chunks, batch_size):
                    batch = book_chunks[batch_idx : batch_idx + batch_size]
                    batch_ids = book_chunk_ids[batch_idx : batch_idx + batch_size]
                    done_chunks = min(batch_idx + len(batch), total_book_chunks)
                    save_progress = format_progress_bar(done_chunks, total_book_chunks)
                    print(
                        f"\r     💾 Salvando vetores no ChromaDB: {save_progress}   ",
                        end="",
                        flush=True,
                    )
                    vector_store.add_documents(batch, ids=batch_ids)
                print()

                total_new_chunks += total_book_chunks
                processed_books += 1
                pdf_path.unlink(missing_ok=True)
            except Exception as error:
                failed_books.append(pdf_path.name)
                print(f"\n❌ Erro ao ler {pdf_path.name}: {error}", file=sys.stderr)

    final_page_counts, _, final_total_chunks = get_indexed_stats(vector_store)
    db_size_mb = get_folder_size_mb(chroma_directory)

    print("\n" + "=" * 70)
    print("✨ RELATÓRIO FINAL DA FORJA DO IGNIS")
    print("=" * 70)
    print(f"  ✅ Livros PDF processados   : {processed_books}")
    print(f"  ⏭️ Livros PDF pulados       : {skipped_count}")
    print(f"  🧩 Novos chunks adicionados : {total_new_chunks}")
    print(f"  📚 Total de fontes no banco : {len(final_page_counts)}")
    print(f"  🧠 Total de chunks no banco : {final_total_chunks}")
    print(f"  💿 Tamanho do banco (disco) : {db_size_mb:.2f} MB")
    if failed_books:
        print(f"  ⚠️ PDFs sem texto extraído  : {len(failed_books)} ({', '.join(failed_books)})")
    print("=" * 70)


def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _find_service_account_json(base_dir: Path) -> Optional[Path]:
    env_path = os.getenv("FIREBASE_SERVICE_ACCOUNT_PATH", "").strip()
    if env_path and Path(env_path).is_file():
        return Path(env_path)

    direct_path = base_dir / "firebase-service-account.json"
    if direct_path.is_file():
        return direct_path

    search_dirs = [base_dir, Path.home() / "Downloads"]
    candidates: List[Path] = []
    for folder in search_dirs:
        if not folder.exists():
            continue
        for json_file in folder.glob("*.json"):
            if json_file.name in ("firebase.json", "package.json", "tsconfig.json"):
                continue
            try:
                content = json.loads(json_file.read_text(encoding="utf-8"))
                if (
                    isinstance(content, dict)
                    and content.get("type") == "service_account"
                    and "private_key" in content
                    and content.get("project_id") in ("tableforgeprod", "tableforgedev")
                ):
                    candidates.append(json_file)
            except Exception:
                continue

    if candidates:
        candidates.sort(key=lambda p: p.stat().st_mtime, reverse=True)
        return candidates[0]
    return None


def _get_gcp_access_token(sa_data: Dict[str, Any]) -> str:
    from cryptography.hazmat.primitives import hashes, serialization
    from cryptography.hazmat.primitives.asymmetric import padding

    now = int(time.time())
    header = {"alg": "RS256", "typ": "JWT"}
    payload = {
        "iss": sa_data["client_email"],
        "scope": "https://www.googleapis.com/auth/devstorage.read_write",
        "aud": sa_data.get("token_uri", "https://oauth2.googleapis.com/token"),
        "iat": now,
        "exp": now + 3600,
    }

    signing_input = (
        f"{_b64url_encode(json.dumps(header).encode('utf-8'))}."
        f"{_b64url_encode(json.dumps(payload).encode('utf-8'))}"
    ).encode("ascii")

    private_key = serialization.load_pem_private_key(
        sa_data["private_key"].encode("utf-8"),
        password=None,
    )
    signature = private_key.sign(signing_input, padding.PKCS1v15(), hashes.SHA256())
    jwt_assertion = f"{signing_input.decode('ascii')}.{_b64url_encode(signature)}"

    resp = requests.post(
        sa_data.get("token_uri", "https://oauth2.googleapis.com/token"),
        data={
            "grant_type": "urn:ietf:params:oauth:grant-type:jwt-bearer",
            "assertion": jwt_assertion,
        },
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["access_token"]


UPLOAD_CHUNK_BYTES = 64 * 1024 * 1024
UPLOAD_MAX_RETRIES = 10
UPLOAD_REQUEST_TIMEOUT = 300


def _md5_base64(file_path: Path) -> str:
    digest = hashlib.md5()
    with open(file_path, "rb") as file_stream:
        for block in iter(lambda: file_stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return base64.b64encode(digest.digest()).decode("ascii")


def _remote_object_matches(bucket_name: str, object_name: str, file_path: Path, access_token: str) -> bool:
    resp = requests.get(
        f"https://storage.googleapis.com/storage/v1/b/{bucket_name}/o/{quote(object_name, safe='')}",
        params={"fields": "size,md5Hash"},
        headers={"Authorization": f"Bearer {access_token}"},
        timeout=30,
    )
    if resp.status_code != 200:
        return False
    remote = resp.json()
    if int(remote.get("size", -1)) != file_path.stat().st_size:
        return False
    return remote.get("md5Hash") == _md5_base64(file_path)


def _start_resumable_upload(bucket_name: str, object_name: str, total_size: int, access_token: str) -> str:
    resp = requests.post(
        f"https://storage.googleapis.com/upload/storage/v1/b/{bucket_name}/o",
        params={"uploadType": "resumable", "name": object_name},
        headers={
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json; charset=UTF-8",
            "X-Upload-Content-Type": "application/octet-stream",
            "X-Upload-Content-Length": str(total_size),
        },
        data=b"{}",
        timeout=60,
    )
    resp.raise_for_status()
    return resp.headers["Location"]


def _query_resumable_offset(session_uri: str, total_size: int) -> Optional[int]:
    resp = requests.put(
        session_uri,
        headers={"Content-Range": f"bytes */{total_size}", "Content-Length": "0"},
        timeout=60,
    )
    if resp.status_code in (200, 201):
        return None
    if resp.status_code != 308:
        resp.raise_for_status()
        raise RuntimeError(f"status inesperado {resp.status_code} ao consultar o upload")
    range_header = resp.headers.get("Range")
    return int(range_header.split("-")[-1]) + 1 if range_header else 0


def _upload_file_resumable(bucket_name: str, object_name: str, file_path: Path, access_token: str, label: str = "") -> None:
    total_size = file_path.stat().st_size
    session_uri = _start_resumable_upload(bucket_name, object_name, total_size, access_token)
    offset = 0
    failures = 0
    total_mb = total_size / (1024 * 1024)
    with open(file_path, "rb") as file_stream:
        while offset < total_size:
            file_stream.seek(offset)
            chunk = file_stream.read(UPLOAD_CHUNK_BYTES)
            end = offset + len(chunk) - 1
            try:
                resp = requests.put(
                    session_uri,
                    headers={
                        "Content-Length": str(len(chunk)),
                        "Content-Range": f"bytes {offset}-{end}/{total_size}",
                    },
                    data=chunk,
                    timeout=UPLOAD_REQUEST_TIMEOUT,
                )
                if resp.status_code in (200, 201):
                    return
                if resp.status_code != 308:
                    resp.raise_for_status()
                    raise RuntimeError(f"status inesperado {resp.status_code} ao enviar o bloco")
                offset = end + 1
                failures = 0
                print(f"\r{label} {offset / (1024 * 1024):.0f}/{total_mb:.0f} MB", end="", flush=True)
            except Exception as err:
                failures += 1
                if failures > UPLOAD_MAX_RETRIES:
                    raise
                wait_seconds = min(2 ** failures, 60)
                print(f"\n  ⚠️ {err} — retomando em {wait_seconds}s (tentativa {failures}/{UPLOAD_MAX_RETRIES})", flush=True)
                time.sleep(wait_seconds)
                try:
                    resumed_offset = _query_resumable_offset(session_uri, total_size)
                except Exception:
                    continue
                if resumed_offset is None:
                    return
                offset = resumed_offset
    if _query_resumable_offset(session_uri, total_size) is not None:
        raise RuntimeError("o bucket não confirmou o fim do upload")


def upload_chroma_to_firebase(chroma_directory: Path, base_dir: Path) -> None:
    print("=" * 70)
    print("☁️  TableForge_Ignis - Sincronização do ChromaDB com Firebase Storage")
    print("=" * 70)

    if not chroma_directory.exists():
        print(f"⚠️ Pasta do banco vetorial não encontrada em: {chroma_directory.resolve()}")
        return

    sa_path = _find_service_account_json(base_dir)
    if sa_path is None:
        print(
            "⚠️ Arquivo JSON da Conta de Serviço do Firebase não encontrado!\n"
            "👉 Coloque o arquivo JSON que você baixou do Google Cloud na pasta:\n"
            f"   {base_dir / 'firebase-service-account.json'}\n"
            "   (ou mantenha-o na sua pasta Downloads) e rode o comando novamente."
        )
        return

    sa_data = json.loads(sa_path.read_text(encoding="utf-8"))
    project_id = sa_data.get("project_id", "tableforgeprod")
    bucket_name = os.getenv("FIREBASE_STORAGE_BUCKET", f"{project_id}.firebasestorage.app").strip()

    print(f"🔑 Conta de serviço detectada : {sa_path.name} ({sa_data.get('client_email')})")
    print(f"🪣 Bucket de destino          : gs://{bucket_name}/chroma_db/")

    try:
        access_token = _get_gcp_access_token(sa_data)
    except Exception as exc:
        print(f"❌ Falha ao autenticar no Google Cloud: {exc}")
        return

    files_to_upload = [f for f in chroma_directory.rglob("*") if f.is_file()]
    if not files_to_upload:
        print("⚠️ Nenhum arquivo encontrado dentro de chroma_db para enviar.")
        return

    total_bytes = sum(f.stat().st_size for f in files_to_upload)
    print(f"📦 Enviando {len(files_to_upload)} arquivo(s) ({total_bytes / (1024 * 1024):.2f} MB no total)...\n")

    uploaded_count = 0
    for idx, file_path in enumerate(files_to_upload, start=1):
        rel_path = file_path.relative_to(chroma_directory).as_posix()
        object_name = f"chroma_db/{rel_path}"
        size_mb = file_path.stat().st_size / (1024 * 1024)
        label = f"  [{idx}/{len(files_to_upload)}] ⬆️  Enviando {object_name} ({size_mb:.2f} MB)..."
        print(label, end="", flush=True)

        try:
            if _remote_object_matches(bucket_name, object_name, file_path, access_token):
                print(" ⏭️  Já está no bucket, pulando.")
                uploaded_count += 1
                continue
            _upload_file_resumable(bucket_name, object_name, file_path, access_token, label)
            print(f"\r{label} ✅ Concluído!{' ' * 16}")
            uploaded_count += 1
        except Exception as err:
            print(f" ❌ Falha no upload: {err}")

    print("\n" + "=" * 70)
    if uploaded_count == len(files_to_upload):
        print(f"🎉 Sucesso! Todos os {uploaded_count} arquivos do chroma_db estão salvos no Firebase Storage!")
    else:
        print(f"⚠️ Upload finalizado parcialmente ({uploaded_count}/{len(files_to_upload)} arquivos enviados).")
    print("=" * 70)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Script de ingestão de PDFs, Links e APIs para o TableForge_Ignis")
    parser.add_argument(
        "--reset",
        action="store_true",
        help="Apaga o banco vetorial existente antes de iniciar e reindexa tudo do zero",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Exibe a tabela de todas as fontes já indexadas no banco vetorial e encerra",
    )
    parser.add_argument(
        "--only-web",
        action="store_true",
        help="Processa apenas as bases web (5e.tools, Pf2eTools, Lancer, Open5e e docs/links.txt)",
    )
    parser.add_argument(
        "--upload-firebase",
        action="store_true",
        help="Envia toda a pasta chroma_db local diretamente para o Firebase Storage (tableforgeprod)",
    )
    parser.add_argument(
        "--reprocess",
        nargs="+",
        default=None,
        help="Nome(s) do(s) arquivo(s) PDF para reprocessar, substituindo a fonte existente no banco",
    )
    args = parser.parse_args()

    base_dir = Path(__file__).resolve().parent.parent
    default_docs = Path(os.getenv("DOCS_DIR", str(base_dir / "docs")))
    default_chroma = Path(os.getenv("CHROMA_DB_DIR", str(base_dir / "chroma_db")))
    collection = os.getenv("CHROMA_COLLECTION_NAME", "tableforge_rules")

    if args.status:
        show_database_status(default_chroma, collection)
    elif args.upload_firebase:
        upload_chroma_to_firebase(default_chroma, base_dir)
    else:
        run_ingestion(
            docs_directory=default_docs,
            chroma_directory=default_chroma,
            collection_name=collection,
            reset=args.reset,
            only_web=args.only_web,
            reprocess=args.reprocess,
        )
