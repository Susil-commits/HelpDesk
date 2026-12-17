"""Ingest HR and IT policy markdown documents into a persistent Chroma collection."""

from dataclasses import dataclass
import logging
from pathlib import Path
import re

import chromadb
from chromadb.utils.embedding_functions import DefaultEmbeddingFunction

from app.config import get_settings

logger = logging.getLogger("app.rag.ingest")


@dataclass(frozen=True)
class PolicyChunk:
    """Single policy chunk with source metadata for grounded citations."""

    chunk_id: str
    text: str
    source: str
    section: str


def _split_markdown_by_section(text: str, source_name: str, max_chars: int = 900) -> list[PolicyChunk]:
    """Split markdown document on '##' headers, sub-chunking long sections safely."""
    lines = text.splitlines()
    doc_title = source_name
    sections: list[tuple[str, list[str]]] = []
    current_section = "Overview"
    current_lines: list[str] = []

    for line in lines:
        if line.startswith("# "):
            doc_title = line[2:].strip()
            continue
        if line.startswith("## "):
            if current_lines:
                sections.append((current_section, current_lines))
            current_section = line[3:].strip()
            current_lines = [line]
        else:
            current_lines.append(line)

    if current_lines:
        sections.append((current_section, current_lines))

    chunks: list[PolicyChunk] = []
    for sec_idx, (section_title, sec_lines) in enumerate(sections):
        body = "\n".join(sec_lines).strip()
        if not body or body == "---":
            continue

        # Remove trailing horizontal rules
        body = re.sub(r"\n+---\s*$", "", body).strip()
        if len(body) <= max_chars:
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{source_name}::sec{sec_idx}::0",
                    text=f"{doc_title} — {section_title}\n\n{body}",
                    source=source_name,
                    section=section_title,
                )
            )
            continue

        # Split long sections on paragraph boundaries
        paragraphs = [p.strip() for p in body.split("\n\n") if p.strip()]
        buf = ""
        part_idx = 0
        for para in paragraphs:
            candidate = f"{buf}\n\n{para}".strip() if buf else para
            if len(candidate) > max_chars and buf:
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{source_name}::sec{sec_idx}::{part_idx}",
                        text=f"{doc_title} — {section_title}\n\n{buf}",
                        source=source_name,
                        section=section_title,
                    )
                )
                part_idx += 1
                buf = para
            else:
                buf = candidate
        if buf:
            chunks.append(
                PolicyChunk(
                    chunk_id=f"{source_name}::sec{sec_idx}::{part_idx}",
                    text=f"{doc_title} — {section_title}\n\n{buf}",
                    source=source_name,
                    section=section_title,
                )
            )

    return chunks


def get_chroma_collection(persist_dir: str | None = None):
    """Return (or create) the Chroma collection using local ONNX all-MiniLM-L6-v2 embeddings."""
    settings = get_settings()
    target_dir = persist_dir or settings.chroma_persist_dir
    Path(target_dir).mkdir(parents=True, exist_ok=True)
    client = chromadb.PersistentClient(path=target_dir)
    embedding_fn = DefaultEmbeddingFunction()
    return client.get_or_create_collection(
        name=settings.chroma_collection_name,
        embedding_function=embedding_fn,
    )


def _extract_pdf_chunks(path: Path, max_chars: int = 900) -> list[PolicyChunk]:
    """Extract per-page chunks from a PDF policy document using pypdf."""
    try:
        from pypdf import PdfReader
    except ImportError:
        logger.warning("Skipping PDF %s: pypdf is not installed.", path.name)
        return []

    reader = PdfReader(str(path))
    chunks: list[PolicyChunk] = []
    for page_idx, page in enumerate(reader.pages, start=1):
        raw = (page.extract_text() or "").strip()
        if not raw:
            continue
        for start in range(0, len(raw), max_chars):
            snippet = raw[start : start + max_chars].strip()
            if snippet:
                chunks.append(
                    PolicyChunk(
                        chunk_id=f"{path.name}::p{page_idx}::{start}",
                        text=f"{path.name} — Page {page_idx}\n\n{snippet}",
                        source=path.name,
                        section=f"Page {page_idx}",
                    )
                )
    return chunks


def ingest_documents(
    data_dir: Path | None = None,
    persist_dir: str | None = None,
    force: bool = False,
) -> int:
    """Load markdown and PDF policy files from data_dir and upsert chunks into Chroma."""
    settings = get_settings()
    src_dir = data_dir or settings.data_dir
    collection = get_chroma_collection(persist_dir=persist_dir)

    if not force and collection.count() > 0:
        logger.info("Chroma collection already populated (%d chunks).", collection.count())
        return collection.count()

    md_files = sorted(src_dir.glob("*.md"))
    pdf_files = sorted(src_dir.glob("*.pdf"))
    if not md_files and not pdf_files:
        logger.warning("No markdown or PDF policy files found in %s", src_dir)
        return 0

    all_chunks: list[PolicyChunk] = []
    for path in md_files:
        text = path.read_text(encoding="utf-8")
        all_chunks.extend(_split_markdown_by_section(text, path.name))
    for path in pdf_files:
        all_chunks.extend(_extract_pdf_chunks(path))

    if not all_chunks:
        return 0

    collection.upsert(
        ids=[c.chunk_id for c in all_chunks],
        documents=[c.text for c in all_chunks],
        metadatas=[{"source": c.source, "section": c.section} for c in all_chunks],
    )
    logger.info(
        "Ingested %d policy chunks from %d files.",
        len(all_chunks),
        len(md_files) + len(pdf_files),
    )
    return len(all_chunks)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    count = ingest_documents(force=True)
    print(f"Indexed {count} policy chunks into Chroma.")
