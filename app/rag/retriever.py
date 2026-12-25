"""Policy document retriever returning grounded passages and explicit source citations."""

from dataclasses import dataclass

from app.config import get_settings
from app.rag.ingest import get_chroma_collection, ingest_documents


@dataclass(frozen=True)
class RetrievedPassage:
    """Single retrieved policy passage with metadata."""

    source: str
    section: str
    content: str
    distance: float | None = None


def retrieve_policy_context(
    query: str,
    top_k: int = 4,
    persist_dir: str | None = None,
    max_distance: float | None = None,
) -> tuple[str, list[str]]:
    """Query Chroma for policy passages, applying distance cutoff, and return context + citations."""
    collection = get_chroma_collection(persist_dir=persist_dir)
    if collection.count() == 0:
        ingest_documents(persist_dir=persist_dir)

    count = collection.count()
    if count == 0:
        return "No policy documents are currently indexed.", []

    threshold = get_settings().rag_max_distance if max_distance is None else max_distance
    n_results = min(top_k, count)
    results = collection.query(query_texts=[query], n_results=n_results)

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    distances = results.get("distances", [[]])[0]

    passages: list[RetrievedPassage] = []
    sources: list[str] = []
    for idx, doc in enumerate(docs):
        dist = float(distances[idx]) if idx < len(distances) else None
        if threshold is not None and dist is not None and dist > threshold:
            continue
        meta = metas[idx] if idx < len(metas) else {}
        source = str(meta.get("source", "unknown"))
        section = str(meta.get("section", "General"))
        passages.append(RetrievedPassage(source=source, section=section, content=doc, distance=dist))
        citation = f"{source} ({section})"
        if citation not in sources:
            sources.append(citation)

    if not passages:
        return "No strongly matching policy section was found for that query.", []

    formatted_blocks = [
        f"[Source: {p.source} | Section: {p.section}]\n{p.content}"
        for p in passages
    ]
    return "\n\n---\n\n".join(formatted_blocks), sources
