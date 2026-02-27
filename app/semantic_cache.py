"""Semantic cache: vectorize query, check ChromaDB cache; return cached result if distance < threshold."""
from __future__ import annotations

from typing import NamedTuple

from app.config import CACHE_DISTANCE_THRESHOLD
from app.vectorstore import get_cache_vectorstore


class CacheResult(NamedTuple):
    hit: bool
    answer: str | None
    distance: float | None


def semantic_cache_get(query: str, threshold: float | None = None) -> CacheResult:
    """
    Step 1: Vectorize the user query.
    Step 2: Query ChromaDB cache_collection (stored docs have page_content=query, metadata.answer=answer).
    Step 3: If distance < threshold (default 0.1), return stored result.
    Step 4: Otherwise return CacheResult(hit=False) so caller proceeds to Router.
    """
    threshold = threshold if threshold is not None else CACHE_DISTANCE_THRESHOLD
    vs = get_cache_vectorstore()
    results = vs.similarity_search_with_score(query, k=1)
    if not results:
        return CacheResult(hit=False, answer=None, distance=None)
    doc, score = results[0]
    # Chroma L2 distance: lower = more similar.
    distance = float(score)
    if distance < threshold:
        print(f"[Semantic Cache] The answer taken from the semantic cache: Semantic cache: query={query[:200]!r} -> hit=True, distance={distance:.4f}")
        answer = doc.metadata.get("answer") or doc.page_content
        return CacheResult(hit=True, answer=answer, distance=distance)
    return CacheResult(hit=False, answer=None, distance=distance)


def semantic_cache_set(query: str, answer: str) -> None:
    """Store query (searchable) and answer (in metadata) for semantic cache hits."""
    from langchain_core.documents import Document
    print(f"[Semantic Cache] The answer stored in the semantic cache: Semantic cache: query={query[:200]!r}.")
    vs = get_cache_vectorstore()
    doc = Document(page_content=query[:10000], metadata={"answer": answer})
    vs.add_documents([doc])


def semantic_cache_clear() -> None:
    """Clear the ChromaDB semantic_cache collection (all cached query→answer pairs)."""
    vs = get_cache_vectorstore()
    vs.reset_collection()
    print("[Semantic Cache] Cleared semantic_cache collection.")
