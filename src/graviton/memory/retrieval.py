"""Retrieval: combine structured search + semantic search to answer queries."""

from graviton.memory.store import EventStore
from graviton.memory.vectors import VectorMemory
from graviton.perception.embedder import Embedder


class Retriever:
    """Combines event store queries with semantic vector search."""

    def __init__(
        self,
        event_store: EventStore,
        vector_memory: VectorMemory,
        embedder: Embedder,
        top_k: int = 5,
    ):
        self.event_store = event_store
        self.vector_memory = vector_memory
        self.embedder = embedder
        self.top_k = top_k

    def query(self, question: str, top_k: int | None = None) -> list[dict]:
        """
        Answer a natural language query using semantic search.

        Args:
            question: Natural language question (e.g., "where are my keys?")
            top_k: Number of results to return.

        Returns:
            List of matching results with metadata and relevance scores.
        """
        k = top_k or self.top_k
        query_emb = self.embedder.embed_text(question)
        results = self.vector_memory.query(query_emb, top_k=k)
        return results

    def search_objects(self, label: str, min_confidence: float = 0.4) -> list:
        """Search for specific objects by label in the structured store."""
        return self.event_store.search(
            event_type="detection",
            label=label,
            min_confidence=min_confidence,
        )

    def search_text(self, query: str) -> list:
        """Search for OCR-detected text."""
        return self.event_store.search(event_type="text", label=query)

    def get_timeline(
        self,
        time_start: float | None = None,
        time_end: float | None = None,
        limit: int = 100,
    ) -> list:
        """Get a chronological timeline of events."""
        return self.event_store.search(
            time_start=time_start,
            time_end=time_end,
            limit=limit,
        )
