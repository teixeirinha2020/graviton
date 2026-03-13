"""Vector memory: ChromaDB-backed semantic search over embeddings."""

import numpy as np
from pathlib import Path


class VectorMemory:
    """ChromaDB wrapper for semantic similarity search."""

    def __init__(
        self,
        persist_dir: str | Path = "./data/processed/chroma",
        collection_name: str = "graviton_events",
    ):
        import chromadb

        self.persist_dir = Path(persist_dir)
        self.persist_dir.mkdir(parents=True, exist_ok=True)

        self.client = chromadb.PersistentClient(path=str(self.persist_dir))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def add(
        self,
        embedding: np.ndarray,
        doc_id: str,
        metadata: dict | None = None,
        document: str = "",
    ):
        """Add a single embedding with metadata."""
        self.collection.upsert(
            ids=[doc_id],
            embeddings=[embedding.tolist()],
            metadatas=[metadata or {}],
            documents=[document],
        )

    def add_batch(
        self,
        embeddings: list[np.ndarray],
        doc_ids: list[str],
        metadatas: list[dict] | None = None,
        documents: list[str] | None = None,
    ):
        """Add multiple embeddings efficiently."""
        self.collection.upsert(
            ids=doc_ids,
            embeddings=[e.tolist() for e in embeddings],
            metadatas=metadatas or [{} for _ in doc_ids],
            documents=documents or ["" for _ in doc_ids],
        )

    def query(
        self,
        query_embedding: np.ndarray,
        top_k: int = 5,
        where: dict | None = None,
    ) -> list[dict]:
        """
        Find the most similar stored embeddings.

        Returns:
            List of dicts with keys: id, distance, metadata, document.
        """
        kwargs = {
            "query_embeddings": [query_embedding.tolist()],
            "n_results": top_k,
        }
        if where:
            kwargs["where"] = where

        results = self.collection.query(**kwargs)

        items = []
        for i in range(len(results["ids"][0])):
            items.append({
                "id": results["ids"][0][i],
                "distance": results["distances"][0][i] if results["distances"] else None,
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "document": results["documents"][0][i] if results["documents"] else "",
            })
        return items

    def count(self) -> int:
        """Return total number of stored embeddings."""
        return self.collection.count()
