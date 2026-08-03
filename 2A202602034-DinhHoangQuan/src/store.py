from __future__ import annotations

from datetime import date, datetime
from typing import Any, Callable

from .chunking import _dot
from .embeddings import _mock_embed
from .models import Document


def _chroma_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    """Convert YAML-derived metadata into types accepted by ChromaDB.

    PyYAML interprets unquoted ISO dates as ``datetime.date`` objects, while
    Chroma accepts only scalar JSON-like metadata.  Preserve useful scalar
    values and serialize dates (and any other unsupported values) safely.
    """
    normalized: dict[str, Any] = {}
    for key, value in metadata.items():
        if isinstance(value, (str, int, float, bool)) or value is None:
            normalized[key] = value
        elif isinstance(value, (date, datetime)):
            normalized[key] = value.isoformat()
        elif isinstance(value, list):
            normalized[key] = [
                item if isinstance(item, (str, int, float, bool)) else str(item)
                for item in value
            ]
        else:
            normalized[key] = str(value)
    return normalized


class EmbeddingStore:
    """
    A vector store for text chunks.

    Tries to use ChromaDB if available; falls back to an in-memory store.
    The embedding_fn parameter allows injection of mock embeddings for tests.
    """

    def __init__(
        self,
        collection_name: str = "documents",
        embedding_fn: Callable[[str], list[float]] | None = None,
    ) -> None:
        self._embedding_fn = embedding_fn or _mock_embed
        self._collection_name = collection_name
        self._use_chroma = False
        self._store: list[dict[str, Any]] = []
        self._collection = None
        self._next_index = 0

        try:
            import chromadb

            client = chromadb.Client()
            # Chroma's in-process client can retain collections between
            # EmbeddingStore instances.  A store is intentionally isolated in
            # this lab, so give its temporary collection an instance-specific
            # name rather than reusing stale records from another store.
            chroma_collection_name = f"{collection_name}_{id(self):x}"
            self._collection = client.get_or_create_collection(name=chroma_collection_name)
            self._use_chroma = True
        except Exception:
            self._use_chroma = False
            self._collection = None

    def _make_record(self, doc: Document) -> dict[str, Any]:
        metadata = _chroma_metadata(doc.metadata)
        metadata.setdefault("doc_id", doc.id)
        record = {
            # Chroma requires IDs to be unique.  The same source document may
            # be indexed more than once (and chunks share a document ID), so
            # use a monotonically increasing storage ID while retaining
            # doc_id in metadata for filtering and deletion.
            "id": f"{doc.id}::{self._next_index}",
            "content": doc.content,
            "metadata": metadata,
            "embedding": self._embedding_fn(doc.content),
        }
        self._next_index += 1
        return record

    def _search_records(self, query: str, records: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
        if top_k <= 0:
            return []
        query_embedding = self._embedding_fn(query)
        ranked = [
            {
                "id": record["id"],
                "content": record["content"],
                "metadata": dict(record["metadata"]),
                "score": _dot(query_embedding, record["embedding"]),
            }
            for record in records
        ]
        return sorted(ranked, key=lambda result: result["score"], reverse=True)[:top_k]

    def add_documents(self, docs: list[Document]) -> None:
        """
        Embed each document's content and store it.

        For ChromaDB: use collection.add(ids=[...], documents=[...], embeddings=[...])
        For in-memory: append dicts to self._store
        """
        records = [self._make_record(doc) for doc in docs]
        if not records:
            return
        if self._use_chroma and self._collection is not None:
            self._collection.add(
                ids=[record["id"] for record in records],
                documents=[record["content"] for record in records],
                metadatas=[record["metadata"] for record in records],
                embeddings=[record["embedding"] for record in records],
            )
        else:
            self._store.extend(records)

    def search(self, query: str, top_k: int = 5) -> list[dict[str, Any]]:
        """
        Find the top_k most similar documents to query.

        For in-memory: compute dot product of query embedding vs all stored embeddings.
        """
        if not self._use_chroma or self._collection is None:
            return self._search_records(query, self._store, top_k)
        if top_k <= 0 or self._collection.count() == 0:
            return []
        response = self._collection.query(
            query_embeddings=[self._embedding_fn(query)],
            n_results=min(top_k, self._collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        documents = response["documents"][0]
        metadatas = response["metadatas"][0]
        distances = response["distances"][0]
        ids = response["ids"][0]
        return [
            {"id": doc_id, "content": content, "metadata": metadata or {}, "score": -distance}
            for doc_id, content, metadata, distance in zip(ids, documents, metadatas, distances)
        ]

    def get_collection_size(self) -> int:
        """Return the total number of stored chunks."""
        if self._use_chroma and self._collection is not None:
            return self._collection.count()
        return len(self._store)

    def search_with_filter(self, query: str, top_k: int = 3, metadata_filter: dict = None) -> list[dict]:
        """
        Search with optional metadata pre-filtering.

        First filter stored chunks by metadata_filter, then run similarity search.
        """
        if not metadata_filter:
            return self.search(query, top_k)
        if not self._use_chroma or self._collection is None:
            matching = [
                record for record in self._store
                if all(record["metadata"].get(key) == value for key, value in metadata_filter.items())
            ]
            return self._search_records(query, matching, top_k)

        response = self._collection.get(where=metadata_filter, include=["documents", "metadatas", "embeddings"])
        records = [
            {"id": doc_id, "content": content, "metadata": metadata or {}, "embedding": embedding}
            for doc_id, content, metadata, embedding in zip(
                response["ids"], response["documents"], response["metadatas"], response["embeddings"]
            )
        ]
        return self._search_records(query, records, top_k)

    def delete_document(self, doc_id: str) -> bool:
        """
        Remove all chunks belonging to a document.

        Returns True if any chunks were removed, False otherwise.
        """
        if self._use_chroma and self._collection is not None:
            matches = self._collection.get(where={"doc_id": doc_id})
            if not matches["ids"]:
                return False
            self._collection.delete(ids=matches["ids"])
            return True

        original_size = len(self._store)
        self._store = [
            record for record in self._store
            if record["metadata"].get("doc_id") != doc_id
        ]
        return len(self._store) != original_size
