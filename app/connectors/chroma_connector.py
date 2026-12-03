"""ChromaDB vector database connector supporting dense + lexical RRF hybrid search."""

import re
from typing import Any

import chromadb

from app.connectors.base import BaseVectorConnector, VectorChunk, VectorSearchHit
from app.core.logging import get_logger

logger = get_logger(__name__)

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


class ChromaVectorConnector(BaseVectorConnector):
    """ChromaDB adapter supporting in-memory, local persistent, and HTTP client modes."""

    def __init__(
        self,
        collection_name: str,
        persist_dir: str | None = "./data/chroma",
        host: str | None = None,
        port: int = 8001,
        in_memory: bool = False,
    ) -> None:
        self._collection_name = collection_name
        if in_memory:
            self._client = chromadb.EphemeralClient()
        elif host:
            self._client = chromadb.HttpClient(host=host, port=port)
        else:
            self._client = chromadb.PersistentClient(path=persist_dir or "./data/chroma")
        self._collection: Any = None

    def _get_collection(self) -> Any:
        if self._collection is None:
            self._collection = self._client.get_or_create_collection(
                name=self._collection_name,
                metadata={"hnsw:space": "cosine"},
            )
        return self._collection

    def healthcheck(self) -> bool:
        try:
            self._client.heartbeat()
            return True
        except Exception as exc:
            logger.error("chroma_healthcheck_failed", error=str(exc))
            return False

    def ensure_collection(self, embedding_dim: int) -> None:
        self._get_collection()

    def upsert_chunks(self, chunks: list[VectorChunk]) -> int:
        if not chunks:
            return 0
        collection = self._get_collection()
        collection.upsert(
            ids=[c.chunk_id for c in chunks],
            embeddings=[c.embedding for c in chunks],
            documents=[c.content for c in chunks],
            metadatas=[
                {
                    "doc_id": c.doc_id,
                    "doc_name": c.doc_name,
                    "page_number": int(c.page_number),
                    "chunk_index": int(c.chunk_index),
                    "file_hash": c.file_hash,
                    **{
                        k: str(v)
                        for k, v in c.metadata.items()
                        if isinstance(v, (str, int, float, bool))
                    },
                }
                for c in chunks
            ],
        )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        collection = self._get_collection()
        collection.delete(where={"doc_id": doc_id})

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 8,
        doc_names: list[str] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> list[VectorSearchHit]:
        collection = self._get_collection()
        total_count = collection.count()
        if total_count == 0:
            return []

        where_filter: dict[str, Any] | None = None
        if doc_names:
            where_filter = (
                {"doc_name": doc_names[0]}
                if len(doc_names) == 1
                else {"doc_name": {"$in": doc_names}}
            )

        n_results = min(max(top_k * 3, top_k), total_count)
        dense_res = collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
            include=["documents", "metadatas", "distances"],
        )

        ids = (dense_res.get("ids") or [[]])[0]
        docs = (dense_res.get("documents") or [[]])[0]
        metas = (dense_res.get("metadatas") or [[]])[0]
        distances = (dense_res.get("distances") or [[]])[0]

        if not ids:
            return []

        # Lexical scoring over candidate pool for RRF fusion
        q_terms = set(_WORD_RE.findall(query_text.lower()))
        lexical_scores: list[tuple[str, float]] = []
        hit_map: dict[str, VectorSearchHit] = {}

        for rank, (cid, doc_txt, meta, dist) in enumerate(
            zip(ids, docs, metas, distances, strict=False), start=1
        ):
            meta_dict = meta or {}
            cosine_sim = max(0.0, 1.0 - float(dist))
            hit_map[cid] = VectorSearchHit(
                chunk_id=str(cid),
                doc_id=str(meta_dict.get("doc_id", "")),
                doc_name=str(meta_dict.get("doc_name", "")),
                page_number=int(meta_dict.get("page_number", 1)),
                chunk_index=int(meta_dict.get("chunk_index", 0)),
                content=doc_txt or "",
                score=cosine_sim,
                metadata={
                    k: v
                    for k, v in meta_dict.items()
                    if k not in ("doc_id", "doc_name", "page_number", "chunk_index", "file_hash")
                },
            )
            c_terms = set(_WORD_RE.findall((doc_txt or "").lower()))
            overlap = (len(q_terms & c_terms) / len(q_terms)) if q_terms else 0.0
            lexical_scores.append((str(cid), overlap))

        lexical_scores.sort(key=lambda item: item[1], reverse=True)

        # Reciprocal Rank Fusion (k=60)
        rrf_scores: dict[str, float] = {}
        for rank, cid in enumerate(ids, start=1):
            rrf_scores[str(cid)] = rrf_scores.get(str(cid), 0.0) + 1.0 / (60 + rank)
        for rank, (cid, lex_score) in enumerate(lexical_scores, start=1):
            if lex_score > 0:
                rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)

        ranked_ids = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        results: list[VectorSearchHit] = []
        for cid in ranked_ids:
            hit = hit_map[cid]
            hit.score = rrf_scores[cid]
            results.append(hit)
        return results

    def close(self) -> None:
        self._collection = None
