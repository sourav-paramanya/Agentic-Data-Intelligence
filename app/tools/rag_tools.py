"""Pure-Python Hybrid RAG tools: search_documents and fetch_document_section."""

import json
import re

from langchain_core.tools import BaseTool, tool
from sqlalchemy import select
from sqlalchemy.engine import Engine

from app.connectors.registry import ConnectorRegistry
from app.sync.doc_ingestor import BaseEmbedder, compute_sparse_vector
from app.sync.schema_init import document_pages_table, document_registry_table
from app.tools.schemas import FetchDocumentSectionInput, SearchDocumentsInput

_WORD_RE = re.compile(r"[a-z0-9]{2,}")


def _rerank_hits(query: str, hits: list, top_k: int) -> list:
    """Combine RRF score with exact query-term overlap for deterministic reranking."""
    q_terms = set(_WORD_RE.findall(query.lower()))
    if not q_terms or not hits:
        return hits[:top_k]

    scored = []
    for hit in hits:
        c_terms = set(_WORD_RE.findall(hit.content.lower()))
        overlap = len(q_terms & c_terms) / len(q_terms)
        combined = hit.score + 0.25 * overlap
        scored.append((combined, hit))

    scored.sort(key=lambda item: item[0], reverse=True)
    return [h for _, h in scored[:top_k]]


def make_rag_tools(
    app_engine: Engine,
    registry: ConnectorRegistry,
    embedder: BaseEmbedder,
) -> list[BaseTool]:
    """Create Hybrid RAG tools bound to Vector DB, embedder, and document_pages."""

    @tool("search_documents", args_schema=SearchDocumentsInput)
    def search_documents(
        query: str,
        doc_names: list[str] | None = None,
        top_k: int = 5,
    ) -> str:
        """Hybrid search (dense + sparse/FTS + reranker) returning chunks with citations."""
        try:
            q_emb = embedder.embed_query(query)
            sparse_idx, sparse_val = compute_sparse_vector(query)
            raw_hits = registry.vector.hybrid_search(
                query_text=query,
                query_embedding=q_emb,
                top_k=max(top_k * 2, 10),
                doc_names=doc_names,
                sparse_indices=sparse_idx,
                sparse_values=sparse_val,
            )
            reranked = _rerank_hits(query, raw_hits, top_k=top_k)
            if not reranked:
                return "No matching document chunks found."

            return json.dumps(
                [
                    {
                        "doc_id": h.doc_id,
                        "doc_name": h.doc_name,
                        "page_number": h.page_number,
                        "score": round(float(h.score), 4),
                        "content": h.content,
                    }
                    for h in reranked
                ],
                indent=2,
            )
        except Exception as exc:
            return f"Tool error in search_documents: {exc}"

    @tool("fetch_document_section", args_schema=FetchDocumentSectionInput)
    def fetch_document_section(
        doc_id: str,
        start_page: int = 1,
        end_page: int = 3,
    ) -> str:
        """Fetch full text for a page range of a document when a chunk needs more context."""
        try:
            if end_page < start_page:
                end_page = start_page
            if end_page - start_page > 10:
                end_page = start_page + 10

            with app_engine.connect() as conn:
                doc_row = conn.execute(
                    select(document_registry_table.c.file_name).where(
                        document_registry_table.c.doc_id == doc_id
                    )
                ).first()
                pages = conn.execute(
                    select(
                        document_pages_table.c.page_number,
                        document_pages_table.c.raw_text,
                    )
                    .where(document_pages_table.c.doc_id == doc_id)
                    .where(document_pages_table.c.page_number >= start_page)
                    .where(document_pages_table.c.page_number <= end_page)
                    .order_by(document_pages_table.c.page_number)
                ).fetchall()

            if not pages:
                return f"No pages found for doc_id='{doc_id}' in range {start_page}-{end_page}."

            return json.dumps(
                {
                    "doc_id": doc_id,
                    "doc_name": doc_row[0] if doc_row else doc_id,
                    "pages": [{"page_number": p[0], "text": p[1]} for p in pages],
                },
                indent=2,
            )
        except Exception as exc:
            return f"Tool error in fetch_document_section: {exc}"

    return [search_documents, fetch_document_section]
