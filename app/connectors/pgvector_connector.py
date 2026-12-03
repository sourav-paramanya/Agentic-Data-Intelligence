"""PostgreSQL + pgvector connector supporting hybrid dense + tsvector RRF search."""

import json

import psycopg
from pgvector.psycopg import register_vector

from app.connectors.base import BaseVectorConnector, VectorChunk, VectorSearchHit
from app.core.logging import get_logger

logger = get_logger(__name__)


def _to_psycopg_dsn(uri: str) -> str:
    """Strip SQLAlchemy '+psycopg' driver prefix for direct psycopg3 connections."""
    return uri.replace("postgresql+psycopg://", "postgresql://")


class PgVectorConnector(BaseVectorConnector):
    """PostgreSQL + pgvector adapter combining HNSW dense search and GIN tsvector FTS."""

    def __init__(self, database_uri: str, table_name: str = "vector_chunks") -> None:
        self._dsn = _to_psycopg_dsn(database_uri)
        self._table = table_name

    def _connect(self) -> psycopg.Connection:
        conn = psycopg.connect(self._dsn, autocommit=True)
        register_vector(conn)
        return conn

    def healthcheck(self) -> bool:
        try:
            with psycopg.connect(self._dsn) as conn:
                conn.execute("SELECT 1")
            return True
        except Exception as exc:
            logger.error("pgvector_healthcheck_failed", error=str(exc))
            return False

    def ensure_collection(self, embedding_dim: int) -> None:
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            conn.execute("CREATE EXTENSION IF NOT EXISTS vector")
            conn.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self._table} (
                    chunk_id UUID PRIMARY KEY,
                    doc_id VARCHAR(64) NOT NULL,
                    doc_name VARCHAR(255) NOT NULL,
                    page_number INT NOT NULL,
                    chunk_index INT NOT NULL,
                    content TEXT NOT NULL,
                    file_hash CHAR(64) NOT NULL,
                    metadata JSONB NOT NULL DEFAULT '{{}}'::jsonb,
                    embedding VECTOR({int(embedding_dim)}) NOT NULL,
                    fts TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', content)) STORED
                )
                """
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self._table}_doc_id ON {self._table} (doc_id)"
            )
            conn.execute(
                f"CREATE INDEX IF NOT EXISTS idx_{self._table}_fts ON {self._table} USING GIN (fts)"
            )
            conn.execute(
                f"""
                CREATE INDEX IF NOT EXISTS idx_{self._table}_emb
                ON {self._table} USING hnsw (embedding vector_cosine_ops)
                """
            )

    def upsert_chunks(self, chunks: list[VectorChunk]) -> int:
        if not chunks:
            return 0
        sql = f"""
            INSERT INTO {self._table} (
                chunk_id, doc_id, doc_name, page_number, chunk_index,
                content, file_hash, metadata, embedding
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
            ON CONFLICT (chunk_id) DO UPDATE SET
                content = EXCLUDED.content,
                file_hash = EXCLUDED.file_hash,
                metadata = EXCLUDED.metadata,
                embedding = EXCLUDED.embedding
        """
        with self._connect() as conn:
            with conn.cursor() as cur:
                for c in chunks:
                    cur.execute(
                        sql,
                        (
                            c.chunk_id,
                            c.doc_id,
                            c.doc_name,
                            c.page_number,
                            c.chunk_index,
                            c.content,
                            c.file_hash,
                            json.dumps(c.metadata),
                            c.embedding,
                        ),
                    )
        return len(chunks)

    def delete_by_doc_id(self, doc_id: str) -> None:
        with psycopg.connect(self._dsn, autocommit=True) as conn:
            conn.execute(f"DELETE FROM {self._table} WHERE doc_id = %s", (doc_id,))

    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 8,
        doc_names: list[str] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> list[VectorSearchHit]:
        filter_clause = "AND doc_name = ANY(%s)" if doc_names else ""
        candidate_limit = top_k * 3

        dense_sql = f"""
            SELECT chunk_id::text, doc_id, doc_name, page_number, chunk_index, content, metadata,
                   1 - (embedding <=> %s::vector) AS score
            FROM {self._table}
            WHERE 1=1 {filter_clause}
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """
        fts_sql = f"""
            SELECT chunk_id::text, doc_id, doc_name, page_number, chunk_index, content, metadata,
                   ts_rank_cd(fts, websearch_to_tsquery('english', %s)) AS score
            FROM {self._table}
            WHERE fts @@ websearch_to_tsquery('english', %s) {filter_clause}
            ORDER BY score DESC
            LIMIT %s
        """

        with self._connect() as conn:
            with conn.cursor() as cur:
                dense_params = (
                    [query_embedding, doc_names, query_embedding, candidate_limit]
                    if doc_names
                    else [query_embedding, query_embedding, candidate_limit]
                )
                cur.execute(dense_sql, dense_params)
                dense_rows = cur.fetchall()

                fts_params = (
                    [query_text, query_text, doc_names, candidate_limit]
                    if doc_names
                    else [query_text, query_text, candidate_limit]
                )
                cur.execute(fts_sql, fts_params)
                fts_rows = cur.fetchall()

        # Reciprocal Rank Fusion (k=60)
        rrf_scores: dict[str, float] = {}
        row_map: dict[str, tuple] = {}
        for rank, row in enumerate(dense_rows, start=1):
            cid = row[0]
            row_map[cid] = row
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)
        for rank, row in enumerate(fts_rows, start=1):
            cid = row[0]
            row_map[cid] = row
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + 1.0 / (60 + rank)

        ranked_ids = sorted(rrf_scores, key=lambda k: rrf_scores[k], reverse=True)[:top_k]
        return [
            VectorSearchHit(
                chunk_id=cid,
                doc_id=row_map[cid][1],
                doc_name=row_map[cid][2],
                page_number=int(row_map[cid][3]),
                chunk_index=int(row_map[cid][4]),
                content=row_map[cid][5],
                score=rrf_scores[cid],
                metadata=row_map[cid][6] or {},
            )
            for cid in ranked_ids
        ]

    def close(self) -> None:
        return None
