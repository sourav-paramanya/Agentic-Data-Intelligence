"""Unit tests for Phase 1 config, SQL connector, ChromaDB in-memory connector, and DataFrame cache."""

import sqlite3
import time
import uuid
from pathlib import Path

import pandas as pd
import pytest

from app.connectors.base import VectorChunk
from app.connectors.cache import InMemoryDataFrameCache
from app.connectors.chroma_connector import ChromaVectorConnector
from app.connectors.sql_connector import SQLAlchemyConnector
from app.core.config import Settings
from app.core.security import SQLSecurityError


@pytest.fixture()
def sample_sqlite_db(tmp_path: Path) -> str:
    db_path = tmp_path / "analytics.db"
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            region TEXT NOT NULL
        );
        CREATE TABLE orders (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );
        INSERT INTO customers VALUES (1, 'Alice', 'NA'), (2, 'Bob', 'EU');
        INSERT INTO orders VALUES (10, 1, 120.5), (11, 1, 80.0), (12, 2, 200.0), (13, 2, 50.0);
        """
    )
    conn.close()
    return f"sqlite:///{db_path.as_posix()}"


def test_settings_defaults() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.VECTOR_DB_PROVIDER in ("chroma", "pgvector")
    assert cfg.SQL_QUERY_TIMEOUT_SEC == 15
    assert cfg.MAX_SQL_ROWS == 50_000


def test_sql_connector_introspect_and_read_only(sample_sqlite_db: str) -> None:
    connector = SQLAlchemyConnector(sample_sqlite_db)
    try:
        assert connector.dialect == "sqlite"
        assert connector.healthcheck() is True

        tables = connector.introspect_tables(sample_rows=3)
        by_name = {t.table_name: t for t in tables}
        assert set(by_name) == {"customers", "orders"}
        assert len(by_name["orders"].sample_rows) == 3
        assert by_name["orders"].row_count_approx == 4
        assert any(fk.referred_table == "customers" for fk in by_name["orders"].foreign_keys)

        df, truncated = connector.execute_read_only(
            "SELECT c.region, SUM(o.amount) AS total "
            "FROM orders o JOIN customers c ON o.customer_id = c.id "
            "GROUP BY c.region ORDER BY c.region"
        )
        assert truncated is False
        assert list(df.columns) == ["region", "total"]
        assert df.to_dict(orient="records") == [
            {"region": "EU", "total": 250.0},
            {"region": "NA", "total": 200.5},
        ]

        df_limited, truncated_flag = connector.execute_read_only(
            "SELECT * FROM orders", max_rows=2
        )
        assert truncated_flag is True
        assert len(df_limited) == 2

        with pytest.raises(SQLSecurityError):
            connector.execute_read_only("DELETE FROM orders")
    finally:
        connector.close()


def test_dataframe_cache_put_get_ttl() -> None:
    cache = InMemoryDataFrameCache(max_entries=2)
    df1 = pd.DataFrame({"a": [1, 2]})
    df2 = pd.DataFrame({"b": [3, 4]})
    df3 = pd.DataFrame({"c": [5, 6]})

    id1 = cache.put(df1, ttl_sec=60)
    id2 = cache.put(df2, ttl_sec=60)
    assert cache.get(id1) is not None
    # Inserting 3rd evicts LRU (id2)
    id3 = cache.put(df3, ttl_sec=60)
    assert cache.get(id2) is None
    assert cache.get(id3) is not None

    # TTL expiration
    id_exp = cache.put(df1, ttl_sec=0)
    time.sleep(0.02)
    assert cache.get(id_exp) is None


def test_chroma_in_memory_hybrid_upsert_search_delete() -> None:
    chroma = ChromaVectorConnector(
        collection_name="test_collection",
        in_memory=True,
    )
    try:
        assert chroma.healthcheck() is True
        chroma.ensure_collection(embedding_dim=4)

        chunk_a = VectorChunk(
            chunk_id=str(uuid.uuid4()),
            doc_id="doc_1",
            doc_name="policy.pdf",
            page_number=2,
            chunk_index=0,
            content="Enterprise discount policy allows up to 15% off annual contracts.",
            file_hash="abc123",
            embedding=[0.9, 0.1, 0.0, 0.0],
            sparse_indices=[10, 42],
            sparse_values=[1.0, 0.8],
        )
        chunk_b = VectorChunk(
            chunk_id=str(uuid.uuid4()),
            doc_id="doc_2",
            doc_name="handbook.docx",
            page_number=1,
            chunk_index=0,
            content="Onboarding checklist for new engineering hires.",
            file_hash="def456",
            embedding=[0.0, 0.1, 0.9, 0.0],
            sparse_indices=[99],
            sparse_values=[1.0],
        )

        assert chroma.upsert_chunks([chunk_a, chunk_b]) == 2

        hits = chroma.hybrid_search(
            query_text="discount policy",
            query_embedding=[0.95, 0.05, 0.0, 0.0],
            top_k=2,
            sparse_indices=[10, 42],
            sparse_values=[1.0, 0.9],
        )
        assert len(hits) >= 1
        assert hits[0].doc_id == "doc_1"
        assert hits[0].page_number == 2

        chroma.delete_by_doc_id("doc_1")
        hits_after = chroma.hybrid_search(
            query_text="discount policy",
            query_embedding=[0.95, 0.05, 0.0, 0.0],
            top_k=2,
        )
        assert all(h.doc_id != "doc_1" for h in hits_after)
    finally:
        chroma.close()
