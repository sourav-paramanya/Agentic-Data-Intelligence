"""Integration tests for Phase 2 bootstrap, health, SQL introspection, and SHA-256 sync."""

import sqlite3
import time
from pathlib import Path

import pymupdf
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app.connectors.cache import InMemoryDataFrameCache
from app.connectors.chroma_connector import ChromaVectorConnector
from app.connectors.registry import ConnectorRegistry
from app.connectors.sql_connector import SQLAlchemyConnector
from app.core.config import Settings
from app.main import create_app
from app.sync.doc_ingestor import BaseEmbedder
from app.sync.schema_init import (
    document_pages_table,
    document_registry_table,
    sql_schema_cache_table,
)


class DummyEmbedder(BaseEmbedder):
    """Deterministic 64-dim embedder for fast offline integration testing."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        vec = [0.0] * 64
        for idx, ch in enumerate(text.encode("utf-8")):
            vec[idx % 64] += (ch % 31) / 31.0
        norm = sum(v * v for v in vec) ** 0.5 or 1.0
        return [v / norm for v in vec]


@pytest.fixture()
def phase2_env(tmp_path: Path):
    app_db_path = tmp_path / "app_state.db"
    biz_db_path = tmp_path / "business.db"
    docs_dir = tmp_path / "docs"
    docs_dir.mkdir(parents=True, exist_ok=True)

    # Seed business SQLite DB
    conn = sqlite3.connect(biz_db_path)
    conn.executescript(
        """
        CREATE TABLE customers (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            segment TEXT NOT NULL
        );
        CREATE TABLE invoices (
            id INTEGER PRIMARY KEY,
            customer_id INTEGER NOT NULL,
            amount REAL NOT NULL,
            FOREIGN KEY (customer_id) REFERENCES customers(id)
        );
        INSERT INTO customers VALUES (1, 'Acme', 'Enterprise'), (2, 'Beta', 'SMB');
        INSERT INTO invoices VALUES
            (100, 1, 5000.0), (101, 1, 2500.0), (102, 2, 300.0), (103, 2, 450.0);
        """
    )
    conn.close()

    # Seed a TXT document and a 2-page PDF document
    txt_file = docs_dir / "discount_policy.txt"
    txt_file.write_text(
        "Enterprise customers receive up to 15% annual discount on multi-year contracts.",
        encoding="utf-8",
    )

    pdf_file = docs_dir / "handbook.pdf"
    doc = pymupdf.open()
    page1 = doc.new_page()
    page1.insert_text((72, 72), "Page 1: Refund policy allows 30-day full refunds.")
    page2 = doc.new_page()
    page2.insert_text((72, 72), "Page 2: SLA uptime guarantee is 99.9%.")
    doc.save(pdf_file)
    doc.close()

    cfg = Settings(
        _env_file=None,
        APP_DATABASE_URI=f"sqlite:///{app_db_path.as_posix()}",
        SQL_DATABASE_URI=f"sqlite:///{biz_db_path.as_posix()}",
        VECTOR_DB_PROVIDER="chroma",
        VECTOR_COLLECTION_NAME="test_docs",
        DOCS_SOURCE_DIR=str(docs_dir),
        EMBEDDING_DIM=64,
        CHUNK_SIZE_CHARS=400,
        CHUNK_OVERLAP_CHARS=50,
    )
    registry = ConnectorRegistry(
        sql=SQLAlchemyConnector(cfg.SQL_DATABASE_URI),
        vector=ChromaVectorConnector(
            collection_name=cfg.VECTOR_COLLECTION_NAME,
            in_memory=True,
        ),
        df_cache=InMemoryDataFrameCache(),
    )
    app = create_app(settings=cfg, registry=registry, embedder=DummyEmbedder())
    return app, docs_dir, txt_file


def _poll_until_done(client: TestClient, run_id: str) -> dict:
    for _ in range(30):
        resp = client.get("/api/v1/sync/status", params={"run_id": run_id})
        assert resp.status_code == 200
        data = resp.json()
        if data["status"] in ("completed", "failed"):
            return data
        time.sleep(0.05)
    raise AssertionError("Sync did not finish in time")


def test_health_and_idempotent_sync_flow(phase2_env) -> None:
    app, _docs_dir, txt_file = phase2_env

    with TestClient(app) as client:
        # 1. Health check
        health = client.get("/api/v1/health")
        assert health.status_code == 200
        hdata = health.json()
        assert hdata["status"] == "ok"
        assert hdata["app_db"] is True
        assert hdata["sql_db"] is True
        assert hdata["vector_db"] is True
        assert hdata["sql_dialect"] == "sqlite"

        # 2. First sync
        sync1 = client.post("/api/v1/sync")
        assert sync1.status_code == 202
        run_id_1 = sync1.json()["run_id"]
        status1 = _poll_until_done(client, run_id_1)
        assert status1["status"] == "completed"
        assert status1["sql_tables_count"] == 2
        assert status1["docs_scanned"] == 2
        assert status1["docs_processed"] == 2
        assert status1["docs_skipped"] == 0
        assert status1["docs_failed"] == 0

        # Verify internal cache tables populated
        with app.state.app_engine.connect() as conn:
            cached_tables = (
                conn.execute(select(sql_schema_cache_table.c.table_name)).scalars().all()
            )
            assert set(cached_tables) == {"customers", "invoices"}

            reg_rows = conn.execute(select(document_registry_table.c.file_name)).scalars().all()
            assert set(reg_rows) == {"discount_policy.txt", "handbook.pdf"}

            page_rows = conn.execute(select(document_pages_table.c.page_number)).scalars().all()
            assert len(page_rows) == 3  # 1 txt page + 2 pdf pages

        # 3. Second sync (no changes -> SHA-256 deduplication skips both)
        sync2 = client.post("/api/v1/sync")
        assert sync2.status_code == 202
        status2 = _poll_until_done(client, sync2.json()["run_id"])
        assert status2["status"] == "completed"
        assert status2["docs_processed"] == 0
        assert status2["docs_skipped"] == 2

        # 4. Modify one file -> only 1 re-indexed, 1 skipped
        txt_file.write_text(
            "Enterprise customers now receive up to 20% annual discount.",
            encoding="utf-8",
        )
        sync3 = client.post("/api/v1/sync")
        assert sync3.status_code == 202
        status3 = _poll_until_done(client, sync3.json()["run_id"])
        assert status3["status"] == "completed"
        assert status3["docs_processed"] == 1
        assert status3["docs_skipped"] == 1
