"""Orchestrates end-to-end bootstrap and sync runs with status persistence."""

import uuid
from datetime import UTC, datetime

from pydantic import BaseModel
from sqlalchemy import desc, insert, select, update
from sqlalchemy.engine import Engine

from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings
from app.core.logging import get_logger
from app.sync.doc_ingestor import BaseEmbedder, build_embedder, ingest_documents
from app.sync.schema_init import ensure_internal_tables, sync_runs_table
from app.sync.sql_introspector import introspect_and_cache_sql

logger = get_logger(__name__)


class SyncRunStatus(BaseModel):
    run_id: str | None = None
    status: str = "idle"
    started_at: datetime | None = None
    completed_at: datetime | None = None
    sql_tables_count: int = 0
    docs_scanned: int = 0
    docs_processed: int = 0
    docs_skipped: int = 0
    docs_failed: int = 0
    error_message: str | None = None


class SyncManager:
    """Coordinates bootstrap schema init, SQL introspection, and document ingestion."""

    def __init__(
        self,
        settings: Settings,
        app_engine: Engine,
        registry: ConnectorRegistry,
        embedder: BaseEmbedder | None = None,
    ) -> None:
        self._settings = settings
        self._app_engine = app_engine
        self._registry = registry
        self._embedder = embedder

    def create_run(self) -> str:
        """Create a new pending sync_runs record and return run_id."""
        ensure_internal_tables(self._app_engine)
        run_id = f"sync_{uuid.uuid4().hex[:12]}"
        with self._app_engine.begin() as conn:
            conn.execute(
                insert(sync_runs_table).values(
                    run_id=run_id,
                    status="running",
                    started_at=datetime.now(UTC),
                    sql_tables_count=0,
                    docs_scanned=0,
                    docs_processed=0,
                    docs_skipped=0,
                    docs_failed=0,
                )
            )
        return run_id

    def execute_sync(self, run_id: str) -> SyncRunStatus:
        """Execute full bootstrap & sync synchronously (designed for background/thread run)."""
        try:
            ensure_internal_tables(self._app_engine)

            if not self._registry.sql.healthcheck():
                raise RuntimeError("Target SQL database healthcheck failed.")
            if not self._registry.vector.healthcheck():
                raise RuntimeError("Vector database healthcheck failed.")

            self._registry.vector.ensure_collection(self._settings.EMBEDDING_DIM)

            tables_count = introspect_and_cache_sql(
                sql_connector=self._registry.sql,
                app_engine=self._app_engine,
                sample_rows=3,
            )

            embedder = self._embedder or build_embedder(self._settings)
            doc_stats = ingest_documents(
                source_dir=self._settings.DOCS_SOURCE_DIR,
                app_engine=self._app_engine,
                vector_connector=self._registry.vector,
                embedder=embedder,
                chunk_size=self._settings.CHUNK_SIZE_CHARS,
                chunk_overlap=self._settings.CHUNK_OVERLAP_CHARS,
            )

            now = datetime.now(UTC)
            with self._app_engine.begin() as conn:
                conn.execute(
                    update(sync_runs_table)
                    .where(sync_runs_table.c.run_id == run_id)
                    .values(
                        status="completed",
                        completed_at=now,
                        sql_tables_count=tables_count,
                        docs_scanned=doc_stats.scanned,
                        docs_processed=doc_stats.processed,
                        docs_skipped=doc_stats.skipped,
                        docs_failed=doc_stats.failed,
                    )
                )

            logger.info(
                "sync_completed",
                run_id=run_id,
                tables=tables_count,
                docs_processed=doc_stats.processed,
                docs_skipped=doc_stats.skipped,
            )
        except Exception as exc:
            logger.error("sync_failed", run_id=run_id, error=str(exc))
            with self._app_engine.begin() as conn:
                conn.execute(
                    update(sync_runs_table)
                    .where(sync_runs_table.c.run_id == run_id)
                    .values(
                        status="failed",
                        completed_at=datetime.now(UTC),
                        error_message=str(exc),
                    )
                )
        return self.get_status(run_id)

    def get_status(self, run_id: str | None = None) -> SyncRunStatus:
        """Return status for a specific run_id or the most recent sync run."""
        ensure_internal_tables(self._app_engine)
        stmt = select(sync_runs_table)
        if run_id:
            stmt = stmt.where(sync_runs_table.c.run_id == run_id)
        else:
            stmt = stmt.order_by(desc(sync_runs_table.c.started_at)).limit(1)

        with self._app_engine.connect() as conn:
            row = conn.execute(stmt).mappings().first()

        if row is None:
            return SyncRunStatus(status="idle")
        return SyncRunStatus(**dict(row))
