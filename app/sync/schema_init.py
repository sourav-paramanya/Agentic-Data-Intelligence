"""Idempotent internal application database schema initialization using SQLAlchemy."""

from sqlalchemy import (
    JSON,
    BigInteger,
    Column,
    DateTime,
    ForeignKey,
    Integer,
    MetaData,
    String,
    Table,
    Text,
    create_engine,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.engine import Engine

from app.core.logging import get_logger

logger = get_logger(__name__)

JSON_TYPE = JSON().with_variant(JSONB, "postgresql")

app_metadata = MetaData()

sync_runs_table = Table(
    "sync_runs",
    app_metadata,
    Column("run_id", String(64), primary_key=True),
    Column("status", String(20), nullable=False),
    Column("started_at", DateTime(timezone=True), nullable=False),
    Column("completed_at", DateTime(timezone=True), nullable=True),
    Column("sql_tables_count", Integer, nullable=False, default=0),
    Column("docs_scanned", Integer, nullable=False, default=0),
    Column("docs_processed", Integer, nullable=False, default=0),
    Column("docs_skipped", Integer, nullable=False, default=0),
    Column("docs_failed", Integer, nullable=False, default=0),
    Column("error_message", Text, nullable=True),
)

sql_schema_cache_table = Table(
    "sql_schema_cache",
    app_metadata,
    Column("table_name", String(255), primary_key=True),
    Column("schema_name", String(128), nullable=True),
    Column("dialect", String(32), nullable=False),
    Column("business_description", Text, nullable=False, default=""),
    Column("ddl_text", Text, nullable=False),
    Column("foreign_keys_json", JSON_TYPE, nullable=False),
    Column("sample_rows_json", JSON_TYPE, nullable=False),
    Column("row_count_approx", BigInteger, nullable=True),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

document_registry_table = Table(
    "document_registry",
    app_metadata,
    Column("doc_id", String(64), primary_key=True),
    Column("file_path", Text, nullable=False, unique=True),
    Column("file_name", String(255), nullable=False),
    Column("file_hash_sha256", String(64), nullable=False),
    Column("file_size_bytes", BigInteger, nullable=False),
    Column("mime_type", String(128), nullable=False),
    Column("total_pages", Integer, nullable=False, default=0),
    Column("chunk_count", Integer, nullable=False, default=0),
    Column("status", String(20), nullable=False),
    Column("last_synced_at", DateTime(timezone=True), nullable=False),
)

document_pages_table = Table(
    "document_pages",
    app_metadata,
    Column(
        "doc_id",
        String(64),
        ForeignKey("document_registry.doc_id", ondelete="CASCADE"),
        primary_key=True,
    ),
    Column("page_number", Integer, primary_key=True),
    Column("raw_text", Text, nullable=False),
)

conversation_threads_table = Table(
    "conversation_threads",
    app_metadata,
    Column("thread_id", String(128), primary_key=True),
    Column("title", String(255), nullable=True),
    Column("running_summary", Text, nullable=False, default=""),
    Column("turn_count", Integer, nullable=False, default=0),
    Column("created_at", DateTime(timezone=True), nullable=False),
    Column("updated_at", DateTime(timezone=True), nullable=False),
)

chat_messages_table = Table(
    "chat_messages",
    app_metadata,
    Column("id", String(64), primary_key=True),
    Column(
        "thread_id",
        String(128),
        ForeignKey("conversation_threads.thread_id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    ),
    Column("role", String(16), nullable=False),
    Column("content", Text, nullable=False),
    Column("execution_path", String(16), nullable=True),
    Column("citations_json", JSON_TYPE, nullable=True),
    Column("visual_spec_json", JSON_TYPE, nullable=True),
    Column("latency_ms", Integer, nullable=True),
    Column("created_at", DateTime(timezone=True), nullable=False),
)


def create_app_engine(app_database_uri: str) -> Engine:
    """Create a SQLAlchemy Engine for the internal application database."""
    connect_args = {}
    if app_database_uri.startswith("sqlite"):
        connect_args["check_same_thread"] = False
    return create_engine(app_database_uri, pool_pre_ping=True, connect_args=connect_args)


def ensure_internal_tables(engine: Engine) -> None:
    """Idempotently create all internal app tables (CREATE TABLE IF NOT EXISTS)."""
    app_metadata.create_all(engine, checkfirst=True)
    logger.info("internal_tables_ensured", tables=list(app_metadata.tables.keys()))
