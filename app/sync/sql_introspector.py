"""Introspects target SQL database and caches table DDL, FKs, and sample rows."""

from datetime import UTC, datetime

from sqlalchemy import delete, insert
from sqlalchemy.engine import Engine

from app.connectors.base import BaseSQLConnector, TableSchemaInfo
from app.core.config import get_settings
from app.core.logging import get_logger
from app.knowledge_db.loader import get_knowledge_db
from app.sync.schema_init import sql_schema_cache_table

logger = get_logger(__name__)


def _build_business_description(info: TableSchemaInfo, kb_dir: str) -> str:
    kb = get_knowledge_db(kb_dir)
    kb_desc = kb.get_table_description(info.table_name)
    if kb_desc:
        rows_part = f" (~{info.row_count_approx} rows)" if info.row_count_approx is not None else ""
        return f"{kb_desc}{rows_part}"
    col_names = ", ".join(c.name for c in info.columns[:8])
    suffix = ", ..." if len(info.columns) > 8 else ""
    rows_part = f" (~{info.row_count_approx} rows)" if info.row_count_approx is not None else ""
    return (
        f"Table '{info.table_name}' ({info.dialect}){rows_part} "
        f"with columns: {col_names}{suffix}"
    )


_INTERNAL_APP_TABLES = frozenset(
    {
        "sync_runs",
        "sql_schema_cache",
        "document_registry",
        "document_pages",
        "conversation_threads",
        "chat_messages",
        "checkpoints",
        "checkpoint_blobs",
        "checkpoint_writes",
        "checkpoint_migrations",
    }
)


def introspect_and_cache_sql(
    sql_connector: BaseSQLConnector,
    app_engine: Engine,
    sample_rows: int = 3,
) -> int:
    """Introspect target SQL database and refresh `sql_schema_cache`.

    Returns the number of tables cached.
    """
    tables = [
        t
        for t in sql_connector.introspect_tables(sample_rows=sample_rows)
        if t.table_name not in _INTERNAL_APP_TABLES
    ]
    kb_dir = get_settings().KNOWLEDGE_DB_DIR
    now = datetime.now(UTC)

    with app_engine.begin() as conn:
        conn.execute(delete(sql_schema_cache_table))
        for table in tables:
            conn.execute(
                insert(sql_schema_cache_table).values(
                    table_name=table.table_name,
                    schema_name=table.schema_name,
                    dialect=table.dialect,
                    business_description=_build_business_description(table, kb_dir),
                    ddl_text=table.ddl_text,
                    foreign_keys_json=[fk.model_dump() for fk in table.foreign_keys],
                    sample_rows_json=table.sample_rows,
                    row_count_approx=table.row_count_approx,
                    updated_at=now,
                )
            )

    logger.info("sql_schema_cached", table_count=len(tables), dialect=sql_connector.dialect)
    return len(tables)
