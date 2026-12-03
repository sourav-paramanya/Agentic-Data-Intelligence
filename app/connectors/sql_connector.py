"""SQLAlchemy-based read-only SQL connector supporting Postgres, MySQL, DuckDB, and SQLite."""

from datetime import date, datetime
from decimal import Decimal
from typing import Any

import pandas as pd
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.engine import Engine

from app.connectors.base import (
    BaseSQLConnector,
    ColumnInfo,
    ForeignKeyInfo,
    TableSchemaInfo,
)
from app.core.logging import get_logger
from app.core.security import validate_read_only_sql

logger = get_logger(__name__)

_MAX_SAMPLE_CELL_CHARS = 120


def _sanitize_cell_value(val: Any) -> Any:
    """Convert non-JSON-native values and truncate wide text cells."""
    if val is None:
        return None
    if isinstance(val, (datetime, date)):
        return val.isoformat()
    if isinstance(val, Decimal):
        return float(val)
    if isinstance(val, bytes):
        return f"<bytes:{len(val)}>"
    text_val = str(val)
    if len(text_val) > _MAX_SAMPLE_CELL_CHARS:
        return text_val[:_MAX_SAMPLE_CELL_CHARS] + "..."
    return val if isinstance(val, (int, float, bool)) else text_val


class SQLAlchemyConnector(BaseSQLConnector):
    """Plug-and-play SQL connector using SQLAlchemy with automatic dialect detection."""

    def __init__(self, database_uri: str, max_df_memory_mb: int = 100) -> None:
        self._uri = database_uri
        self._max_df_bytes = max_df_memory_mb * 1024 * 1024
        connect_args: dict[str, Any] = {}
        if database_uri.startswith("sqlite"):
            connect_args["check_same_thread"] = False
        self._engine: Engine = create_engine(
            database_uri,
            pool_pre_ping=True,
            connect_args=connect_args,
        )
        self._dialect_name = self._normalize_dialect(self._engine.dialect.name)

    @staticmethod
    def _normalize_dialect(raw_dialect: str) -> str:
        name = raw_dialect.lower()
        if "postgres" in name:
            return "postgresql"
        if "mysql" in name:
            return "mysql"
        if "duckdb" in name:
            return "duckdb"
        if "sqlite" in name:
            return "sqlite"
        return name

    @property
    def dialect(self) -> str:
        return self._dialect_name

    def healthcheck(self) -> bool:
        try:
            with self._engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception as exc:
            logger.error("sql_healthcheck_failed", dialect=self.dialect, error=str(exc))
            return False

    def introspect_tables(self, sample_rows: int = 3) -> list[TableSchemaInfo]:
        inspector = inspect(self._engine)
        table_names = inspector.get_table_names()
        results: list[TableSchemaInfo] = []

        with self._engine.connect() as conn:
            for table_name in table_names:
                raw_cols = inspector.get_columns(table_name)
                pk_info = inspector.get_pk_constraint(table_name) or {}
                pk_cols = set(pk_info.get("constrained_columns") or [])

                columns = [
                    ColumnInfo(
                        name=col["name"],
                        data_type=str(col["type"]),
                        nullable=bool(col.get("nullable", True)),
                        primary_key=col["name"] in pk_cols,
                    )
                    for col in raw_cols
                ]

                raw_fks = inspector.get_foreign_keys(table_name)
                fks = [
                    ForeignKeyInfo(
                        constrained_columns=fk.get("constrained_columns") or [],
                        referred_table=fk.get("referred_table") or "",
                        referred_columns=fk.get("referred_columns") or [],
                    )
                    for fk in raw_fks
                ]

                ddl_lines = [f"CREATE TABLE {table_name} ("]
                col_defs = []
                for c in columns:
                    pk_suffix = " PRIMARY KEY" if c.primary_key else ""
                    null_suffix = "" if c.nullable else " NOT NULL"
                    col_defs.append(f"  {c.name} {c.data_type}{pk_suffix}{null_suffix}")
                for fk in fks:
                    src = ", ".join(fk.constrained_columns)
                    dst = ", ".join(fk.referred_columns)
                    col_defs.append(
                        f"  FOREIGN KEY ({src}) REFERENCES {fk.referred_table}({dst})"
                    )
                ddl_lines.append(",\n".join(col_defs))
                ddl_lines.append(");")
                ddl_text = "\n".join(ddl_lines)

                quoted_table = self._engine.dialect.identifier_preparer.quote(table_name)
                samples: list[dict[str, Any]] = []
                if sample_rows > 0:
                    try:
                        res = conn.execute(
                            text(f"SELECT * FROM {quoted_table} LIMIT :lim"),
                            {"lim": sample_rows},
                        )
                        col_keys = list(res.keys())
                        for row in res.fetchall():
                            row_dict = {
                                k: _sanitize_cell_value(v)
                                for k, v in zip(col_keys, row, strict=False)
                            }
                            samples.append(row_dict)
                    except Exception as exc:
                        logger.warning(
                            "table_sample_fetch_failed",
                            table=table_name,
                            error=str(exc),
                        )

                row_count_approx: int | None = None
                try:
                    cnt = conn.execute(text(f"SELECT COUNT(*) FROM {quoted_table}")).scalar()
                    row_count_approx = int(cnt) if cnt is not None else None
                except Exception:
                    row_count_approx = None

                results.append(
                    TableSchemaInfo(
                        table_name=table_name,
                        dialect=self.dialect,
                        columns=columns,
                        foreign_keys=fks,
                        ddl_text=ddl_text,
                        sample_rows=samples,
                        row_count_approx=row_count_approx,
                    )
                )

        return results

    def execute_read_only(
        self,
        sql: str,
        timeout_sec: int = 15,
        max_rows: int = 50_000,
    ) -> tuple[pd.DataFrame, bool]:
        validated_sql = validate_read_only_sql(sql, dialect=self.dialect)

        with self._engine.connect() as conn:
            self._apply_session_guards(conn, timeout_sec)
            result = conn.execution_options(stream_results=True).execute(text(validated_sql))
            columns = list(result.keys())
            rows = result.fetchmany(max_rows + 1)
            truncated = len(rows) > max_rows
            if truncated:
                rows = rows[:max_rows]

            df = pd.DataFrame(rows, columns=columns)
            mem_bytes = int(df.memory_usage(deep=True).sum())
            if mem_bytes > self._max_df_bytes:
                raise ValueError(
                    f"Query result exceeds memory limit ({mem_bytes // (1024 * 1024)} MB > "
                    f"{self._max_df_bytes // (1024 * 1024)} MB). Add a LIMIT or aggregate in SQL."
                )
            return df, truncated

    def _apply_session_guards(self, conn: Any, timeout_sec: int) -> None:
        """Apply dialect-specific read-only and timeout guards."""
        if self.dialect == "postgresql":
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text(f"SET LOCAL statement_timeout = {int(timeout_sec) * 1000}"))
        elif self.dialect == "sqlite":
            conn.execute(text("PRAGMA query_only = ON"))
        elif self.dialect == "mysql":
            conn.execute(text("SET TRANSACTION READ ONLY"))
            conn.execute(text(f"SET SESSION MAX_EXECUTION_TIME = {int(timeout_sec) * 1000}"))

    def close(self) -> None:
        self._engine.dispose()
