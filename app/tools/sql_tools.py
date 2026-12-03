"""Pure-Python SQL tools: list_tables, get_table_schema, execute_sql_query."""

import json
from typing import Any

from langchain_core.tools import BaseTool, tool
from sqlalchemy import select
from sqlalchemy.engine import Engine

from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings
from app.core.security import SQLSecurityError
from app.knowledge_db.loader import get_knowledge_db
from app.sync.schema_init import sql_schema_cache_table
from app.tools.schemas import ExecuteSQLInput, GetTableSchemaInput


def _df_to_preview_records(df: Any, max_rows: int = 10) -> list[dict[str, Any]]:
    head = df.head(max_rows)
    return json.loads(head.to_json(orient="records", date_format="iso"))


def make_sql_tools(
    settings: Settings,
    app_engine: Engine,
    registry: ConnectorRegistry,
) -> list[BaseTool]:
    """Create SQL tools bound to app_engine cache and read-only SQL connector."""

    @tool("list_tables")
    def list_tables() -> str:
        """List all available SQL database tables with 1-line business descriptions."""
        try:
            kb = get_knowledge_db(settings.KNOWLEDGE_DB_DIR)
            with app_engine.connect() as conn:
                rows = conn.execute(
                    select(
                        sql_schema_cache_table.c.table_name,
                        sql_schema_cache_table.c.business_description,
                    ).order_by(sql_schema_cache_table.c.table_name)
                ).fetchall()

            if not rows and kb.is_available and kb.tables:
                return json.dumps(
                    {
                        "domains": kb.domains,
                        "tables": [
                            {
                                "table_name": tname,
                                "description": kb.get_table_description(tname) or "",
                            }
                            for tname in sorted(kb.tables.keys())
                        ],
                    },
                    indent=2,
                )

            if not rows:
                tables = registry.sql.introspect_tables(sample_rows=0)
                if not tables:
                    return "No tables found in the target SQL database."
                return json.dumps(
                    [
                        {
                            "table_name": t.table_name,
                            "description": kb.get_table_description(t.table_name)
                            or f"Table '{t.table_name}' ({t.dialect})",
                        }
                        for t in tables
                    ],
                    indent=2,
                )

            table_list = [
                {
                    "table_name": r[0],
                    "description": kb.get_table_description(r[0]) or r[1],
                }
                for r in rows
            ]
            if kb.is_available and kb.domains:
                return json.dumps({"domains": kb.domains, "tables": table_list}, indent=2)
            return json.dumps(table_list, indent=2)
        except Exception as exc:
            return f"Tool error in list_tables: {exc}"

    @tool("get_table_schema", args_schema=GetTableSchemaInput)
    def get_table_schema(table_names: list[str]) -> str:
        """Return DDL, foreign keys, sample rows, and domain/DQ rules for requested tables."""
        try:
            kb = get_knowledge_db(settings.KNOWLEDGE_DB_DIR)
            requested = [t.strip() for t in table_names if t.strip()][:10]
            if not requested:
                return "Error: provide at least one valid table name."

            with app_engine.connect() as conn:
                rows = conn.execute(
                    select(
                        sql_schema_cache_table.c.table_name,
                        sql_schema_cache_table.c.dialect,
                        sql_schema_cache_table.c.ddl_text,
                        sql_schema_cache_table.c.foreign_keys_json,
                        sql_schema_cache_table.c.sample_rows_json,
                    ).where(sql_schema_cache_table.c.table_name.in_(requested))
                ).fetchall()

            payload = []
            seen_tables = set()
            for r in rows:
                tname = r[0]
                seen_tables.add(tname)
                entry: dict[str, Any] = {
                    "table_name": tname,
                    "dialect": r[1],
                    "ddl": r[2],
                    "foreign_keys": r[3],
                    "sample_rows": r[4],
                }
                kb_meta = kb.get_table_knowledge(tname)
                if kb_meta:
                    entry["domain"] = kb_meta.get("domain")
                    entry["grain"] = kb_meta.get("grain")
                    entry["description"] = kb_meta.get("description")
                    entry["column_notes"] = kb_meta.get("columns")
                    entry["dq_rules"] = kb_meta.get("dq_rules") or []
                payload.append(entry)

            # Fallback to knowledge_db if a requested table isn't in sql_schema_cache yet
            for tname in requested:
                if tname not in seen_tables:
                    kb_meta = kb.get_table_knowledge(tname)
                    if kb_meta:
                        payload.append(
                            {
                                "table_name": tname,
                                "dialect": registry.sql.dialect,
                                "domain": kb_meta.get("domain"),
                                "grain": kb_meta.get("grain"),
                                "description": kb_meta.get("description"),
                                "columns": kb_meta.get("columns"),
                                "dq_rules": kb_meta.get("dq_rules") or [],
                            }
                        )

            if not payload:
                return (
                    f"No schema found for tables {requested}. "
                    "Call list_tables() first to verify exact table names."
                )

            return json.dumps(payload, indent=2, default=str)
        except Exception as exc:
            return f"Tool error in get_table_schema: {exc}"

    @tool("execute_sql_query", args_schema=ExecuteSQLInput)
    def execute_sql_query(sql: str) -> str:
        """Execute a read-only SELECT query, cache the full DataFrame, and return top 10 rows."""
        try:
            df, truncated = registry.sql.execute_read_only(
                sql=sql,
                timeout_sec=settings.SQL_QUERY_TIMEOUT_SEC,
                max_rows=settings.MAX_SQL_ROWS,
            )
            df_id = registry.df_cache.put(df, ttl_sec=settings.DATAFRAME_CACHE_TTL_SEC)
            preview = _df_to_preview_records(df, max_rows=10)
            return json.dumps(
                {
                    "dataframe_id": df_id,
                    "row_count": int(len(df)),
                    "columns": [str(c) for c in df.columns],
                    "dtypes": {str(k): str(v) for k, v in df.dtypes.items()},
                    "truncated": truncated,
                    "preview_rows": preview,
                },
                indent=2,
                default=str,
            )
        except SQLSecurityError as exc:
            return f"SQL security rejection: {exc}. Rewrite as a single read-only SELECT query."
        except Exception as exc:
            return f"SQL execution error: {exc}. Inspect schema and fix the SQL query."

    return [list_tables, get_table_schema, execute_sql_query]
