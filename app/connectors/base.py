"""Abstract base classes and shared data contracts for SQL, Vector, and Cache adapters."""

from abc import ABC, abstractmethod
from typing import Any

import pandas as pd
from pydantic import BaseModel, Field


class ColumnInfo(BaseModel):
    name: str
    data_type: str
    nullable: bool = True
    primary_key: bool = False


class ForeignKeyInfo(BaseModel):
    constrained_columns: list[str]
    referred_table: str
    referred_columns: list[str]


class TableSchemaInfo(BaseModel):
    table_name: str
    schema_name: str | None = None
    dialect: str
    columns: list[ColumnInfo] = Field(default_factory=list)
    foreign_keys: list[ForeignKeyInfo] = Field(default_factory=list)
    ddl_text: str = ""
    sample_rows: list[dict[str, Any]] = Field(default_factory=list)
    row_count_approx: int | None = None


class VectorChunk(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    content: str
    file_hash: str
    embedding: list[float]
    sparse_indices: list[int] = Field(default_factory=list)
    sparse_values: list[float] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class VectorSearchHit(BaseModel):
    chunk_id: str
    doc_id: str
    doc_name: str
    page_number: int
    chunk_index: int
    content: str
    score: float
    metadata: dict[str, Any] = Field(default_factory=dict)


class BaseSQLConnector(ABC):
    """Adapter interface for target analytics SQL databases."""

    @property
    @abstractmethod
    def dialect(self) -> str:
        """Return normalized SQL dialect name (postgresql, mysql, duckdb, sqlite)."""

    @abstractmethod
    def healthcheck(self) -> bool:
        """Verify database connectivity."""

    @abstractmethod
    def introspect_tables(self, sample_rows: int = 3) -> list[TableSchemaInfo]:
        """Introspect all user tables, columns, FKs, and sample rows."""

    @abstractmethod
    def execute_read_only(
        self,
        sql: str,
        timeout_sec: int = 15,
        max_rows: int = 50_000,
    ) -> tuple[pd.DataFrame, bool]:
        """Execute a validated read-only SELECT query.

        Returns (dataframe, truncated_flag).
        """

    @abstractmethod
    def close(self) -> None:
        """Dispose underlying connections/pools."""


class BaseVectorConnector(ABC):
    """Adapter interface for Vector DBs supporting hybrid (dense + lexical) search."""

    @abstractmethod
    def healthcheck(self) -> bool:
        """Verify vector store connectivity."""

    @abstractmethod
    def ensure_collection(self, embedding_dim: int) -> None:
        """Idempotently create the target collection/table and indexes."""

    @abstractmethod
    def upsert_chunks(self, chunks: list[VectorChunk]) -> int:
        """Upsert document chunks and return count written."""

    @abstractmethod
    def delete_by_doc_id(self, doc_id: str) -> None:
        """Delete all chunks belonging to a given doc_id."""

    @abstractmethod
    def hybrid_search(
        self,
        query_text: str,
        query_embedding: list[float],
        top_k: int = 8,
        doc_names: list[str] | None = None,
        sparse_indices: list[int] | None = None,
        sparse_values: list[float] | None = None,
    ) -> list[VectorSearchHit]:
        """Execute hybrid dense + keyword search with RRF fusion."""

    @abstractmethod
    def close(self) -> None:
        """Release client resources."""


class BaseDataFrameCache(ABC):
    """Cache interface for storing SQL/EDA DataFrames outside LLM context."""

    @abstractmethod
    def put(self, df: pd.DataFrame, ttl_sec: int = 1800) -> str:
        """Store DataFrame and return its unique dataframe_id."""

    @abstractmethod
    def get(self, dataframe_id: str) -> pd.DataFrame | None:
        """Retrieve DataFrame by ID or return None if expired/missing."""

    @abstractmethod
    def delete(self, dataframe_id: str) -> None:
        """Remove DataFrame from cache."""
