"""Pydantic request, response, and SSE event contracts for API v1."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app_db: bool
    sql_db: bool
    vector_db: bool
    sql_dialect: str
    vector_provider: str


class SyncTriggerResponse(BaseModel):
    run_id: str
    status: str
    message: str


class SyncStatusResponse(BaseModel):
    run_id: str | None = None
    status: str
    started_at: datetime | None = None
    completed_at: datetime | None = None
    sql_tables_count: int = 0
    docs_scanned: int = 0
    docs_processed: int = 0
    docs_skipped: int = 0
    docs_failed: int = 0
    error_message: str | None = None


class ChatStreamRequest(BaseModel):
    thread_id: str = Field(..., min_length=1, max_length=128)
    message: str = Field(..., min_length=1, max_length=16000)


class StatusEvent(BaseModel):
    message: str


class TokenEvent(BaseModel):
    chunk: str


class VisualEvent(BaseModel):
    type: str
    title: str
    config: dict[str, Any] = Field(default_factory=dict)
    data: list[dict[str, Any]] = Field(default_factory=list)


class CitationItem(BaseModel):
    doc_id: str
    doc_name: str
    page_number: int
    snippet: str = ""


class CitationEvent(BaseModel):
    citations: list[CitationItem] = Field(default_factory=list)


class TokenUsage(BaseModel):
    input_tokens: int = 0
    output_tokens: int = 0
    total_tokens: int = 0


class DoneEvent(BaseModel):
    conversation_id: str
    usage: TokenUsage | None = None
