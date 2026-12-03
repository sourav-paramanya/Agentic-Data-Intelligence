# Agentic Data Intelligence — Project Documentation

This document covers the end-to-end project lifecycle of **Agentic Data Intelligence**, from initial planning and architectural design through concrete module implementation, security controls, API contracts, and deployment.

---

## 1. Planning & Objectives

### Problem Statement
Organizations store analytical data in relational databases (PostgreSQL, MySQL, DuckDB, SQLite) and institutional knowledge in unstructured documents (PDF, DOCX, TXT, Markdown). Answering business questions often requires querying both sources, running statistical/exploratory analysis, and rendering visual charts—traditionally requiring separate tools.

### Core Goals
1. **Unified Conversational Interface**: A single FastAPI SSE streaming endpoint (`POST /api/v1/chat/stream`) and built-in web UI (`app/static/index.html`) for natural-language analytics and document Q&A.
2. **Cost- & Latency-Aware 3-Tier Routing**: Route simple conversational turns directly to a fast LLM, standard single-step data queries through a fast-track bypass, and complex multi-step analytical tasks through an iterative reasoning loop.
3. **Strict Read-Only & Sandbox Security**: Prevent mutating SQL statements and unsafe Python execution via AST-level validation before execution.
4. **Pluggable Infrastructure**: Support multiple SQL dialects, vector stores (`chroma` / `pgvector`), LLM providers (`openai`, `anthropic`, `google_genai`, `ollama`, `openai_compatible`), and optional Redis DataFrame caching.
5. **Incremental Sync & Knowledge Grounding**: Bootstrap internal metadata tables, introspect SQL schemas, and incrementally ingest documents using SHA-256 deduplication.

---

## 2. System Architecture

### High-Level Workflow (LangGraph 3-Tier StateGraph)

```mermaid
flowchart TD
    Start([START]) --> Contextualizer[Contextualizer Node<br/>Fast LLM: Rewrite + Route]
    Contextualizer -->|route_tier == fast| Synthesizer[Synthesizer Node<br/>Streaming Final Answer]
    Contextualizer -->|standard / deep| Supervisor[Supervisor Node<br/>Reasoning LLM + Tool Binding]
    Supervisor -->|tool_calls present| ToolExecutor[Tool Executor<br/>8 Atomic Tools]
    Supervisor -->|no tool_calls| ParallelOut{Parallel Output}
    ToolExecutor -->|standard & terminal tool & no error| ParallelOut
    ToolExecutor -->|deep / error / discovery| Supervisor
    ParallelOut --> Visualizer[Visualizer Node<br/>Chart.js Spec]
    ParallelOut --> Synthesizer
    Visualizer --> End([END])
    Synthesizer --> End
```

### Routing Tiers (`app/agent/graph.py`, `app/agent/nodes/contextualizer.py`)
- **`fast`**: Greetings, clarifications, or general chat that require no tools; bypasses `supervisor` and `tool_executor` directly to `synthesizer`.
- **`standard`**: Straightforward data or document lookups; after `tool_executor` runs a terminal data-returning tool (`execute_sql_query` or `search_documents`) without error, it fast-tracks directly to parallel `visualizer` + `synthesizer`.
- **`deep`**: Multi-step reasoning, schema discovery (`list_tables`, `get_table_schema`), Python EDA, or error recovery; loops between `supervisor` and `tool_executor` up to `MAX_TOOL_ITERATIONS` (default `4`, bounded by `AGENT_RECURSION_LIMIT`, default `12`).

---

## 3. Implementation Breakdown

### 3.1 Core & Configuration (`app/core/`)
- **`config.py`**: `Settings` (via `pydantic-settings`) loads `.env` configuration for App DB, target SQL DB, Vector DB, embeddings (`fastembed` / `openai`), dual-tier LLM routing (`FAST_LLM_MODEL`, `REASONING_LLM_MODEL`), Redis/in-memory DataFrame cache TTL, and sandbox/agent limits.
- **`llm_factory.py`**: `get_llm(tier, streaming, settings)` instantiates LangChain chat models across `openai`, `anthropic`, `google_genai`, `ollama`, and `openai_compatible`.
- **`security.py`**:
  - `validate_read_only_sql(sql, dialect)`: Uses `sqlglot` AST parsing to enforce a single statement rooted in `Select`, `Union`, or `Subquery`, rejecting mutating/privileged nodes (`Insert`, `Update`, `Delete`, `Drop`, `Alter`, `Create`, `Merge`, `TruncateTable`, `Command`, `Copy`, `Attach`, `Detach`, `Pragma`, `Use`, `Set`, `Grant`, `Revoke`, `LoadData`, `Execute`, `Call`).
  - Python sandbox AST validation: Restricts imports and execution in the EDA tool.
- **`logging.py`**: Structured logging configuration via `structlog`.

### 3.2 Connectors & Caching (`app/connectors/`)
- **`base.py` & `registry.py`**: Abstract connector interfaces and `ConnectorRegistry.from_settings(cfg)` wiring SQL, Vector, and DataFrame cache connectors.
- **`sql_connector.py`**: Read-only SQLAlchemy connector supporting `postgresql`, `mysql`, `duckdb`, and `sqlite` with query timeouts (`SQL_QUERY_TIMEOUT_SEC`) and row/memory caps (`MAX_SQL_ROWS`, `MAX_DF_MEMORY_MB`).
- **`chroma_connector.py` & `pgvector_connector.py`**: Vector store backends for ChromaDB (embedded persistent or client/server) and PostgreSQL `pgvector`.
- **`cache.py`**: DataFrame caching backed by Redis (`REDIS_URL`) or in-memory storage for single-process development, with configurable TTL (`DATAFRAME_CACHE_TTL_SEC`).

### 3.3 Bootstrap & Sync Pipeline (`app/sync/`)
- **`schema_init.py`**: Initializes internal App DB tables (`sync_runs`, `conversation_threads`, `chat_messages`, schema/document metadata).
- **`sql_introspector.py`**: Introspects target SQL tables, columns, and sample rows (`sample_rows=3`) and caches metadata in the App DB.
- **`doc_ingestor.py`**: Scans `DOCS_SOURCE_DIR` (PDF via `pymupdf`, DOCX via `python-docx`, TXT, MD), chunks text (`CHUNK_SIZE_CHARS=1200`, `CHUNK_OVERLAP_CHARS=200`), computes SHA-256 hashes to skip unchanged files, embeds via `fastembed` (`BAAI/bge-small-en-v1.5`) or OpenAI, and upserts into the active vector store.
- **`manager.py`**: `SyncManager` orchestrates `create_run()` and `execute_sync(run_id)` asynchronously with status persistence.

### 3.4 Agentic Tools (`app/tools/`)
`build_tools()` exposes 8 deterministic tools to the Supervisor:
- **SQL Tools (`sql_tools.py`)**: Schema discovery (`list_tables`, `get_table_schema`) and validated read-only execution (`execute_sql_query`) that caches resulting DataFrames and returns `active_dataframe_ids`.
- **Hybrid RAG Tools (`rag_tools.py`)**: `search_documents` combining semantic vector search with BM25 (`rank-bm25`) and returning structured citations.
- **Python EDA Tool (`eda_tool.py`)**: Executes sandboxed Python analysis over cached DataFrames within `PYTHON_SANDBOX_TIMEOUT_SEC`.
- **Visualization Tool (`visual_tool.py`)**: Prepares/validates structured chart specifications.
- **Utility Tools (`utility_tools.py`)**: Supporting deterministic helpers.

### 3.5 Knowledge Base (`app/knowledge_db/`)
- **`loader.py`**, **`entities.json`**, **`glossary.json`**, **`schema.json`**: Domain glossary, entity definitions, and curated schema context loaded to ground SQL generation and terminology.

### 3.6 API, Checkpointing & UI (`app/api/`, `app/agent/checkpointer.py`, `app/static/`)
- **`app/main.py`**: `create_app()` sets up FastAPI lifespan (App DB init, connector registry, embedder, `SyncManager`, 8 tools, `PostgresSaver` checkpointer, compiled LangGraph `StateGraph`), CORS, `/api/v1` routers, and serves `app/static/index.html` at `/`.
- **`GET /api/v1/health`**: Verifies connectivity to App DB, target SQL DB, and Vector DB (`ok` vs `degraded`).
- **`POST /api/v1/sync` & `GET /api/v1/sync/status`**: Triggers background bootstrap/sync (`202 Accepted`) and polls `SyncRunStatus`.
- **`POST /api/v1/chat/stream`**: Streams Server-Sent Events (`status`, `token`, `visual`, `citation`, `done`) and persists conversation threads and messages in the App DB.
- **`app/static/index.html`**: Built-in browser client for testing health, sync, SSE streaming chat, citations, and live Chart.js visualizations.

---

## 4. Verification & Deployment

### Local Development
1. Copy `.env.example` to `.env` and configure database, vector store, and LLM credentials.
2. Start backing services (PostgreSQL with `pgvector`, ChromaDB, Redis):
   ```bash
   docker compose up -d
   ```
3. Run the FastAPI server:
   ```bash
   uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
   ```
4. Open `http://localhost:8000/` in a browser.

### Full Production Stack
```bash
docker compose -f docker-compose.prod.yml up --build -d
```

### Tests & Linting
- Unit tests (`tests/unit/test_phase1_security.py`, `tests/unit/test_phase1_connectors.py`)
- Integration tests (`tests/integration/test_phase2_sync.py`)
```bash
python -m pytest tests -v
ruff check app tests
```
