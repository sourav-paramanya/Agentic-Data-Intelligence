# Agentic Data Intelligence

A self-hosted, conversational Agentic AI Assistant that unifies **Structured Data (NL-to-SQL)**, **Unstructured Documents (Hybrid RAG)**, **Exploratory Data Analysis (Python EDA)**, and **Dynamic Visualization** behind a single FastAPI SSE streaming API.

---

## 1. Prerequisites

- **Python:** `3.11` or `3.12` recommended
- **Docker & Docker Compose:** For PostgreSQL (`pgvector`), ChromaDB, and Redis

---

## 2. Environment & Dependency Setup

### A. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### B. Install dependencies

```bash
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

---

## 3. Configure `.env`

Copy `.env.example` to `.env` and fill in your credentials:

```powershell
Copy-Item .env.example .env
```

Key variables in `.env`:
- `APP_DATABASE_URI`: PostgreSQL URI for internal app state (LangGraph `PostgresSaver`, sync metadata, schema cache, chat history).
- `SQL_DATABASE_URI`: Target read-only analytics database (`postgresql`, `mysql`, `duckdb`, or `sqlite`).
- `VECTOR_DB_PROVIDER`: `chroma` or `pgvector`.
- `DOCS_SOURCE_DIR`: Directory containing PDF, DOCX, TXT, and MD files for RAG ingestion.
- `LLM_PROVIDER`, `LLM_API_KEY`, `FAST_LLM_MODEL`, `REASONING_LLM_MODEL`: LLM routing (`openai`, `anthropic`, `google_genai`, `ollama`, or `openai_compatible`).
- `REDIS_URL`: Optional Redis URL for multi-worker DataFrame caching (leave empty for in-memory cache in single-process dev).

---

## 4. Run Locally (Backing Services in Docker + API on Host)

Start PostgreSQL (`pgvector`), ChromaDB, and Redis:
```bash
docker compose up -d
```

Start the FastAPI server:
```bash
uvicorn app.main:app --host 0.0.0.0 --port 8000 --reload
```

Open [http://localhost:8000/](http://localhost:8000/) (served from [app/static/index.html](app/static/index.html)) in your browser to test Health, Sync, and SSE Chat Streaming with live Chart.js rendering.

For a full breakdown of project planning, architecture, implementation modules, and security controls, see [docs/PROJECT_DOCUMENTATION.md](docs/PROJECT_DOCUMENTATION.md).

---

## 5. Run Full Production Stack (Docker)

```bash
docker compose -f docker-compose.prod.yml up --build -d
```

---

## 6. API Endpoints

- `GET /api/v1/health` — Connectivity check for App DB, target SQL DB, and Vector DB.
- `POST /api/v1/sync` — Async bootstrap & sync (internal tables, SQL introspection, SHA-256 doc ingestion).
- `GET /api/v1/sync/status` — Poll sync progress and counts.
- `POST /api/v1/chat/stream` — SSE streaming (`status`, `token`, `visual`, `citation`, `done`).

---

## 7. Run Tests & Linter

```bash
python -m pytest tests -v
ruff check app tests
```
