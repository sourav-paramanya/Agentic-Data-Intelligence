"""FastAPI application factory and lifespan management."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.agent.checkpointer import create_checkpointer
from app.agent.graph import build_agent_graph
from app.api.v1.chat import router as chat_router
from app.api.v1.health import router as health_router
from app.api.v1.sync import router as sync_router
from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings, get_settings
from app.core.logging import configure_logging, get_logger
from app.sync.doc_ingestor import BaseEmbedder, build_embedder
from app.sync.manager import SyncManager
from app.sync.schema_init import create_app_engine, ensure_internal_tables
from app.tools import build_tools

logger = get_logger(__name__)


def create_app(
    settings: Settings | None = None,
    registry: ConnectorRegistry | None = None,
    embedder: BaseEmbedder | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    cfg = settings or get_settings()
    configure_logging()

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app_engine = create_app_engine(cfg.APP_DATABASE_URI)
        ensure_internal_tables(app_engine)
        active_registry = registry or ConnectorRegistry.from_settings(cfg)
        active_embedder = embedder or build_embedder(cfg)

        sync_manager = SyncManager(
            settings=cfg,
            app_engine=app_engine,
            registry=active_registry,
            embedder=active_embedder,
        )

        tools = build_tools(
            settings=cfg,
            app_engine=app_engine,
            registry=active_registry,
            embedder=active_embedder,
        )
        checkpointer, checkpointer_cm = await create_checkpointer(cfg)
        agent_graph = build_agent_graph(
            settings=cfg,
            registry=active_registry,
            tools=tools,
            checkpointer=checkpointer,
        )

        app.state.settings = cfg
        app.state.app_engine = app_engine
        app.state.registry = active_registry
        app.state.embedder = active_embedder
        app.state.sync_manager = sync_manager
        app.state.agent_graph = agent_graph

        logger.info(
            "app_started",
            sql_dialect=active_registry.sql.dialect,
            vector_provider=cfg.VECTOR_DB_PROVIDER,
            llm_provider=cfg.LLM_PROVIDER,
        )
        try:
            yield
        finally:
            if checkpointer_cm is not None:
                await checkpointer_cm.__aexit__(None, None, None)
            active_registry.close()
            app_engine.dispose()
            logger.info("app_stopped")

    app = FastAPI(
        title=cfg.APP_NAME,
        version="0.1.0",
        lifespan=lifespan,
    )

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(health_router, prefix="/api/v1")
    app.include_router(sync_router, prefix="/api/v1")
    app.include_router(chat_router, prefix="/api/v1")

    ui_file = Path(__file__).resolve().parent / "static" / "index.html"

    @app.get("/", include_in_schema=False)
    def serve_chat_ui() -> FileResponse:
        return FileResponse(ui_file)

    return app


app = create_app()
