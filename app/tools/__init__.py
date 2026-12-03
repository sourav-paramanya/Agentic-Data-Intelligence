"""8 atomic pure-Python tools for SQL, Hybrid RAG, Python EDA, Visualization, and Utility."""

from langchain_core.tools import BaseTool
from sqlalchemy.engine import Engine

from app.connectors.registry import ConnectorRegistry
from app.core.config import Settings
from app.sync.doc_ingestor import BaseEmbedder
from app.tools.eda_tool import make_eda_tool
from app.tools.rag_tools import make_rag_tools
from app.tools.sql_tools import make_sql_tools
from app.tools.utility_tools import make_utility_tools
from app.tools.visual_tool import make_visual_tool


def build_tools(
    settings: Settings,
    app_engine: Engine,
    registry: ConnectorRegistry,
    embedder: BaseEmbedder,
) -> list[BaseTool]:
    """Build and return all 8 deterministic tools bound to active runtime connectors."""
    return [
        *make_sql_tools(settings=settings, app_engine=app_engine, registry=registry),
        *make_rag_tools(app_engine=app_engine, registry=registry, embedder=embedder),
        make_eda_tool(settings=settings, registry=registry),
        make_visual_tool(registry=registry),
        *make_utility_tools(),
    ]
