"""LangGraph checkpointer setup (AsyncPostgresSaver with MemorySaver fallback)."""

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import MemorySaver

from app.core.config import Settings
from app.core.logging import get_logger

logger = get_logger(__name__)


async def create_checkpointer(settings: Settings) -> tuple[BaseCheckpointSaver, object | None]:
    """Initialize AsyncPostgresSaver for PostgreSQL APP_DATABASE_URI, else MemorySaver.

    Returns (checkpointer, context_manager_or_none_for_cleanup).
    """
    uri = settings.APP_DATABASE_URI
    if uri.startswith("postgresql"):
        try:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

            dsn = uri.replace("postgresql+psycopg://", "postgresql://")
            cm = AsyncPostgresSaver.from_conn_string(dsn)
            saver = await cm.__aenter__()
            await saver.setup()
            logger.info("postgres_checkpointer_initialized")
            return saver, cm
        except Exception as exc:
            logger.warning(
                "postgres_checkpointer_fallback_to_memory",
                error=str(exc),
            )

    logger.info("memory_checkpointer_initialized")
    return MemorySaver(), None
