"""Connector registry wiring SQL, Vector, and DataFrame cache adapters from Settings."""

from dataclasses import dataclass

from app.connectors.base import BaseDataFrameCache, BaseSQLConnector, BaseVectorConnector
from app.connectors.cache import InMemoryDataFrameCache, RedisDataFrameCache
from app.connectors.chroma_connector import ChromaVectorConnector
from app.connectors.pgvector_connector import PgVectorConnector
from app.connectors.sql_connector import SQLAlchemyConnector
from app.core.config import Settings, get_settings


@dataclass
class ConnectorRegistry:
    """Holds active, .env-configured connector instances."""

    sql: BaseSQLConnector
    vector: BaseVectorConnector
    df_cache: BaseDataFrameCache

    @classmethod
    def from_settings(cls, settings: Settings | None = None) -> "ConnectorRegistry":
        cfg = settings or get_settings()

        sql_conn = SQLAlchemyConnector(
            database_uri=cfg.SQL_DATABASE_URI,
            max_df_memory_mb=cfg.MAX_DF_MEMORY_MB,
        )

        if cfg.VECTOR_DB_PROVIDER == "chroma":
            vector_conn: BaseVectorConnector = ChromaVectorConnector(
                collection_name=cfg.VECTOR_COLLECTION_NAME,
                persist_dir=cfg.CHROMA_PERSIST_DIR,
                host=cfg.CHROMA_HOST,
                port=cfg.CHROMA_PORT,
            )
        elif cfg.VECTOR_DB_PROVIDER == "pgvector":
            vector_conn = PgVectorConnector(
                database_uri=cfg.APP_DATABASE_URI,
                table_name=cfg.VECTOR_COLLECTION_NAME,
            )
        else:
            raise ValueError(f"Unsupported VECTOR_DB_PROVIDER: {cfg.VECTOR_DB_PROVIDER}")

        if cfg.REDIS_URL:
            df_cache: BaseDataFrameCache = RedisDataFrameCache(redis_url=cfg.REDIS_URL)
        else:
            df_cache = InMemoryDataFrameCache()

        return cls(sql=sql_conn, vector=vector_conn, df_cache=df_cache)

    def close(self) -> None:
        self.sql.close()
        self.vector.close()
