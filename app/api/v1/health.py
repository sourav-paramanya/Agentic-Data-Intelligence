"""Health check endpoint verifying App DB, target SQL DB, and Vector DB."""

from fastapi import APIRouter, Request
from sqlalchemy import text

from app.api.schemas import HealthResponse

router = APIRouter(tags=["health"])


@router.get("/health", response_model=HealthResponse)
def health_check(request: Request) -> HealthResponse:
    settings = request.app.state.settings
    app_engine = request.app.state.app_engine
    registry = request.app.state.registry

    app_db_ok = False
    try:
        with app_engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        app_db_ok = True
    except Exception:
        app_db_ok = False

    sql_ok = registry.sql.healthcheck()
    vector_ok = registry.vector.healthcheck()
    overall = "ok" if (app_db_ok and sql_ok and vector_ok) else "degraded"

    return HealthResponse(
        status=overall,
        app_db=app_db_ok,
        sql_db=sql_ok,
        vector_db=vector_ok,
        sql_dialect=registry.sql.dialect,
        vector_provider=settings.VECTOR_DB_PROVIDER,
    )
