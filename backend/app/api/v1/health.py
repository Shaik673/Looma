"""Health check endpoint."""

from fastapi import APIRouter, Depends
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.database.session import async_engine, get_db
from app.schemas import HealthResponse
from app.services.model_registry import get_model_registry

router = APIRouter(tags=["Health"])


@router.get("/health", response_model=HealthResponse)
async def health_check(db: AsyncSession = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    registry = get_model_registry()
    db_ok = True
    try:
        await db.execute(text("SELECT 1"))
    except Exception:
        db_ok = False

    return HealthResponse(
        status="ok" if db_ok else "degraded",
        app_name=settings.APP_NAME,
        environment=settings.APP_ENV,
        database_connected=db_ok,
        database_dialect=async_engine.dialect.name,
        torch_device=registry.device,
        low_memory_mode=settings.LOW_MEMORY_MODE,
        models_summary=registry.summary_map(),
    )
