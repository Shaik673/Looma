"""Model registry status and evaluation metrics endpoints."""

from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.session import get_db
from app.schemas import ModelMetricsItem, ModelStatusItem
from app.services.evaluation_service import compute_comprehensive_evaluation
from app.services.model_registry import get_model_registry

router = APIRouter(prefix="/models", tags=["Models"])


@router.get("/status", response_model=List[ModelStatusItem])
async def get_models_status() -> List[ModelStatusItem]:
    registry = get_model_registry()
    return [ModelStatusItem(**item) for item in registry.get_all_statuses()]


@router.get("/metrics", response_model=List[ModelMetricsItem])
async def get_models_metrics() -> List[ModelMetricsItem]:
    registry = get_model_registry()
    return [ModelMetricsItem(**item) for item in registry.get_all_metrics()]


@router.get("/evaluation-dashboard")
async def get_evaluation_dashboard(db: AsyncSession = Depends(get_db)) -> Dict[str, Any]:
    return await compute_comprehensive_evaluation(db)
