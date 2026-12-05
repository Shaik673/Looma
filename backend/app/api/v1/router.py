"""API v1 router aggregation."""

from fastapi import APIRouter

from app.api.v1 import auth, dashboard, graph, health, models, papers

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(auth.router)
api_router.include_router(dashboard.router)
api_router.include_router(papers.router)
api_router.include_router(graph.router)
api_router.include_router(models.router)
