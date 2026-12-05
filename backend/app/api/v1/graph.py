"""Knowledge graph API endpoints (paper-specific and multi-paper global)."""

from typing import List, Optional

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import PaperNotFoundError
from app.core.security import get_optional_session_and_user
from app.database.models import ResearchGraph, ResearchPaper, UserAccount, UserSession
from app.database.session import get_db
from app.graph.builder import build_global_graph_from_db, filter_graph_payload
from app.schemas import KnowledgeGraphResponse

router = APIRouter(tags=["Knowledge Graph"])


@router.get("/papers/{paper_id}/graph", response_model=KnowledgeGraphResponse)
async def get_paper_graph(
    paper_id: str,
    entity_type: Optional[str] = Query(default=None),
    relation_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    min_entity_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    min_relation_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    hide_concepts: bool = Query(default=False),
    domain: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> KnowledgeGraphResponse:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)

    stmt = select(ResearchGraph).where(
        ResearchGraph.paper_id == paper_id, ResearchGraph.scope == "paper"
    )
    graph_row = (await db.execute(stmt)).scalar_one_or_none()
    if not graph_row:
        payload = {
            "scope": "paper",
            "paper_id": paper_id,
            "node_count": 0,
            "edge_count": 0,
            "entity_types": [],
            "relation_types": [],
            "domains": [],
            "papers": [{"id": paper.id, "title": paper.title}],
            "nodes": [],
            "edges": [],
        }
    else:
        payload = graph_row.graph_json

    filtered = filter_graph_payload(
        payload,
        entity_type=entity_type,
        relation_type=relation_type,
        search=search,
        min_entity_confidence=min_entity_confidence,
        min_relation_confidence=min_relation_confidence,
        hide_concepts=hide_concepts,
        domain=domain,
    )
    return KnowledgeGraphResponse(**filtered)


@router.get("/graph/global", response_model=KnowledgeGraphResponse)
async def get_global_graph(
    paper_ids: Optional[str] = Query(default=None, description="Comma-separated paper IDs"),
    entity_type: Optional[str] = Query(default=None),
    relation_type: Optional[str] = Query(default=None),
    search: Optional[str] = Query(default=None),
    min_entity_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    min_relation_confidence: Optional[float] = Query(default=None, ge=0.0, le=1.0),
    hide_concepts: bool = Query(default=False),
    domain: Optional[str] = Query(default=None),
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> KnowledgeGraphResponse:
    _, current_user = auth_pair
    selected_ids: Optional[List[str]] = None
    if paper_ids:
        selected_ids = [pid.strip() for pid in paper_ids.split(",") if pid.strip()]
    elif current_user is not None:
        user_papers = (
            await db.execute(select(ResearchPaper.id).where(ResearchPaper.user_id == current_user.id))
        ).scalars().all()
        selected_ids = list(user_papers)
        if not selected_ids:
            return KnowledgeGraphResponse(
                scope="global",
                paper_id=None,
                node_count=0,
                edge_count=0,
                entity_types=[],
                relation_types=[],
                domains=[],
                papers=[],
                nodes=[],
                edges=[],
            )

    payload = await build_global_graph_from_db(db, paper_ids=selected_ids)
    filtered = filter_graph_payload(
        payload,
        entity_type=entity_type,
        relation_type=relation_type,
        search=search,
        min_entity_confidence=min_entity_confidence,
        min_relation_confidence=min_relation_confidence,
        hide_concepts=hide_concepts,
        domain=domain,
    )
    return KnowledgeGraphResponse(**filtered)
