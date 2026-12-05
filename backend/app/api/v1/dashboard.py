"""Real-time user-scoped activity and scientific pipeline analytics endpoint for /dashboard."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import require_current_user
from app.database.models import (
    ModelPrediction,
    PaperMetadata,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
    UserAccount,
)
from app.database.session import get_db

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


def _build_timelines(papers: List[ResearchPaper], now: datetime) -> Dict[str, List[Dict[str, Any]]]:
    # 1. Daily (last 7 days)
    daily: Dict[str, Dict[str, Any]] = {}
    for offset in range(6, -1, -1):
        dt = now - timedelta(days=offset)
        key = dt.strftime("%Y-%m-%d")
        daily[key] = {"label": dt.strftime("%b %d"), "papers": 0, "completed": 0}

    # 2. Weekly (last 6 ISO weeks)
    weekly: Dict[str, Dict[str, Any]] = {}
    for offset in range(5, -1, -1):
        dt = now - timedelta(weeks=offset)
        iso_yr, iso_wk, _ = dt.isocalendar()
        key = f"{iso_yr}-W{iso_wk:02d}"
        weekly[key] = {"label": f"Wk {iso_wk}", "papers": 0, "completed": 0}

    # 3. Monthly (last 6 months)
    monthly: Dict[str, Dict[str, Any]] = {}
    for offset in range(5, -1, -1):
        # Approximate month stepping accurately via year/month arithmetic
        m = now.month - offset
        y = now.year
        while m <= 0:
            m += 12
            y -= 1
        key = f"{y}-{m:02d}"
        monthly[key] = {"label": datetime(y, m, 1).strftime("%b %Y"), "papers": 0, "completed": 0}

    for p in papers:
        created = p.created_at
        if not created:
            continue
        if created.tzinfo is None:
            created = created.replace(tzinfo=timezone.utc)
        is_comp = 1 if p.status == "completed" else 0

        d_key = created.strftime("%Y-%m-%d")
        if d_key in daily:
            daily[d_key]["papers"] += 1
            daily[d_key]["completed"] += is_comp

        iso_yr, iso_wk, _ = created.isocalendar()
        w_key = f"{iso_yr}-W{iso_wk:02d}"
        if w_key in weekly:
            weekly[w_key]["papers"] += 1
            weekly[w_key]["completed"] += is_comp

        m_key = f"{created.year}-{created.month:02d}"
        if m_key in monthly:
            monthly[m_key]["papers"] += 1
            monthly[m_key]["completed"] += is_comp

    return {
        "daily": list(daily.values()),
        "weekly": list(weekly.values()),
        "monthly": list(monthly.values()),
    }


@router.get("/analytics")
async def get_dashboard_analytics(
    user: UserAccount = Depends(require_current_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    now = datetime.now(timezone.utc)

    # Strictly filter to papers belonging to this authenticated user
    papers = (
        await db.execute(
            select(ResearchPaper)
            .where(ResearchPaper.user_id == user.id)
            .order_by(desc(ResearchPaper.updated_at))
        )
    ).scalars().all()
    paper_ids = [p.id for p in papers]

    if paper_ids:
        metas = (
            await db.execute(select(PaperMetadata).where(PaperMetadata.paper_id.in_(paper_ids)))
        ).scalars().all()
        preds = (
            await db.execute(select(ModelPrediction).where(ModelPrediction.paper_id.in_(paper_ids)))
        ).scalars().all()
        entities = (
            await db.execute(select(ScientificEntity).where(ScientificEntity.paper_id.in_(paper_ids)))
        ).scalars().all()
        relations = (
            await db.execute(select(ScientificRelation).where(ScientificRelation.paper_id.in_(paper_ids)))
        ).scalars().all()
    else:
        metas, preds, entities, relations = [], [], [], []

    completed_papers = [p for p in papers if p.status == "completed"]
    active_papers = [
        p for p in papers
        if p.status in {"queued", "extracting", "classifying", "extracting_entities", "summarizing", "building_graph"}
    ]

    meta_by_paper = {m.paper_id: m for m in metas}

    domain_counts = Counter(m.detected_category for m in metas if m.detected_category)
    domain_distribution = [
        {"domain": dom, "count": cnt} for dom, cnt in domain_counts.most_common(8)
    ]

    entity_type_counts = Counter(e.entity_type for e in entities)
    entity_distribution = [
        {"type": etype, "count": cnt} for etype, cnt in entity_type_counts.most_common()
    ]

    relation_type_counts = Counter(r.relation_type for r in relations)
    relation_distribution = [
        {"relation": rtype, "count": cnt} for rtype, cnt in relation_type_counts.most_common(8)
    ]

    latency_buckets: Dict[str, List[float]] = defaultdict(list)
    for pr in preds:
        if pr.inference_time_ms is not None:
            latency_buckets[pr.task].append(float(pr.inference_time_ms))
    latency_by_model = [
        {
            "task": task.replace("_", " ").title(),
            "avg_ms": round(sum(vals) / len(vals), 1),
            "runs": len(vals),
        }
        for task, vals in latency_buckets.items()
    ]

    cls_confs = [pr.confidence for pr in preds if pr.task == "classification" and pr.confidence is not None]
    avg_conf = round(sum(cls_confs) / len(cls_confs), 4) if cls_confs else 0.0

    timelines = _build_timelines(papers, now)

    # Live Activity Feed ONLY contains the history of research papers analyzed by this user
    recent_feed: List[Dict[str, Any]] = []
    for p in papers[:15]:
        meta = meta_by_paper.get(p.id)
        domain = meta.detected_category if meta and meta.detected_category else "Pending domain"
        recent_feed.append(
            {
                "id": p.id,
                "paper_id": p.id,
                "status": p.status,
                "title": p.title,
                "domain": domain,
                "detail": f"Status: {p.status} • {p.page_count} page(s) • {p.current_stage}",
                "timestamp": (p.updated_at or p.created_at).isoformat() if (p.updated_at or p.created_at) else None,
            }
        )

    return {
        "generated_at": now.isoformat(),
        "user": {
            "id": user.id,
            "full_name": user.full_name,
            "email": user.email,
        },
        "kpis": {
            "total_papers": len(papers),
            "completed_papers": len(completed_papers),
            "active_jobs": len(active_papers),
            "total_entities": len(entities),
            "total_relations": len(relations),
            "avg_confidence": avg_conf,
        },
        "timelines": timelines,
        "domain_distribution": domain_distribution,
        "entity_distribution": entity_distribution,
        "relation_distribution": relation_distribution,
        "latency_by_model": latency_by_model,
        "recent_activity": recent_feed,
    }
