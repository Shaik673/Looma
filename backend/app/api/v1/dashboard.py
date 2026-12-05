"""Real-time user activity and scientific pipeline analytics endpoint for /dashboard."""

from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List

from fastapi import APIRouter, Depends
from sqlalchemy import desc, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.security import require_current_user
from app.database.models import (
    ActivityEvent,
    ModelPrediction,
    PaperMetadata,
    ResearchGraph,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
    UserAccount,
)
from app.database.session import get_db

router = APIRouter(prefix="/dashboard", tags=["Dashboard"])


@router.get("/analytics")
async def get_dashboard_analytics(
    user: UserAccount = Depends(require_current_user),
    db: AsyncSession = Depends(get_db),
) -> Dict[str, Any]:
    papers = (await db.execute(select(ResearchPaper).order_by(desc(ResearchPaper.created_at)))).scalars().all()
    metas = (await db.execute(select(PaperMetadata))).scalars().all()
    preds = (await db.execute(select(ModelPrediction))).scalars().all()
    entities = (await db.execute(select(ScientificEntity))).scalars().all()
    relations = (await db.execute(select(ScientificRelation))).scalars().all()
    events = (
        await db.execute(select(ActivityEvent).order_by(desc(ActivityEvent.created_at)).limit(25))
    ).scalars().all()

    completed_papers = [p for p in papers if p.status == "completed"]
    active_papers = [
        p for p in papers
        if p.status in {"queued", "extracting", "classifying", "extracting_entities", "summarizing", "building_graph"}
    ]

    # Domain distribution
    domain_counts = Counter(m.detected_category for m in metas if m.detected_category)
    domain_distribution = [
        {"domain": dom, "count": cnt}
        for dom, cnt in domain_counts.most_common(8)
    ]

    # Entity type distribution
    entity_type_counts = Counter(e.entity_type for e in entities)
    entity_distribution = [
        {"type": etype, "count": cnt}
        for etype, cnt in entity_type_counts.most_common()
    ]

    # Relation type distribution
    relation_type_counts = Counter(r.relation_type for r in relations)
    relation_distribution = [
        {"relation": rtype, "count": cnt}
        for rtype, cnt in relation_type_counts.most_common(8)
    ]

    # Average inference latency per model task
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

    # 7-day activity timeline
    now = datetime.now(timezone.utc)
    day_buckets: Dict[str, Dict[str, int]] = {}
    for offset in range(6, -1, -1):
        d_str = (now - timedelta(days=offset)).strftime("%b %d")
        day_buckets[d_str] = {"date": d_str, "papers": 0, "events": 0}

    for p in papers:
        if p.created_at:
            d_str = p.created_at.strftime("%b %d")
            if d_str in day_buckets:
                day_buckets[d_str]["papers"] += 1
    for ev in events:
        if ev.created_at:
            d_str = ev.created_at.strftime("%b %d")
            if d_str in day_buckets:
                day_buckets[d_str]["events"] += 1

    # Recent activity feed combining ActivityEvent + recent papers
    recent_feed: List[Dict[str, Any]] = [
        {
            "id": ev.id,
            "type": ev.event_type,
            "title": ev.title,
            "detail": ev.detail or "",
            "timestamp": ev.created_at.isoformat() if ev.created_at else None,
        }
        for ev in events[:12]
    ]
    for p in papers[:6]:
        recent_feed.append(
            {
                "id": f"paper-{p.id}",
                "type": f"paper_{p.status}",
                "title": p.title,
                "detail": f"Status: {p.status} • {p.page_count} page(s) • {p.current_stage}",
                "timestamp": p.updated_at.isoformat() if p.updated_at else None,
            }
        )
    recent_feed.sort(key=lambda x: x.get("timestamp") or "", reverse=True)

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
            "avg_confidence": round(
                sum(pr.confidence for pr in preds if pr.task == "classification" and pr.confidence is not None)
                / max(1, sum(1 for pr in preds if pr.task == "classification" and pr.confidence is not None)),
                4,
            ),
        },
        "activity_timeline": list(day_buckets.values()),
        "domain_distribution": domain_distribution,
        "entity_distribution": entity_distribution,
        "relation_distribution": relation_distribution,
        "latency_by_model": latency_by_model,
        "recent_activity": recent_feed[:14],
    }
