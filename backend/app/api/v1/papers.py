"""Papers CRUD, upload, background analysis trigger, and analysis result endpoints."""

import asyncio
from typing import List, Optional

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, UploadFile
from fastapi.responses import Response
from sqlalchemy import delete, func, select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from app.core.exceptions import InvalidUploadError, PaperNotFoundError
from app.core.security import get_optional_session_and_user
from app.database.models import (
    ModelPrediction,
    PaperMetadata,
    PaperSection,
    ResearchGraph,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
    UserAccount,
    UserSession,
    new_uuid,
)
from app.database.session import get_db
from app.schemas import (
    CategoryScore,
    ClassificationResponse,
    EntitiesRelationsResponse,
    PaperAnalyzeRequest,
    PaperAnalyzeResponse,
    PaperDetailResponse,
    PaperListItem,
    PaperMetadataOut,
    PaperSectionOut,
    PaperUploadResponse,
    PaperUploadTextRequest,
    ScientificEntityOut,
    ScientificRelationOut,
    SummaryItem,
    SummaryResponse,
)
from app.services.analysis_service import (
    request_paper_cancellation,
    run_paper_analysis_background,
)
from app.services.storage_service import StorageService, validate_upload_bytes

router = APIRouter(prefix="/papers", tags=["Papers"])


async def _build_paper_list_item(db: AsyncSession, paper: ResearchPaper) -> PaperListItem:
    cls_stmt = select(ModelPrediction).where(
        ModelPrediction.paper_id == paper.id, ModelPrediction.task == "classification"
    )
    cls_pred = (await db.execute(cls_stmt)).scalar_one_or_none()

    ent_count = (
        await db.execute(
            select(func.count(ScientificEntity.id)).where(ScientificEntity.paper_id == paper.id)
        )
    ).scalar_one()
    rel_count = (
        await db.execute(
            select(func.count(ScientificRelation.id)).where(ScientificRelation.paper_id == paper.id)
        )
    ).scalar_one()

    return PaperListItem(
        id=paper.id,
        title=paper.title,
        filename=paper.filename,
        source_type=paper.source_type,
        file_size_bytes=paper.file_size_bytes,
        page_count=paper.page_count,
        char_count=paper.char_count,
        status=paper.status,
        current_stage=paper.current_stage,
        progress_pct=paper.progress_pct,
        error_message=paper.error_message,
        predicted_category=cls_pred.predicted_label if cls_pred else None,
        classification_confidence=cls_pred.confidence if cls_pred else None,
        entity_count=ent_count or 0,
        relation_count=rel_count or 0,
        created_at=paper.created_at,
        updated_at=paper.updated_at,
    )


@router.post("/upload", response_model=PaperUploadResponse, status_code=201)
async def upload_paper(
    file: Optional[UploadFile] = File(default=None),
    title: Optional[str] = Form(default=None),
    text: Optional[str] = Form(default=None),
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> PaperUploadResponse:
    """Upload a scientific PDF/TXT file or submit raw scientific text."""
    _, current_user = auth_pair
    storage = StorageService()
    paper_id = new_uuid()

    if file is not None:
        raw_bytes = await file.read()
        safe_name, source_type = validate_upload_bytes(file.filename or "paper.pdf", raw_bytes)
        stored_path = storage.save_original_file(paper_id, safe_name, raw_bytes)
        display_title = (title or safe_name.rsplit(".", 1)[0]).strip()[:500]
        file_size = len(raw_bytes)
    elif text is not None and text.strip():
        cleaned_input = text.strip()
        if len(cleaned_input) < 50:
            raise InvalidUploadError("Pasted text must contain at least 50 characters.")
        source_type = "text"
        safe_name = "pasted_text.txt"
        stored_path = storage.save_raw_text(paper_id, cleaned_input)
        first_line = next((ln.strip() for ln in cleaned_input.splitlines() if ln.strip()), "")
        auto_title = first_line if (first_line and len(first_line.split()) <= 24 and not first_line.endswith(".")) else "Untitled Scientific Text"
        display_title = (title.strip() if title and title.strip() else auto_title)[:500]
        file_size = len(cleaned_input.encode("utf-8"))
    else:
        raise InvalidUploadError(
            "Provide either a PDF/TXT file via 'file' or raw scientific text via 'text'."
        )

    paper = ResearchPaper(
        id=paper_id,
        user_id=current_user.id if current_user else None,
        title=display_title,
        filename=safe_name,
        source_type=source_type,
        original_file_path=str(stored_path),
        file_size_bytes=file_size,
        status="uploaded",
        current_stage="Ready for analysis",
        progress_pct=5,
    )
    db.add(paper)
    await db.commit()

    return PaperUploadResponse(
        paper_id=paper_id,
        title=display_title,
        filename=safe_name,
        source_type=source_type,
        file_size_bytes=file_size,
        status=paper.status,
        message="Paper uploaded and stored successfully. Call /api/v1/papers/analyze to run NLP pipelines.",
    )


@router.post("/upload-text", response_model=PaperUploadResponse, status_code=201)
async def upload_paper_json(
    payload: PaperUploadTextRequest,
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> PaperUploadResponse:
    """JSON convenience endpoint for pasting raw scientific text."""
    _, current_user = auth_pair
    storage = StorageService()
    paper_id = new_uuid()
    cleaned_input = payload.text.strip()
    stored_path = storage.save_raw_text(paper_id, cleaned_input)
    first_line = next((ln.strip() for ln in cleaned_input.splitlines() if ln.strip()), "")
    auto_title = first_line if (first_line and len(first_line.split()) <= 24 and not first_line.endswith(".")) else "Untitled Scientific Text"
    display_title = (payload.title.strip() if payload.title and payload.title.strip() else auto_title)[:500]

    paper = ResearchPaper(
        id=paper_id,
        user_id=current_user.id if current_user else None,
        title=display_title,
        filename="pasted_text.txt",
        source_type="text",
        original_file_path=str(stored_path),
        file_size_bytes=len(cleaned_input.encode("utf-8")),
        status="uploaded",
        current_stage="Ready for analysis",
        progress_pct=5,
    )
    db.add(paper)
    await db.commit()

    return PaperUploadResponse(
        paper_id=paper_id,
        title=display_title,
        filename="pasted_text.txt",
        source_type="text",
        file_size_bytes=paper.file_size_bytes,
        status=paper.status,
        message="Scientific text uploaded successfully.",
    )


@router.post("/analyze", response_model=PaperAnalyzeResponse, status_code=202)
async def analyze_paper(
    payload: PaperAnalyzeRequest,
    background_tasks: BackgroundTasks,
    db: AsyncSession = Depends(get_db),
) -> PaperAnalyzeResponse:
    paper = await db.get(ResearchPaper, payload.paper_id)
    if not paper:
        raise PaperNotFoundError(payload.paper_id)

    if paper.status in {"queued", "extracting", "classifying", "extracting_entities", "summarizing", "building_graph"}:
        return PaperAnalyzeResponse(
            paper_id=paper.id,
            status=paper.status,
            message="Analysis is already in progress for this paper.",
        )

    if paper.status == "completed" and not payload.force_reanalyze:
        return PaperAnalyzeResponse(
            paper_id=paper.id,
            status="completed",
            message="Paper has already been analyzed. Pass force_reanalyze=true to re-run.",
        )

    paper.status = "queued"
    paper.current_stage = "Queued for NLP analysis"
    paper.progress_pct = 8
    paper.error_message = None
    paper.cancel_requested = 0
    await db.commit()

    background_tasks.add_task(run_paper_analysis_background, paper.id)
    return PaperAnalyzeResponse(
        paper_id=paper.id,
        status="queued",
        message="Background NLP analysis started.",
    )


@router.post("/{paper_id}/cancel", response_model=PaperAnalyzeResponse)
async def cancel_paper_analysis(
    paper_id: str,
    db: AsyncSession = Depends(get_db),
) -> PaperAnalyzeResponse:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)
    await request_paper_cancellation(db, paper_id)
    return PaperAnalyzeResponse(
        paper_id=paper_id,
        status="cancelling",
        message="Cancellation requested; active pipeline stage will halt cleanly.",
    )


@router.get("", response_model=List[PaperListItem])
async def list_papers(
    search: Optional[str] = Query(default=None),
    category: Optional[str] = Query(default=None),
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=200),
    offset: int = Query(default=0, ge=0),
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> List[PaperListItem]:
    _, current_user = auth_pair
    stmt = select(ResearchPaper).order_by(ResearchPaper.created_at.desc())
    if current_user is not None:
        stmt = stmt.where(ResearchPaper.user_id == current_user.id)
    if search:
        stmt = stmt.where(ResearchPaper.title.ilike(f"%{search.strip()}%"))
    if status:
        stmt = stmt.where(ResearchPaper.status == status.strip())
    stmt = stmt.offset(offset).limit(limit)

    papers = (await db.execute(stmt)).scalars().all()
    items = [await _build_paper_list_item(db, p) for p in papers]
    if category:
        cat_lower = category.strip().lower()
        items = [i for i in items if (i.predicted_category or "").lower() == cat_lower]
    return items


@router.get("/{paper_id}", response_model=PaperDetailResponse)
async def get_paper(
    paper_id: str,
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> PaperDetailResponse:
    _, current_user = auth_pair
    stmt = (
        select(ResearchPaper)
        .options(
            selectinload(ResearchPaper.metadata_record),
            selectinload(ResearchPaper.sections),
            selectinload(ResearchPaper.predictions),
            selectinload(ResearchPaper.graphs),
        )
        .where(ResearchPaper.id == paper_id)
    )
    paper = (await db.execute(stmt)).scalar_one_or_none()
    if not paper:
        raise PaperNotFoundError(paper_id)
    if current_user is not None and paper.user_id and paper.user_id != current_user.id:
        raise PaperNotFoundError(paper_id)

    base = await _build_paper_list_item(db, paper)
    meta_out = None
    if paper.metadata_record:
        m = paper.metadata_record
        meta_out = PaperMetadataOut(
            title=m.title,
            authors=m.authors or [],
            abstract=m.abstract,
            publication_year=m.publication_year,
            doi=m.doi,
            detected_category=m.detected_category,
            raw_metadata=m.raw_metadata,
        )

    sections_out = [
        PaperSectionOut(
            id=s.id,
            section_name=s.section_name,
            section_type=s.section_type,
            order_index=s.order_index,
            start_page=s.start_page,
            end_page=s.end_page,
            content=s.content,
            token_count=s.token_count,
        )
        for s in sorted(paper.sections, key=lambda x: x.order_index)
    ]

    pred_tasks = {p.task for p in paper.predictions}
    return PaperDetailResponse(
        **base.model_dump(),
        metadata=meta_out,
        sections=sections_out,
        has_classification="classification" in pred_tasks,
        has_entities=base.entity_count > 0,
        has_summary="summarization" in pred_tasks,
        has_graph=any(g.scope == "paper" for g in paper.graphs),
    )


@router.delete("/{paper_id}")
async def delete_paper(
    paper_id: str,
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> dict:
    _, current_user = auth_pair
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)
    if current_user is not None and paper.user_id and paper.user_id != current_user.id:
        raise PaperNotFoundError(paper_id)

    await db.delete(paper)
    await db.execute(delete(ResearchGraph).where(ResearchGraph.scope == "global"))
    await db.commit()

    StorageService().delete_paper_dir(paper_id)
    return {"deleted": True, "paper_id": paper_id}


@router.get("/{paper_id}/classification", response_model=ClassificationResponse)
async def get_paper_classification(
    paper_id: str, db: AsyncSession = Depends(get_db)
) -> ClassificationResponse:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)

    stmt = select(ModelPrediction).where(
        ModelPrediction.paper_id == paper_id, ModelPrediction.task == "classification"
    )
    pred = (await db.execute(stmt)).scalar_one_or_none()
    if not pred:
        raise PaperNotFoundError(f"{paper_id} (classification not yet available)")

    raw_cls = dict(pred.raw_output or {})
    top_preds = [CategoryScore(**item) for item in (pred.top_predictions or [])]
    disclaimer = (
        "Predicted by fine-tuned SciBERT domain classifier (calibrated confidence is not proof of factual correctness)."
        if pred.model_status == "fine_tuned"
        else "Generated in development fallback mode using base SciBERT checkpoint (not yet fine-tuned on arXiv categories). Confidence is not proof of correctness."
    )
    return ClassificationResponse(
        paper_id=paper_id,
        model_name=pred.model_name,
        model_version=pred.model_version,
        model_status=pred.model_status,
        predicted_label=pred.predicted_label or "Unknown",
        confidence=pred.confidence or 0.0,
        top_predictions=top_preds,
        probability_distribution=pred.probability_distribution or {},
        multi_label_domains=list(raw_cls.get("multi_label_domains") or []),
        calibrated=bool(raw_cls.get("calibrated", False)),
        temperature=float(raw_cls.get("temperature", 1.0)),
        calibration_ece=raw_cls.get("calibration_ece"),
        calibration_brier=raw_cls.get("calibration_brier"),
        low_confidence=bool(raw_cls.get("low_confidence", (pred.confidence or 0.0) < 0.40)),
        uncertainty_message=raw_cls.get("uncertainty_message"),
        inference_time_ms=pred.inference_time_ms,
        disclaimer=disclaimer,
    )


@router.get("/{paper_id}/entities", response_model=EntitiesRelationsResponse)
async def get_paper_entities(
    paper_id: str,
    entity_type: Optional[str] = Query(default=None),
    relation_type: Optional[str] = Query(default=None),
    db: AsyncSession = Depends(get_db),
) -> EntitiesRelationsResponse:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)

    ent_stmt = select(ScientificEntity).where(ScientificEntity.paper_id == paper_id)
    if entity_type:
        ent_stmt = ent_stmt.where(ScientificEntity.entity_type == entity_type)
    entities = (await db.execute(ent_stmt)).scalars().all()

    rel_stmt = (
        select(ScientificRelation)
        .options(
            selectinload(ScientificRelation.subject_entity),
            selectinload(ScientificRelation.object_entity),
        )
        .where(ScientificRelation.paper_id == paper_id)
    )
    if relation_type:
        rel_stmt = rel_stmt.where(ScientificRelation.relation_type == relation_type)
    relations = (await db.execute(rel_stmt)).scalars().all()

    from app.services.model_registry import get_model_registry

    status = (
        entities[0].model_status
        if entities
        else get_model_registry().resolve_model_status("entity_relation")
    )
    return EntitiesRelationsResponse(
        paper_id=paper_id,
        model_status=status,
        entity_count=len(entities),
        relation_count=len(relations),
        entities=[
            ScientificEntityOut(
                id=e.id,
                entity_text=e.entity_text,
                normalized_text=e.normalized_text,
                entity_type=e.entity_type,
                start_char=e.start_char,
                end_char=e.end_char,
                page_number=e.page_number,
                source_sentence=e.source_sentence,
                confidence=e.confidence,
                model_status=e.model_status,
            )
            for e in entities
        ],
        relations=[
            ScientificRelationOut(
                id=r.id,
                subject_entity_id=r.subject_entity_id,
                subject_text=r.subject_entity.entity_text if r.subject_entity else "",
                subject_type=r.subject_entity.entity_type if r.subject_entity else "",
                relation_type=r.relation_type,
                object_entity_id=r.object_entity_id,
                object_text=r.object_entity.entity_text if r.object_entity else "",
                object_type=r.object_entity.entity_type if r.object_entity else "",
                source_sentence=r.source_sentence,
                page_number=r.page_number,
                confidence=r.confidence,
                model_status=r.model_status,
            )
            for r in relations
        ],
    )


from pydantic import BaseModel, Field


class PaperTitleUpdateRequest(BaseModel):
    title: str = Field(..., min_length=3, max_length=500)


@router.patch("/{paper_id}/title")
async def update_paper_title(
    paper_id: str,
    payload: PaperTitleUpdateRequest,
    db: AsyncSession = Depends(get_db),
) -> dict:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)
    new_title = payload.title.strip()[:500]
    paper.title = new_title

    meta_stmt = select(PaperMetadata).where(PaperMetadata.paper_id == paper_id)
    meta = (await db.execute(meta_stmt)).scalar_one_or_none()
    if meta:
        meta.title = new_title
        raw = dict(meta.raw_metadata or {})
        raw["title_source"] = "user_edited"
        meta.raw_metadata = raw

    graph_stmt = select(ResearchGraph).where(
        ResearchGraph.paper_id == paper_id, ResearchGraph.scope == "paper"
    )
    graph_row = (await db.execute(graph_stmt)).scalar_one_or_none()
    if graph_row and isinstance(graph_row.graph_json, dict):
        gjson = dict(graph_row.graph_json)
        paper_node_id = f"paper::{paper_id}"
        for n in gjson.get("nodes", []):
            if n.get("id") == paper_node_id:
                n["label"] = new_title
                n["normalized_label"] = new_title.lower()
            if paper_id in (n.get("paper_ids") or []):
                n["paper_titles"] = [
                    new_title if pid == paper_id else t
                    for pid, t in zip(n.get("paper_ids", []), n.get("paper_titles", []))
                ]
        for e in gjson.get("edges", []):
            if e.get("paper_id") == paper_id:
                e["paper_title"] = new_title
        for p_item in gjson.get("papers", []):
            if p_item.get("id") == paper_id:
                p_item["title"] = new_title
        graph_row.graph_json = gjson

    await db.commit()
    return {"paper_id": paper_id, "title": new_title, "title_source": "user_edited"}


@router.get("/{paper_id}/summary", response_model=SummaryResponse)
async def get_paper_summary(
    paper_id: str, db: AsyncSession = Depends(get_db)
) -> SummaryResponse:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        raise PaperNotFoundError(paper_id)

    stmt = select(ModelPrediction).where(
        ModelPrediction.paper_id == paper_id, ModelPrediction.task == "summarization"
    )
    pred = (await db.execute(stmt)).scalar_one_or_none()
    if not pred:
        raise PaperNotFoundError(f"{paper_id} (summary not yet available)")

    raw_sum = dict(pred.raw_output or {})
    return SummaryResponse(
        paper_id=paper_id,
        model_name=pred.model_name,
        model_version=pred.model_version,
        model_status=pred.model_status,
        short_summary=pred.short_summary or "",
        short_summary_provenance=raw_sum.get("short_summary_provenance", "Paraphrased from Source"),
        detailed_summary=pred.detailed_summary or "",
        detailed_summary_provenance=raw_sum.get("detailed_summary_provenance", "Paraphrased from Source"),
        key_contributions=[SummaryItem(**c) for c in (pred.key_contributions or [])],
        limitations=[SummaryItem(**l) for l in (pred.limitations or [])],
        research_problem=[SummaryItem(**x) for x in (raw_sum.get("research_problem") or [])],
        proposed_methodology=[SummaryItem(**x) for x in (raw_sum.get("proposed_methodology") or [])],
        major_findings=[SummaryItem(**x) for x in (raw_sum.get("major_findings") or [])],
        future_directions=[SummaryItem(**x) for x in (raw_sum.get("future_directions") or [])],
        chunk_summaries=pred.chunk_summaries or [],
        inference_time_ms=pred.inference_time_ms,
        provenance_notice=(
            "Model-generated summaries are synthesized from extracted paper sections and validated against "
            "source text. Source-grounded items retain their original section, sentence, and page references."
        ),
    )


@router.get("/{paper_id}/report")
async def download_paper_pdf_report(
    paper_id: str,
    auth_pair: tuple[Optional[UserSession], Optional[UserAccount]] = Depends(get_optional_session_and_user),
    db: AsyncSession = Depends(get_db),
) -> Response:
    """Export a structured multi-page PDF report for an analyzed research paper."""
    _, current_user = auth_pair
    stmt = (
        select(ResearchPaper)
        .options(
            selectinload(ResearchPaper.metadata_record),
            selectinload(ResearchPaper.sections),
            selectinload(ResearchPaper.predictions),
            selectinload(ResearchPaper.entities),
        )
        .where(ResearchPaper.id == paper_id)
    )
    paper = (await db.execute(stmt)).scalar_one_or_none()
    if not paper:
        raise PaperNotFoundError(paper_id)
    if current_user is not None and paper.user_id and paper.user_id != current_user.id:
        raise PaperNotFoundError(paper_id)

    rel_stmt = (
        select(ScientificRelation)
        .options(
            selectinload(ScientificRelation.subject_entity),
            selectinload(ScientificRelation.object_entity),
        )
        .where(ScientificRelation.paper_id == paper_id)
    )
    relations = (await db.execute(rel_stmt)).scalars().all()

    cls_pred = next((p for p in paper.predictions if p.task == "classification"), None)
    sum_pred = next((p for p in paper.predictions if p.task == "summarization"), None)

    from app.services.report_generator import build_paper_pdf_report

    pdf_bytes = build_paper_pdf_report(
        paper=paper,
        metadata=paper.metadata_record,
        classification=cls_pred,
        summarization=sum_pred,
        sections=paper.sections,
        entities=paper.entities,
        relations=relations,
    )
    safe_slug = "".join(c if c.isalnum() or c in "-_" else "_" for c in (paper.title or "report")[:48]).strip("_") or "report"
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="Looma-{safe_slug}.pdf"'},
    )
