"""Background analysis orchestration connecting document processing, 3 NLP models, and Knowledge Graph."""

import asyncio
from pathlib import Path
from typing import Optional

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.logging import get_logger
from app.database.models import (
    ModelPrediction,
    PaperMetadata,
    PaperSection,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
    new_uuid,
)
from app.database.session import AsyncSessionLocal
from app.graph.builder import build_paper_graph_payload, persist_paper_and_global_graphs
from app.services.document_processor import (
    DocumentExtractionError,
    ExtractedDocument,
    process_pdf_file,
    process_plain_text,
)
from app.services.storage_service import StorageService
from app.utils.text_utils import normalize_entity_name

logger = get_logger(__name__)


class AnalysisCancelledError(Exception):
    pass


async def request_paper_cancellation(db: AsyncSession, paper_id: str) -> None:
    paper = await db.get(ResearchPaper, paper_id)
    if paper:
        paper.cancel_requested = 1
        await db.commit()


async def _update_stage(
    db: AsyncSession, paper_id: str, status: str, stage: str, progress: int
) -> None:
    paper = await db.get(ResearchPaper, paper_id)
    if not paper:
        return
    if paper.cancel_requested:
        raise AnalysisCancelledError("Analysis cancelled by user request.")
    paper.status = status
    paper.current_stage = stage
    paper.progress_pct = progress
    await db.commit()


async def run_paper_analysis_background(paper_id: str) -> None:
    """Async entrypoint invoked by FastAPI BackgroundTasks."""
    storage = StorageService()
    async with AsyncSessionLocal() as db:
        try:
            paper = await db.get(ResearchPaper, paper_id)
            if not paper:
                return

            # Clear previous analysis outputs if re-analyzing
            await db.execute(delete(PaperSection).where(PaperSection.paper_id == paper_id))
            await db.execute(delete(PaperMetadata).where(PaperMetadata.paper_id == paper_id))
            await db.execute(delete(ModelPrediction).where(ModelPrediction.paper_id == paper_id))
            await db.execute(delete(ScientificRelation).where(ScientificRelation.paper_id == paper_id))
            await db.execute(delete(ScientificEntity).where(ScientificEntity.paper_id == paper_id))
            await db.commit()

            # Stage 1: Document Extraction
            await _update_stage(db, paper_id, "extracting", "Extracting PDF/text and detecting sections", 15)
            file_path = Path(paper.original_file_path or "")
            # Preserve explicit title if user supplied one distinct from the filename stem
            filename_stem = Path(paper.filename).stem
            explicit_title = (
                paper.title
                if paper.title and paper.title != filename_stem and paper.title != "Untitled Scientific Text"
                else None
            )
            if paper.source_type == "pdf":
                extracted: ExtractedDocument = await asyncio.to_thread(
                    process_pdf_file, file_path, paper.title, explicit_title
                )
            else:
                raw_text = file_path.read_text(encoding="utf-8", errors="replace")
                extracted = await asyncio.to_thread(
                    process_plain_text, raw_text, explicit_title or paper.title
                )

            extracted_path = storage.save_extracted_json(
                paper_id,
                {
                    "title": extracted.title,
                    "authors": extracted.authors,
                    "abstract": extracted.abstract,
                    "publication_year": extracted.publication_year,
                    "doi": extracted.doi,
                    "page_count": extracted.page_count,
                    "warnings": extracted.warnings,
                    "pages": [
                        {"page_number": p.page_number, "text": p.cleaned_text}
                        for p in extracted.pages
                    ],
                },
            )

            paper = await db.get(ResearchPaper, paper_id)
            assert paper is not None
            paper.title = extracted.title
            paper.extracted_text_path = str(extracted_path)
            paper.page_count = extracted.page_count
            paper.char_count = len(extracted.full_text)

            meta_row = PaperMetadata(
                paper_id=paper_id,
                title=extracted.title,
                authors=extracted.authors,
                abstract=extracted.abstract,
                publication_year=extracted.publication_year,
                doi=extracted.doi,
                raw_metadata=extracted.raw_metadata,
            )
            db.add(meta_row)

            section_rows = []
            for sec in extracted.sections:
                s_row = PaperSection(
                    id=new_uuid(),
                    paper_id=paper_id,
                    section_name=sec.section_name,
                    section_type=sec.section_type,
                    order_index=sec.order_index,
                    start_page=sec.start_page,
                    end_page=sec.end_page,
                    content=sec.content,
                    token_count=sec.token_count,
                )
                db.add(s_row)
                section_rows.append(s_row)
            await db.commit()

            # Stage 2: Model 1 — Domain Classification
            await _update_stage(
                db, paper_id, "classifying", "Model 1: Running SciBERT research domain classification", 35
            )
            from app.pipelines.classification_pipeline import (
                build_weighted_classification_input,
                get_classification_pipeline,
            )

            cls_pipeline = get_classification_pipeline()
            cls_input = build_weighted_classification_input(extracted)
            cls_result = await asyncio.to_thread(cls_pipeline.predict, cls_input)

            meta_row.detected_category = cls_result["predicted_label"]
            db.add(
                ModelPrediction(
                    paper_id=paper_id,
                    task="classification",
                    model_name=cls_result["model_name"],
                    model_version=cls_result["model_version"],
                    model_status=cls_result["model_status"],
                    predicted_label=cls_result["predicted_label"],
                    confidence=cls_result["confidence"],
                    top_predictions=cls_result["top_predictions"],
                    probability_distribution=cls_result["probability_distribution"],
                    inference_time_ms=cls_result["inference_time_ms"],
                    raw_output=cls_result,
                )
            )
            storage.save_artifact_json(paper_id, "classification", cls_result)
            await db.commit()

            # Stage 3: Model 2 — Entity & Relation Extraction
            await _update_stage(
                db,
                paper_id,
                "extracting_entities",
                "Model 2: Running SciBERT scientific NER & relation extraction",
                58,
            )
            from app.pipelines.entity_relation_pipeline import get_entity_relation_pipeline

            er_pipeline = get_entity_relation_pipeline()
            er_result = await asyncio.to_thread(er_pipeline.extract_from_document, extracted, section_rows)

            entity_rows = []
            temp_to_db_id = {}
            for idx, ent in enumerate(er_result["entities"]):
                ent_id = new_uuid()
                temp_to_db_id[ent["temp_id"]] = ent_id
                row = ScientificEntity(
                    id=ent_id,
                    paper_id=paper_id,
                    section_id=ent.get("section_id"),
                    entity_text=ent["entity_text"],
                    normalized_text=normalize_entity_name(ent["entity_text"]),
                    entity_type=ent["entity_type"],
                    start_char=ent.get("start_char"),
                    end_char=ent.get("end_char"),
                    page_number=ent.get("page_number"),
                    source_sentence=ent["source_sentence"],
                    confidence=ent["confidence"],
                    model_status=er_result["model_status"],
                )
                db.add(row)
                entity_rows.append(row)

            relation_rows = []
            for rel in er_result["relations"]:
                subj_id = temp_to_db_id.get(rel["subject_temp_id"])
                obj_id = temp_to_db_id.get(rel["object_temp_id"])
                if not subj_id or not obj_id:
                    continue
                r_row = ScientificRelation(
                    id=new_uuid(),
                    paper_id=paper_id,
                    subject_entity_id=subj_id,
                    object_entity_id=obj_id,
                    relation_type=rel["relation_type"],
                    source_sentence=rel["source_sentence"],
                    page_number=rel.get("page_number"),
                    confidence=rel["confidence"],
                    model_status=er_result["model_status"],
                )
                db.add(r_row)
                relation_rows.append(r_row)

            storage.save_artifact_json(paper_id, "entities_relations", er_result)
            await db.commit()

            # Stage 4: Model 3 — Section-Aware Summarization
            await _update_stage(
                db,
                paper_id,
                "summarizing",
                "Model 3: Running T5-small section-aware scientific summarization",
                78,
            )
            from app.pipelines.summarization_pipeline import get_summarization_pipeline

            sum_pipeline = get_summarization_pipeline()
            sum_result = await asyncio.to_thread(sum_pipeline.summarize_document, extracted)

            db.add(
                ModelPrediction(
                    paper_id=paper_id,
                    task="summarization",
                    model_name=sum_result["model_name"],
                    model_version=sum_result["model_version"],
                    model_status=sum_result["model_status"],
                    short_summary=sum_result["short_summary"],
                    detailed_summary=sum_result["detailed_summary"],
                    key_contributions=sum_result["key_contributions"],
                    limitations=sum_result["limitations"],
                    chunk_summaries=sum_result["chunk_summaries"],
                    inference_time_ms=sum_result["inference_time_ms"],
                    raw_output=sum_result,
                )
            )
            storage.save_artifact_json(paper_id, "summary", sum_result)
            await db.commit()

            # Stage 5: Knowledge Graph Construction
            await _update_stage(
                db,
                paper_id,
                "building_graph",
                "Constructing evidence-grounded Research Knowledge Graph",
                92,
            )
            paper_graph = build_paper_graph_payload(
                paper=paper,
                metadata=meta_row,
                entities=entity_rows,
                relations=relation_rows,
                predicted_domain=cls_result["predicted_label"],
            )
            await persist_paper_and_global_graphs(db, paper_id, paper_graph)
            storage.save_artifact_json(paper_id, "graph", paper_graph)

            paper = await db.get(ResearchPaper, paper_id)
            if paper:
                paper.status = "completed"
                paper.current_stage = "Analysis complete"
                paper.progress_pct = 100
                await db.commit()

        except AnalysisCancelledError as exc:
            logger.info("Paper %s cancelled: %s", paper_id, exc)
            await db.rollback()
            paper = await db.get(ResearchPaper, paper_id)
            if paper:
                paper.status = "cancelled"
                paper.current_stage = "Cancelled by user"
                paper.error_message = str(exc)
                await db.commit()
        except DocumentExtractionError as exc:
            logger.warning("Extraction failed for paper %s: %s", paper_id, exc)
            await db.rollback()
            paper = await db.get(ResearchPaper, paper_id)
            if paper:
                paper.status = "failed"
                paper.current_stage = "Document extraction failed"
                paper.error_message = str(exc)
                await db.commit()
        except Exception as exc:
            logger.exception("Analysis failed for paper %s: %s", paper_id, exc)
            await db.rollback()
            paper = await db.get(ResearchPaper, paper_id)
            if paper:
                paper.status = "failed"
                paper.current_stage = "Analysis failed"
                paper.error_message = str(exc)
                await db.commit()
