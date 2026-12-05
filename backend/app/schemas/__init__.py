"""Pydantic API schemas for Looma."""

from datetime import datetime
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: str
    app_name: str
    environment: str
    database_connected: bool
    database_dialect: str
    torch_device: str
    low_memory_mode: bool
    models_summary: Dict[str, str]


class PaperUploadTextRequest(BaseModel):
    title: Optional[str] = Field(default=None, max_length=512)
    text: str = Field(..., min_length=50, description="Raw scientific paper text")


class PaperUploadResponse(BaseModel):
    paper_id: str
    title: str
    filename: str
    source_type: str
    file_size_bytes: int
    status: str
    message: str


class PaperAnalyzeRequest(BaseModel):
    paper_id: str
    force_reanalyze: bool = False


class PaperAnalyzeResponse(BaseModel):
    paper_id: str
    status: str
    message: str


class PaperMetadataOut(BaseModel):
    title: Optional[str] = None
    authors: List[str] = Field(default_factory=list)
    abstract: Optional[str] = None
    publication_year: Optional[int] = None
    doi: Optional[str] = None
    detected_category: Optional[str] = None
    raw_metadata: Optional[Dict[str, Any]] = None


class PaperSectionOut(BaseModel):
    id: str
    section_name: str
    section_type: str
    order_index: int
    start_page: Optional[int] = None
    end_page: Optional[int] = None
    content: str
    token_count: int


class PaperListItem(BaseModel):
    id: str
    title: str
    filename: str
    source_type: str
    file_size_bytes: int
    page_count: int
    char_count: int
    status: str
    current_stage: str
    progress_pct: int
    error_message: Optional[str] = None
    predicted_category: Optional[str] = None
    classification_confidence: Optional[float] = None
    entity_count: int = 0
    relation_count: int = 0
    created_at: datetime
    updated_at: datetime


class PaperDetailResponse(PaperListItem):
    metadata: Optional[PaperMetadataOut] = None
    sections: List[PaperSectionOut] = Field(default_factory=list)
    has_classification: bool = False
    has_entities: bool = False
    has_summary: bool = False
    has_graph: bool = False


class CategoryScore(BaseModel):
    label: str
    confidence: float


class ClassificationResponse(BaseModel):
    paper_id: str
    model_name: str
    model_version: str
    model_status: str
    predicted_label: str
    confidence: float
    top_predictions: List[CategoryScore]
    probability_distribution: Dict[str, float]
    multi_label_domains: List[str] = Field(default_factory=list)
    calibrated: bool = False
    temperature: float = 1.0
    calibration_ece: Optional[float] = None
    calibration_brier: Optional[float] = None
    low_confidence: bool = False
    uncertainty_message: Optional[str] = None
    inference_time_ms: Optional[float] = None
    disclaimer: str


class ScientificEntityOut(BaseModel):
    id: str
    entity_text: str
    normalized_text: str
    entity_type: str
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    page_number: Optional[int] = None
    source_sentence: str
    confidence: float
    model_status: str


class ScientificRelationOut(BaseModel):
    id: str
    subject_entity_id: str
    subject_text: str
    subject_type: str
    relation_type: str
    object_entity_id: str
    object_text: str
    object_type: str
    source_sentence: str
    page_number: Optional[int] = None
    confidence: float
    model_status: str


class EntitiesRelationsResponse(BaseModel):
    paper_id: str
    model_status: str
    entity_count: int
    relation_count: int
    entities: List[ScientificEntityOut]
    relations: List[ScientificRelationOut]


class SummaryItem(BaseModel):
    text: str
    provenance: str  # "Directly Extracted" | "Paraphrased from Source" | "Model-Inferred" | "Not Supported / Unavailable"
    source_sentence: Optional[str] = None
    start_char: Optional[int] = None
    end_char: Optional[int] = None
    source_section: Optional[str] = None
    page_number: Optional[int] = None
    evidence_confidence: Optional[float] = None


class SummaryResponse(BaseModel):
    paper_id: str
    model_name: str
    model_version: str
    model_status: str
    short_summary: str
    short_summary_provenance: Optional[str] = None
    detailed_summary: str
    detailed_summary_provenance: Optional[str] = None
    key_contributions: List[SummaryItem]
    limitations: List[SummaryItem]
    research_problem: List[SummaryItem] = Field(default_factory=list)
    proposed_methodology: List[SummaryItem] = Field(default_factory=list)
    major_findings: List[SummaryItem] = Field(default_factory=list)
    future_directions: List[SummaryItem] = Field(default_factory=list)
    chunk_summaries: List[Dict[str, Any]]
    inference_time_ms: Optional[float] = None
    provenance_notice: str


class GraphNodeOut(BaseModel):
    id: str
    label: str
    normalized_label: str
    node_type: str
    confidence: Optional[float] = None
    paper_ids: List[str] = Field(default_factory=list)
    paper_titles: List[str] = Field(default_factory=list)
    mention_count: int = 1
    source_sentences: List[str] = Field(default_factory=list)
    page_numbers: List[int] = Field(default_factory=list)
    metadata: Dict[str, Any] = Field(default_factory=dict)


class GraphEdgeOut(BaseModel):
    id: str
    source: str
    target: str
    relation_type: str
    confidence: float
    source_sentence: str
    paper_id: str
    paper_title: str
    page_number: Optional[int] = None


class KnowledgeGraphResponse(BaseModel):
    scope: str  # "paper" | "global"
    paper_id: Optional[str] = None
    node_count: int
    edge_count: int
    entity_types: List[str]
    relation_types: List[str]
    domains: List[str] = Field(default_factory=list)
    papers: List[Dict[str, str]]
    nodes: List[GraphNodeOut]
    edges: List[GraphEdgeOut]


class ModelStatusItem(BaseModel):
    model_key: str
    display_name: str
    task: str
    base_checkpoint: str
    fine_tuned_path: Optional[str] = None
    dataset_name: str
    dataset_version: Optional[str] = None
    version: str
    status: str  # fine_tuned | pretrained_dev | unavailable
    active_device: str
    loaded_in_memory: bool
    training_config: Optional[Dict[str, Any]] = None
    status_note: str


class ModelMetricsItem(BaseModel):
    model_key: str
    display_name: str
    task: str
    status: str
    dataset_name: str
    split_name: str
    num_samples: int
    metrics: Dict[str, Any]
    confusion_matrix: Optional[Dict[str, Any]] = None
    training_history: Optional[List[Dict[str, Any]]] = None
    evaluated_at: Optional[datetime] = None
    note: str
