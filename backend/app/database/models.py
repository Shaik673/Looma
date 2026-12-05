"""Relational database models for Looma."""

from datetime import datetime, timezone
import uuid
from typing import Any, Dict, List, Optional

from sqlalchemy import (
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    JSON,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database.base import Base


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def new_uuid() -> str:
    return str(uuid.uuid4())


class LocalSession(Base):
    __tablename__ = "local_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    session_token: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    papers: Mapped[List["ResearchPaper"]] = relationship(back_populates="session")


class ResearchPaper(Base):
    __tablename__ = "research_papers"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("user_accounts.id", ondelete="SET NULL"), nullable=True, index=True
    )
    session_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("local_sessions.id", ondelete="SET NULL"), nullable=True
    )
    title: Mapped[str] = mapped_column(String(512), index=True)
    filename: Mapped[str] = mapped_column(String(255))
    source_type: Mapped[str] = mapped_column(String(32), default="pdf")  # pdf | txt | text
    original_file_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    extracted_text_path: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    file_size_bytes: Mapped[int] = mapped_column(Integer, default=0)
    page_count: Mapped[int] = mapped_column(Integer, default=0)
    char_count: Mapped[int] = mapped_column(Integer, default=0)

    status: Mapped[str] = mapped_column(
        String(32), default="uploaded", index=True
    )  # uploaded|queued|extracting|classifying|extracting_entities|summarizing|building_graph|completed|failed|cancelled
    current_stage: Mapped[str] = mapped_column(String(128), default="Uploaded")
    progress_pct: Mapped[int] = mapped_column(Integer, default=0)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    cancel_requested: Mapped[int] = mapped_column(Integer, default=0)

    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    session: Mapped[Optional["LocalSession"]] = relationship(back_populates="papers")
    metadata_record: Mapped[Optional["PaperMetadata"]] = relationship(
        back_populates="paper", uselist=False, cascade="all, delete-orphan"
    )
    sections: Mapped[List["PaperSection"]] = relationship(
        back_populates="paper", cascade="all, delete-orphan", order_by="PaperSection.order_index"
    )
    predictions: Mapped[List["ModelPrediction"]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )
    entities: Mapped[List["ScientificEntity"]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )
    relations: Mapped[List["ScientificRelation"]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )
    graphs: Mapped[List["ResearchGraph"]] = relationship(
        back_populates="paper", cascade="all, delete-orphan"
    )


class PaperMetadata(Base):
    __tablename__ = "paper_metadata"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), unique=True, index=True
    )
    title: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    authors: Mapped[Optional[List[str]]] = mapped_column(JSON, nullable=True)
    abstract: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    publication_year: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    doi: Mapped[Optional[str]] = mapped_column(String(255), nullable=True, index=True)
    detected_category: Mapped[Optional[str]] = mapped_column(String(128), nullable=True, index=True)
    raw_metadata: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)

    paper: Mapped["ResearchPaper"] = relationship(back_populates="metadata_record")


class PaperSection(Base):
    __tablename__ = "paper_sections"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), index=True
    )
    section_name: Mapped[str] = mapped_column(String(255))
    section_type: Mapped[str] = mapped_column(String(64), index=True)
    order_index: Mapped[int] = mapped_column(Integer, default=0)
    start_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_page: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    content: Mapped[str] = mapped_column(Text)
    token_count: Mapped[int] = mapped_column(Integer, default=0)

    paper: Mapped["ResearchPaper"] = relationship(back_populates="sections")
    entities: Mapped[List["ScientificEntity"]] = relationship(back_populates="section")

    __table_args__ = (Index("ix_paper_sections_paper_order", "paper_id", "order_index"),)


class ModelPrediction(Base):
    __tablename__ = "model_predictions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), index=True
    )
    task: Mapped[str] = mapped_column(String(64), index=True)  # classification | summarization
    model_name: Mapped[str] = mapped_column(String(255))
    model_version: Mapped[str] = mapped_column(String(64), default="0.1.0")
    model_status: Mapped[str] = mapped_column(
        String(32), default="pretrained_dev"
    )  # fine_tuned | pretrained_dev | unavailable

    # Classification fields
    predicted_label: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    top_predictions: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    probability_distribution: Mapped[Optional[Dict[str, float]]] = mapped_column(JSON, nullable=True)

    # Summarization fields
    short_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    detailed_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    key_contributions: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    limitations: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)
    chunk_summaries: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(JSON, nullable=True)

    raw_output: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    inference_time_ms: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    paper: Mapped["ResearchPaper"] = relationship(back_populates="predictions")

    __table_args__ = (Index("ix_model_predictions_paper_task", "paper_id", "task"),)


class ScientificEntity(Base):
    __tablename__ = "scientific_entities"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), index=True
    )
    section_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("paper_sections.id", ondelete="SET NULL"), nullable=True
    )
    entity_text: Mapped[str] = mapped_column(String(512))
    normalized_text: Mapped[str] = mapped_column(String(512), index=True)
    entity_type: Mapped[str] = mapped_column(String(64), index=True)
    start_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    end_char: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    source_sentence: Mapped[str] = mapped_column(Text)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    model_status: Mapped[str] = mapped_column(String(32), default="pretrained_dev")

    paper: Mapped["ResearchPaper"] = relationship(back_populates="entities")
    section: Mapped[Optional["PaperSection"]] = relationship(back_populates="entities")

    __table_args__ = (Index("ix_entities_paper_type", "paper_id", "entity_type"),)


class ScientificRelation(Base):
    __tablename__ = "scientific_relations"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), index=True
    )
    subject_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("scientific_entities.id", ondelete="CASCADE"), index=True
    )
    object_entity_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("scientific_entities.id", ondelete="CASCADE"), index=True
    )
    relation_type: Mapped[str] = mapped_column(String(64), index=True)
    source_sentence: Mapped[str] = mapped_column(Text)
    page_number: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)
    confidence: Mapped[float] = mapped_column(Float, default=0.0)
    model_status: Mapped[str] = mapped_column(String(32), default="pretrained_dev")

    paper: Mapped["ResearchPaper"] = relationship(back_populates="relations")
    subject_entity: Mapped["ScientificEntity"] = relationship(
        foreign_keys=[subject_entity_id]
    )
    object_entity: Mapped["ScientificEntity"] = relationship(
        foreign_keys=[object_entity_id]
    )


class ResearchGraph(Base):
    __tablename__ = "research_graphs"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    paper_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("research_papers.id", ondelete="CASCADE"), nullable=True, index=True
    )
    scope: Mapped[str] = mapped_column(String(32), default="paper", index=True)  # paper | global
    node_count: Mapped[int] = mapped_column(Integer, default=0)
    edge_count: Mapped[int] = mapped_column(Integer, default=0)
    graph_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    paper: Mapped[Optional["ResearchPaper"]] = relationship(back_populates="graphs")


class ModelRegistry(Base):
    __tablename__ = "model_registry"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    model_key: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    display_name: Mapped[str] = mapped_column(String(255))
    base_checkpoint: Mapped[str] = mapped_column(String(255))
    fine_tuned_path: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    task: Mapped[str] = mapped_column(String(64))
    dataset_name: Mapped[str] = mapped_column(String(255))
    dataset_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    version: Mapped[str] = mapped_column(String(64), default="0.1.0")
    status: Mapped[str] = mapped_column(String(32), default="pretrained_dev")
    training_config: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    evaluations: Mapped[List["EvaluationResult"]] = relationship(
        back_populates="model", cascade="all, delete-orphan"
    )


class EvaluationResult(Base):
    __tablename__ = "evaluation_results"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    model_key: Mapped[str] = mapped_column(
        String(64), ForeignKey("model_registry.model_key", ondelete="CASCADE"), index=True
    )
    dataset_name: Mapped[str] = mapped_column(String(255))
    split_name: Mapped[str] = mapped_column(String(64), default="test")
    num_samples: Mapped[int] = mapped_column(Integer, default=0)
    metrics_json: Mapped[Dict[str, Any]] = mapped_column(JSON)
    confusion_matrix_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    training_history_json: Mapped[Optional[List[Dict[str, Any]]]] = mapped_column(
        JSON, nullable=True
    )
    evaluated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    model: Mapped["ModelRegistry"] = relationship(back_populates="evaluations")


class UserAccount(Base):
    __tablename__ = "user_accounts"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    email: Mapped[str] = mapped_column(String(255), unique=True, index=True)
    full_name: Mapped[str] = mapped_column(String(255))
    password_hash: Mapped[Optional[str]] = mapped_column(String(512), nullable=True)
    avatar_url: Mapped[Optional[str]] = mapped_column(String(1024), nullable=True)
    bio: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    organization: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    role_title: Mapped[Optional[str]] = mapped_column(String(255), nullable=True)
    is_verified: Mapped[int] = mapped_column(Integer, default=0)
    auth_providers: Mapped[Optional[List[str]]] = mapped_column(JSON, default=list)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now
    )

    sessions: Mapped[List["UserSession"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    tokens: Mapped[List["AuthToken"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )
    activities: Mapped[List["ActivityEvent"]] = relationship(
        back_populates="user", cascade="all, delete-orphan"
    )


class UserSession(Base):
    __tablename__ = "user_sessions"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("user_accounts.id", ondelete="CASCADE"), index=True
    )
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), index=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    user: Mapped["UserAccount"] = relationship(back_populates="sessions")


class AuthToken(Base):
    __tablename__ = "auth_tokens"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("user_accounts.id", ondelete="CASCADE"), index=True
    )
    purpose: Mapped[str] = mapped_column(String(32), index=True)  # verify_email | reset_password
    token_hash: Mapped[str] = mapped_column(String(128), unique=True, index=True)
    expires_at: Mapped[datetime] = mapped_column(DateTime(timezone=True))
    used_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now)

    user: Mapped["UserAccount"] = relationship(back_populates="tokens")


class ActivityEvent(Base):
    __tablename__ = "activity_events"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=new_uuid)
    user_id: Mapped[Optional[str]] = mapped_column(
        String(36), ForeignKey("user_accounts.id", ondelete="SET NULL"), nullable=True, index=True
    )
    event_type: Mapped[str] = mapped_column(String(64), index=True)  # paper_upload | analysis_complete | login | signup | graph_explore
    title: Mapped[str] = mapped_column(String(255))
    detail: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    paper_id: Mapped[Optional[str]] = mapped_column(String(36), nullable=True)
    meta_json: Mapped[Optional[Dict[str, Any]]] = mapped_column(JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=utc_now, index=True)

    user: Mapped[Optional["UserAccount"]] = relationship(back_populates="activities")
