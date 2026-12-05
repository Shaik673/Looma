# Looma — System Architecture

**Project Title:** ResearchLens: A Deep Learning-Based Research Paper Intelligence and Knowledge Extraction Platform  
**Platform Name:** Looma

## 1. High-Level Overview

Looma converts unstructured scientific PDFs and academic text into structured domain intelligence, verifiable scientific entity-relation extractions, structured summaries, and an interactive evidence-grounded Research Knowledge Graph.

```mermaid
flowchart TB
    User["Researcher / Student (Next.js 3D UI)"]
    API["FastAPI Backend (/api/v1)"]
    Ingest["PDF & Document Ingestion (PyMuPDF + Section Parser)"]
    Queue["Async Background Pipeline Worker"]
    DB["Relational DB (SQLite Dev / PostgreSQL Prod)"]
    Store["File & Artifact Storage"]

    subgraph Models["Three Pretrained & Fine-Tuned NLP Pipelines"]
        M1["Model 1: SciBERT Domain Classifier"]
        M2["Model 2: SciBERT NER + Entity-Marker Relation Extractor"]
        M3["Model 3: T5-Small Section-Aware Summarizer"]
    end

    KG["Knowledge Graph Builder (NetworkX + Provenance Normalization)"]

    User -->|Upload PDF / Paste Text| API
    API --> Store
    API --> DB
    API -->|Dispatch Job| Queue
    Queue --> Ingest
    Ingest --> M1
    Ingest --> M2
    Ingest --> M3
    M2 --> KG
    M1 --> DB
    M2 --> DB
    M3 --> DB
    KG --> DB
    User -->|Poll Status / Explore Results| API
```

## 2. Core Modules

### A. Document Ingestion & Understanding (`backend/app/services/document_processor.py`)
- Extracts text page-by-page using PyMuPDF (`fitz`), preserving exact page numbers.
- Detects image-only/scanned PDFs (`total_chars < threshold` with `page_count > 0`) and surfaces an explicit OCR guidance message instead of silently returning empty text.
- Normalizes academic hyphenation, whitespace, and recurring page headers/footers.
- Detects academic sections (Title, Abstract, Introduction, Related Work, Methodology, Experiments, Results, Discussion/Limitations, Conclusion, References) using heading typography + structural heuristics.
- Extracts metadata (title, authors, abstract, publication year, DOI) only when reliably present in PDF metadata or header blocks.
- Generates token-aware chunks preserving `(section_id, page_number, start_char, end_char)`.

### B. Three Pretrained NLP Pipelines (`backend/app/pipelines/`)
1. **Model 1 — Research Domain Classification (`allenai/scibert_scivocab_uncased`)**
   - Fine-tuned on arXiv scientific categories (`TimSchopf/arxiv_categories` mapped cleanly to canonical research domains, or full label space documented in `dataset_documentation.md`).
   - Outputs top predicted category, confidence, top-3 predictions, and full class probability distribution.
2. **Model 2 — Scientific Entity & Relation Extraction (`allenai/scibert_scivocab_uncased`)**
   - Fine-tuned on **SciERC** (`Task`, `Method`, `Metric`, `Material`, `OtherScientificTerm`, `Generic` entities; `USED-FOR`, `FEATURE-OF`, `HYPONYM-OF`, `PART-OF`, `COMPARE`, `CONJUNCTION`, `EVALUATED-WITH` relations).
   - Two-stage neural pipeline:
     - Stage 2a: SciBERT BIO Token Classification head for entities with character offsets & sentence mapping.
     - Stage 2b: SciBERT Entity-Marker Relation Classification head (`[E1]...[/E1]` and `[E2]...[/E2]`) classifying intra-sentence entity pairs with softmax confidence.
3. **Model 3 — Scientific Paper Summarization (`google-t5/t5-small`)**
   - Fine-tuned on **SciTLDR** (`allenai/scitldr`, Apache-2.0) / arXiv scientific papers.
   - Section-aware & token-aware chunking: Abstract-first + section chunks -> chunk summaries -> structured synthesis (Short Summary, Detailed Summary, Key Contributions, Limitations when supported).

### C. Model Registry & Honest Lifecycle (`backend/app/services/model_registry.py`)
- Distinguishes explicitly between `fine_tuned`, `pretrained_dev`, and `unavailable`.
- Loads saved checkpoints + `config.json` + `metrics.json` from `model_checkpoints/`.
- Supports `LOW_MEMORY_MODE` for 8 GB RAM CPU-only machines by lazily loading and releasing models cleanly.

### D. Research Knowledge Graph (`backend/app/graph/builder.py`)
- Constructs paper-specific and multi-paper global graphs directly from Model 2 outputs + Paper metadata.
- Every relationship edge stores `source_sentence`, `page_number`, `paper_id`, and `confidence`.
- Multi-paper entity merging uses **canonical normalization + entity-type compatibility** (never merging entities of incompatible semantic types like `Method` vs `Metric`, and preserving per-paper provenance lists).

### E. Relational Persistence (`backend/app/database/`)
- SQLAlchemy 2.0 ORM supporting both SQLite (zero-config local dev) and PostgreSQL (production), managed with Alembic migrations.
