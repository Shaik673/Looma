# Looma REST API Specification (`/api/v1`)

All endpoints return JSON and use standard HTTP status codes (`200`, `201`, `202`, `400`, `404`, `413`, `422`, `500`).

## Health & Models

### `GET /api/v1/health`
Returns service health, database connectivity, torch device (`cpu` / `cuda`), memory mode, and model availability summary.

### `GET /api/v1/models/status`
Returns registry status for all 3 model pipelines (`fine_tuned`, `pretrained_dev`, or `unavailable`), base checkpoint, fine-tuned checkpoint path, dataset, and active device.

### `GET /api/v1/models/metrics`
Returns real evaluation metrics loaded from `evaluation_results` / `model_checkpoints/*/metrics.json` (accuracy, precision, recall, macro-F1, confusion matrix, entity/relation F1, ROUGE-1/2/L, training history). Never returns fabricated metrics.

---

## Papers & Ingestion

### `POST /api/v1/papers/upload`
Accepts either:
- `multipart/form-data` with `file` (`.pdf` or `.txt`, max `MAX_UPLOAD_SIZE_MB`) and optional `title`
- OR `application/json` with `{ "title": "...", "text": "..." }` (or form fields `title` + `text`)

Validates file extension, magic bytes (`%PDF` for PDFs), and non-empty text. Stores the raw artifact under a UUID and creates a `ResearchPaper` record (`status="uploaded"`).

### `POST /api/v1/papers/analyze`
Request body: `{ "paper_id": "<uuid>", "force_reanalyze": false }`  
Dispatches asynchronous background analysis (`202 Accepted`) executing:
1. Text Extraction & Section Parsing (`extracting`)
2. Model 1 Domain Classification (`classifying`)
3. Model 2 Entity & Relation Extraction (`extracting_entities`)
4. Model 3 Section-Aware Summarization (`summarizing`)
5. Knowledge Graph Construction (`building_graph`)
6. Persistence & Global Graph Refresh (`completed`)

### `POST /api/v1/papers/{paper_id}/cancel`
Requests cooperative cancellation of an active background analysis job.

### `GET /api/v1/papers`
Query params: `search`, `category`, `status`, `limit`, `offset`.  
Returns paginated list of papers with metadata summary, predicted domain, entity/relation counts, and processing progress.

### `GET /api/v1/papers/{paper_id}`
Returns complete paper record, extracted metadata, detected sections, processing status, and availability of analysis outputs.

### `DELETE /api/v1/papers/{paper_id}`
Deletes paper record, cascade-deletes sections/predictions/entities/relations/paper-graph, removes stored files, and rebuilds the global graph.

---

## Analysis Outputs

### `GET /api/v1/papers/{paper_id}/classification`
Returns predicted domain, confidence, top-3 predictions, probability distribution, `model_name`, `model_version`, and `model_status`.

### `GET /api/v1/papers/{paper_id}/entities`
Query params: `entity_type`, `relation_type`.  
Returns extracted scientific entities (with `start_char`, `end_char`, `page_number`, `source_sentence`, `confidence`) and extracted relations (`subject`, `relation_type`, `object`, `source_sentence`, `page_number`, `confidence`).

### `GET /api/v1/papers/{paper_id}/summary`
Returns `short_summary`, `detailed_summary`, `key_contributions`, `limitations`, `chunk_summaries`, and explicit `provenance` labels distinguishing model-generated text from source-grounded evidence.

---

## Knowledge Graph

### `GET /api/v1/papers/{paper_id}/graph`
Returns paper-specific Knowledge Graph (`nodes`, `edges`, `stats`) serialized in React Flow / JSON-export compatible format.

### `GET /api/v1/graph/global`
Query params: `paper_ids` (comma-separated), `entity_type`, `relation_type`, `search`.  
Returns merged multi-paper Knowledge Graph preserving paper provenance on every node and edge.
