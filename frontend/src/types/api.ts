export interface HealthResponse {
  status: string;
  app_name: string;
  environment: string;
  database_connected: boolean;
  database_dialect: string;
  torch_device: string;
  low_memory_mode: boolean;
  models_summary: Record<string, string>;
}

export interface PaperListItem {
  id: string;
  title: string;
  filename: string;
  source_type: string;
  file_size_bytes: number;
  page_count: number;
  char_count: number;
  status: string;
  current_stage: string;
  progress_pct: number;
  error_message?: string | null;
  predicted_category?: string | null;
  classification_confidence?: number | null;
  entity_count: number;
  relation_count: number;
  created_at: string;
  updated_at: string;
}

export interface PaperMetadata {
  title?: string | null;
  authors: string[];
  abstract?: string | null;
  publication_year?: number | null;
  doi?: string | null;
  detected_category?: string | null;
  raw_metadata?: Record<string, unknown> | null;
}

export interface PaperSection {
  id: string;
  section_name: string;
  section_type: string;
  order_index: number;
  start_page?: number | null;
  end_page?: number | null;
  content: string;
  token_count: number;
}

export interface PaperDetail extends PaperListItem {
  metadata?: PaperMetadata | null;
  sections: PaperSection[];
  has_classification: boolean;
  has_entities: boolean;
  has_summary: boolean;
  has_graph: boolean;
}

export interface CategoryScore {
  label: string;
  confidence: number;
}

export interface ClassificationResult {
  paper_id: string;
  model_name: string;
  model_version: string;
  model_status: string;
  predicted_label: string;
  confidence: number;
  top_predictions: CategoryScore[];
  probability_distribution: Record<string, number>;
  multi_label_domains?: string[];
  calibrated?: boolean;
  temperature?: number;
  calibration_ece?: number | null;
  calibration_brier?: number | null;
  low_confidence?: boolean;
  uncertainty_message?: string | null;
  inference_time_ms?: number | null;
  disclaimer: string;
}

export interface ScientificEntity {
  id: string;
  entity_text: string;
  normalized_text: string;
  entity_type: string;
  start_char?: number | null;
  end_char?: number | null;
  page_number?: number | null;
  source_sentence: string;
  confidence: number;
  model_status: string;
}

export interface ScientificRelation {
  id: string;
  subject_entity_id: string;
  subject_text: string;
  subject_type: string;
  relation_type: string;
  object_entity_id: string;
  object_text: string;
  object_type: string;
  source_sentence: string;
  page_number?: number | null;
  confidence: number;
  model_status: string;
}

export interface EntitiesRelationsResponse {
  paper_id: string;
  model_status: string;
  entity_count: number;
  relation_count: number;
  entities: ScientificEntity[];
  relations: ScientificRelation[];
}

export interface SummaryItem {
  text: string;
  provenance: string;
  source_sentence?: string | null;
  start_char?: number | null;
  end_char?: number | null;
  source_section?: string | null;
  page_number?: number | null;
  evidence_confidence?: number | null;
}

export interface SummaryResult {
  paper_id: string;
  model_name: string;
  model_version: string;
  model_status: string;
  short_summary: string;
  short_summary_provenance?: string | null;
  detailed_summary: string;
  detailed_summary_provenance?: string | null;
  key_contributions: SummaryItem[];
  limitations: SummaryItem[];
  research_problem?: SummaryItem[];
  proposed_methodology?: SummaryItem[];
  major_findings?: SummaryItem[];
  future_directions?: SummaryItem[];
  chunk_summaries: Array<{
    section_name: string;
    section_type: string;
    chunk_index: number;
    start_page?: number;
    end_page?: number;
    summary: string;
    provenance: string;
  }>;
  inference_time_ms?: number | null;
  provenance_notice: string;
}

export interface GraphNodeData {
  id: string;
  label: string;
  normalized_label: string;
  node_type: string;
  confidence?: number | null;
  paper_ids: string[];
  paper_titles: string[];
  mention_count: number;
  source_sentences: string[];
  page_numbers: number[];
  metadata: Record<string, unknown>;
}

export interface GraphEdgeData {
  id: string;
  source: string;
  target: string;
  relation_type: string;
  confidence: number;
  source_sentence: string;
  paper_id: string;
  paper_title: string;
  page_number?: number | null;
}

export interface KnowledgeGraphResponse {
  scope: "paper" | "global";
  paper_id?: string | null;
  node_count: number;
  edge_count: number;
  entity_types: string[];
  relation_types: string[];
  domains?: string[];
  papers: Array<{ id: string; title: string }>;
  nodes: GraphNodeData[];
  edges: GraphEdgeData[];
}

export interface EvaluationDashboardResponse {
  evaluated_at: string;
  sample_counts: Record<string, number>;
  classification: {
    dataset_name?: string | null;
    num_samples: number;
    metrics: Record<string, number>;
    calibration?: {
      temperature?: number;
      uncalibrated_ece?: number;
      calibrated_ece?: number;
      uncalibrated_brier_score?: number;
      calibrated_brier_score?: number;
    } | null;
  };
  summarization: {
    dataset_name?: string | null;
    num_samples: number;
    metrics: Record<string, number>;
    runtime_quality: Record<string, number | null>;
  };
  entity_relation: {
    dataset_name?: string | null;
    num_samples: number;
    metrics: Record<string, number>;
    runtime_quality: Record<string, number | null>;
  };
  scientific_reasoning: Record<string, number | null>;
}

export interface ModelStatusItem {
  model_key: string;
  display_name: string;
  task: string;
  base_checkpoint: string;
  fine_tuned_path?: string | null;
  dataset_name: string;
  dataset_version?: string | null;
  version: string;
  status: "fine_tuned" | "pretrained_dev" | "unavailable";
  active_device: string;
  loaded_in_memory: boolean;
  training_config?: Record<string, unknown> | null;
  status_note: string;
}

export interface ModelMetricsItem {
  model_key: string;
  display_name: string;
  task: string;
  status: string;
  dataset_name: string;
  split_name: string;
  num_samples: number;
  metrics: Record<string, number | string>;
  confusion_matrix?: {
    labels: string[];
    matrix: number[][];
  } | null;
  training_history?: Array<Record<string, number>> | null;
  evaluated_at?: string | null;
  note: string;
}
