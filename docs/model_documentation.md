# Model Architecture & Training Documentation

Looma employs **exactly three primary pretrained transformer NLP pipelines**, each with independent dataset preparation, fine-tuning, evaluation, configuration, and inference modules.

---

## Model 1 — Scientific Research Domain Classification

- **Base Checkpoint:** `allenai/scibert_scivocab_uncased`
- **Architecture:** `AutoModelForSequenceClassification` (SciBERT encoder + pooled linear classification head over 10 canonical research domains)
- **Dataset:** `TimSchopf/arxiv_categories` (title + abstract, deterministically mapped to 10 research domains)
- **Imbalance Handling:** Balanced class weights computed from the training split via `sklearn.utils.class_weight.compute_class_weight` and injected into `CrossEntropyLoss` inside `WeightedTrainer`.
- **Leakage Prevention:** Deduplication across splits by arXiv paper ID and normalized title; stratified sampling.
- **Evaluation Metrics:** Accuracy, Macro Precision, Macro Recall, Macro F1, and 10×10 Confusion Matrix.
- **Development Fallback (`pretrained_dev`):** When `model_checkpoints/classification/fine_tuned/` is absent, Looma computes L2-normalized SciBERT mean-pooled embeddings for the input paper and compares cosine similarity against SciBERT embeddings of canonical domain descriptions, explicitly tagging predictions with `model_status = "pretrained_dev"`.

---

## Model 2 — Scientific Entity & Relation Extraction

- **Base Checkpoint:** `allenai/scibert_scivocab_uncased`
- **Dataset:** **SciERC** (`train`: 350 | `dev`: 50 | `test`: 100 abstracts; document-level splits)
- **Stage 2a — Scientific NER (`AutoModelForTokenClassification`)**:
  - 13 BIO tags covering all 6 SciERC entity types (`Task`, `Method`, `Metric`, `Material`, `OtherScientificTerm`, `Generic`).
  - Subword-to-word alignment masks continuation subwords (`-100`) during training and uses `return_offsets_mapping=True` during inference to emit exact character offsets and token-averaged softmax confidence.
  - Evaluated at the **entity span level** using `seqeval` (Entity Precision, Recall, F1).
- **Stage 2b — Scientific Relation Extraction (`SciBertRelationClassifier`)**:
  - Neural entity-marker architecture built on SciBERT. Candidate intra-sentence entity pairs `(e1, e2)` are wrapped with special tokens `[E1] ... [/E1]` and `[E2] ... [/E2]`.
  - Concatenates `[CLS]`, `[E1]`, and `[E2]` hidden states (`3 × 768 = 2304` dims) through a GELU MLP classifier over the 7 SciERC relation classes + `NO-RELATION`.
  - Class-weighted loss handles `NO-RELATION` imbalance. Evaluated using relation-level micro Precision, Recall, and F1 over positive relation classes.

---

## Model 3 — Scientific Paper Summarization

- **Base Checkpoint:** `google-t5/t5-small`
- **Dataset:** **SciTLDR** (`Blaise-g/scitldr` Parquet mirror of `allenai/scitldr`, Apache-2.0)
- **Architecture:** `AutoModelForSeq2SeqLM` (`Seq2SeqTrainer`)
- **Long-Document Strategy:**
  1. Exclude `References` sections.
  2. Token-aware chunking (`max_tokens=420`, `stride=40`) using the T5 tokenizer.
  3. Abstract-first generation for the concise TL;DR (`short_summary`).
  4. Section-chunk summarization preserving `(section_name, start_page, end_page)`.
  5. Synthesis pass generating `detailed_summary` from chunk summaries.
  6. Source-grounded extraction for supported limitations and contributions, with explicit `model_generated` vs `source_grounded` provenance tags.
- **Evaluation Metrics:** ROUGE-1, ROUGE-2, ROUGE-L (`rouge_score`).

---

## Hardware-Aware Execution (CPU & GPU Support)

- Device selection is automatic (`cuda` if available, else `cpu`).
- `LOW_MEMORY_MODE=true` unloads each model pipeline and triggers `gc.collect()` between stages so an 8 GB RAM CPU laptop does not exhaust memory holding all three transformers simultaneously.
- Training configs in `training/configs/*.json` expose both `cpu_dev_preset` (for local verification/experimentation) and `gpu_full_preset` (for Google Colab or GPU workstations with `fp16=true`).
