# Model Checkpoints Directory

This directory stores model registry metadata, training configurations, evaluation metrics, and fine-tuned checkpoints for Looma's three primary NLP pipelines:

- `classification/` — Model 1: SciBERT Scientific Research Domain Classifier (`allenai/scibert_scivocab_uncased`)
- `entity_relation/` — Model 2: SciBERT Scientific NER + Entity-Marker Relation Extractor (`allenai/scibert_scivocab_uncased`)
- `summarization/` — Model 3: T5-Small Scientific Paper Summarizer (`google-t5/t5-small`)

## Checkpoint Status Transparency

Looma never fabricates training status or metrics:
- When `fine_tuned/` exists with model weights and `metrics.json`, the model registry reports `status = "fine_tuned"`.
- When `fine_tuned/` is absent and `ALLOW_PRETRAINED_DEV_FALLBACK=true`, the backend loads the base pretrained Hugging Face checkpoint and explicitly reports `status = "pretrained_dev"` across API responses and the UI.
- Training and evaluation scripts in `training/` populate `fine_tuned/`, `config.json`, and `metrics.json`.
