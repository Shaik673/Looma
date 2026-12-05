# Google Colab & GPU Training Guide for Looma ResearchLens

This guide explains how to prepare the real-world multi-discipline datasets and fine-tune all three Looma NLP models on a **Google Colab T4 / A100 GPU** (16 GB+ VRAM), then copy the resulting checkpoints back into your local `model_checkpoints/` directory.

---

## 1. Environment Setup on Colab

```bash
# Clone or mount your Looma workspace in Google Drive / Colab
cd /content/Looma
pip install -r backend/requirements.txt
pip install awscli datasets evaluate rouge_score accelerate
```

Verify GPU availability:

```python
import torch
print("CUDA:", torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU")
```

---

## 2. Dataset Preparation

### Model 1 — Multi-Discipline Research Domain Classification (OpenAlex Works)

Download the OpenAlex Works `.gz` JSONL shards (supports all 12 domains in `EXTENDED_DOMAIN_LABELS`, including Environmental & Earth Sciences and Materials Science & Engineering):

```bash
mkdir -p openalex-snapshot/data/jsonl/works/updated_date=2026-10-10
for f in part_0072.gz part_0086.gz part_0021.gz; do
  aws s3 cp "s3://openalex/data/jsonl/works/updated_date=2026-10-10/$f" "./openalex-snapshot/data/jsonl/works/updated_date=2026-10-10/$f" --no-sign-request
done
```

Prepare stratified `train.jsonl`, `validation.jsonl`, and `test.jsonl`:

```bash
python training/classification/prepare_openalex.py \
  --snapshot-dir ./openalex-snapshot \
  --output-dir ./datasets/processed/classification_openalex \
  --max-per-class 2500
```

### Model 2 — Combined Entity & Relation Extraction (SciERC + SciREX + MeasEval)

Merge `SciERC`, `datasets/release_data` (SciREX), and `datasets/MeasEval-main` (MeasEval):

```bash
python training/entity_relation_extraction/prepare_combined.py \
  --output-dir ./datasets/processed/scierc_combined \
  --max-scirex-docs 300
```

*(Note: omitting `--max-scirex-docs` or increasing it to `300+` includes more document-level SciREX NER & relation annotations on GPU.)*

### Model 3 — Long-Document & Review Summarization (SumSurvery + arXiv)

Stream `datasets/SumSurvery/train.{source,target}` and Hugging Face `ccdv/arxiv-summarization` (`section` config):

```bash
python training/summarization/prepare_long_data.py \
  --output-dir ./datasets/processed/summarization_long \
  --max-sumsurvery 8000 \
  --max-arxiv 8000
```

*(To use only local `SumSurvery` without downloading from Hugging Face, pass `--skip-arxiv-hf`.)*

---

## 3. Fine-Tuning on GPU

### Model 1 (SciBERT 12-Class Domain Classifier)

`training/classification/train_and_eval.py` reads `dataset_summary.json` dynamically so it automatically trains on all 12 OpenAlex classes:

```bash
python training/classification/train_and_eval.py \
  --preset gpu_full \
  --data-dir ./datasets/processed/classification_openalex
```

### Model 2 (SciBERT NER + Relation Classifier)

```bash
python training/entity_relation_extraction/train_and_eval.py \
  --preset gpu_full \
  --data-dir ./datasets/processed/scierc_combined
```

### Model 3 (Summarization — FLAN-T5-Base or LED-16384)

Choose **one** of the two GPU summarization presets defined in `training/configs/summarization_config.json`:

1. **`google/flan-t5-base`** (250M params, 1024-token input window — fast, fluent, strong instruction-tuned prose):

```bash
python training/summarization/train_and_eval.py \
  --preset gpu_flan_t5_base \
  --data-dir ./datasets/processed/summarization_long
```

2. **`allenai/led-base-16384`** (Longformer Encoder-Decoder, 4096-token training window / up to 16,384-token inference window — ideal for full-length papers and long survey syntheses):

```bash
python training/summarization/train_and_eval.py \
  --preset gpu_led_16384 \
  --data-dir ./datasets/processed/summarization_long
```

*(The Looma runtime in `backend/app/pipelines/summarization_pipeline.py` automatically detects `model_type == "led"` from `config.json` and applies `global_attention_mask` + 4096-token chunking.)*

---

## 4. Deploying Trained Checkpoints Back to Local Looma

After Colab training finishes, copy the `model_checkpoints/` folder back into your local `c:\Users\shaik\Documents\Looma\model_checkpoints\` directory:

- `model_checkpoints/classification/fine_tuned/` (+ `metrics.json`, `training_config.json`)
- `model_checkpoints/entity_relation/fine_tuned/` (+ `metrics.json`, `training_config.json`)
- `model_checkpoints/summarization/fine_tuned/` (+ `metrics.json`, `training_config.json`)

Restart the FastAPI backend (`uvicorn app.main:app --host 127.0.0.1 --port 8000`) and all 3 pipelines will automatically load the new GPU-trained weights.
