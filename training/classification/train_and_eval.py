"""Fine-tuning and evaluation script for Model 1: SciBERT Domain Classification."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_recall_fscore_support,
)
from sklearn.utils.class_weight import compute_class_weight
import torch
import torch.nn as nn
from datasets import load_dataset
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.labels import DOMAIN_LABELS  # noqa: E402
from training.classification.prepare_data import prepare_classification_dataset  # noqa: E402


class WeightedTrainer(Trainer):
    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")
        loss_fct = nn.CrossEntropyLoss(weight=self.class_weights.to(logits.device))
        loss = loss_fct(logits.view(-1, self.model.config.num_labels), labels.view(-1))
        return (loss, outputs) if return_outputs else loss


def compute_metrics(eval_pred):
    logits, labels = eval_pred
    preds = np.argmax(logits, axis=-1)
    acc = accuracy_score(labels, preds)
    p, r, f1, _ = precision_recall_fscore_support(labels, preds, average="macro", zero_division=0)
    return {
        "accuracy": round(float(acc), 4),
        "macro_precision": round(float(p), 4),
        "macro_recall": round(float(r), 4),
        "macro_f1": round(float(f1), 4),
    }


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate SciBERT domain classifier.")
    parser.add_argument("--preset", choices=["cpu_dev", "gpu_full"], default="cpu_dev")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training" / "configs" / "classification_config.json")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    preset = cfg[f"{args.preset}_preset"]
    set_seed(cfg["seed"])

    data_dir = args.data_dir or (PROJECT_ROOT / "datasets" / "processed" / "classification")
    if not (data_dir / "train.jsonl").exists():
        print("Preparing classification dataset...")
        prepare_classification_dataset(
            data_dir,
            max_train=preset["max_train_samples"],
            max_val=preset["max_val_samples"],
            max_test=preset["max_test_samples"],
            seed=cfg["seed"],
        )

    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "train.jsonl"),
            "validation": str(data_dir / "validation.jsonl"),
            "test": str(data_dir / "test.jsonl"),
        },
    )

    summary_path = data_dir / "dataset_summary.json"
    label_names = list(DOMAIN_LABELS)
    if summary_path.exists():
        summary_data = json.loads(summary_path.read_text(encoding="utf-8"))
        if isinstance(summary_data.get("labels"), list) and summary_data["labels"]:
            label_names = list(summary_data["labels"])

    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])

    def tokenize_fn(batch):
        return tokenizer(batch["text"], truncation=True, max_length=cfg["max_length"])

    cols_to_remove = [c for c in ds["train"].column_names if c != "label"]
    tokenized = ds.map(tokenize_fn, batched=True, remove_columns=cols_to_remove)

    train_labels = np.array(ds["train"]["label"])
    present_classes = np.unique(train_labels)
    raw_weights = compute_class_weight("balanced", classes=present_classes, y=train_labels)
    full_weights = np.ones(len(label_names), dtype=np.float32)
    for cls_idx, w in zip(present_classes, raw_weights):
        full_weights[int(cls_idx)] = float(w)
    class_weights_tensor = torch.tensor(full_weights, dtype=torch.float32)

    id2label = {i: lbl for i, lbl in enumerate(label_names)}
    label2id = {lbl: i for i, lbl in enumerate(label_names)}
    model = AutoModelForSequenceClassification.from_pretrained(
        cfg["base_model"],
        num_labels=len(label_names),
        id2label=id2label,
        label2id=label2id,
        use_safetensors=False,
    )

    ckpt_root = PROJECT_ROOT / "model_checkpoints" / "classification"
    runs_dir = ckpt_root / "runs"
    ft_dir = ckpt_root / "fine_tuned"

    use_fp16 = bool(preset.get("fp16", False) and torch.cuda.is_available())
    training_args = TrainingArguments(
        output_dir=str(runs_dir),
        per_device_train_batch_size=preset["batch_size"],
        per_device_eval_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["gradient_accumulation_steps"],
        learning_rate=preset["learning_rate"],
        weight_decay=preset["weight_decay"],
        num_train_epochs=preset["num_epochs"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        fp16=use_fp16,
        logging_steps=20,
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = WeightedTrainer(
        class_weights=class_weights_tensor,
        model=model,
        args=training_args,
        train_dataset=tokenized["train"],
        eval_dataset=tokenized["validation"],
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
    )

    trainer.train()

    # Evaluate on held-out test set
    test_pred_output = trainer.predict(tokenized["test"])
    preds = np.argmax(test_pred_output.predictions, axis=-1)
    y_true = test_pred_output.label_ids

    acc = accuracy_score(y_true, preds)
    p, r, f1, _ = precision_recall_fscore_support(y_true, preds, average="macro", zero_division=0)
    cm = confusion_matrix(y_true, preds, labels=list(range(len(label_names)))).tolist()

    ft_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ft_dir))
    tokenizer.save_pretrained(str(ft_dir))

    training_config_out = {
        "preset": args.preset,
        "base_model": cfg["base_model"],
        "dataset_name": cfg["dataset_name"],
        "max_length": cfg["max_length"],
        "seed": cfg["seed"],
        "train_samples": len(ds["train"]),
        "validation_samples": len(ds["validation"]),
        "test_samples": len(ds["test"]),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        **preset,
    }
    (ckpt_root / "training_config.json").write_text(json.dumps(training_config_out, indent=2), encoding="utf-8")

    metrics_out = {
        "model_key": "classification",
        "dataset_name": cfg["dataset_name"],
        "split_name": "test",
        "num_samples": len(y_true),
        "metrics": {
            "accuracy": round(float(acc), 4),
            "macro_precision": round(float(p), 4),
            "macro_recall": round(float(r), 4),
            "macro_f1": round(float(f1), 4),
        },
        "confusion_matrix": {
            "labels": label_names,
            "matrix": cm,
        },
        "training_history": [
            {k: v for k, v in entry.items() if isinstance(v, (int, float))}
            for entry in trainer.state.log_history
        ],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "note": f"Real evaluation metrics from {args.preset} fine-tuned checkpoint on {len(y_true)} test samples.",
    }
    (ckpt_root / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("Saved fine-tuned classifier and metrics:", metrics_out["metrics"])


if __name__ == "__main__":
    main()
