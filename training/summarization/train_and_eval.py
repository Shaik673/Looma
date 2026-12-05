"""Fine-tuning and ROUGE evaluation script for Model 3: T5-Small Scientific Summarization."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys

import numpy as np
from rouge_score import rouge_scorer
import torch
from datasets import load_dataset
from transformers import (
    AutoModelForSeq2SeqLM,
    AutoTokenizer,
    DataCollatorForSeq2Seq,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from training.summarization.prepare_data import prepare_scitldr_dataset  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate scientific summarizer (T5 / FLAN-T5 / LED-16384).")
    parser.add_argument(
        "--preset",
        choices=["cpu_dev", "gpu_full", "gpu_flan_t5_base", "gpu_led_16384"],
        default="cpu_dev",
    )
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training" / "configs" / "summarization_config.json")
    parser.add_argument("--data-dir", type=Path, default=None)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    preset = cfg[f"{args.preset}_preset"]
    base_model = preset.get("base_model", cfg["base_model"])
    max_source_len = preset.get("max_source_length", cfg["max_source_length"])
    max_target_len = preset.get("max_target_length", cfg["max_target_length"])
    is_led = "led" in base_model.lower()
    set_seed(cfg["seed"])

    data_dir = args.data_dir or (PROJECT_ROOT / "datasets" / "processed" / "summarization")
    if not (data_dir / "train.jsonl").exists():
        prepare_scitldr_dataset(
            data_dir,
            max_train=preset["max_train_samples"],
            max_val=preset["max_val_samples"],
            max_test=preset["max_test_samples"],
        )

    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "train.jsonl"),
            "validation": str(data_dir / "validation.jsonl"),
            "test": str(data_dir / "test.jsonl"),
        },
    )

    tokenizer = AutoTokenizer.from_pretrained(base_model)
    model = AutoModelForSeq2SeqLM.from_pretrained(base_model)

    def preprocess(examples):
        inputs = [
            (txt if (is_led or txt.startswith("summarize: ")) else f"summarize: {txt}")
            for txt in examples["input_text"]
        ]
        model_inputs = tokenizer(
            inputs,
            max_length=max_source_len,
            truncation=True,
        )
        if is_led:
            model_inputs["global_attention_mask"] = [
                [1] + [0] * (len(ids) - 1) for ids in model_inputs["input_ids"]
            ]
        labels = tokenizer(
            text_target=examples["target_text"],
            max_length=max_target_len,
            truncation=True,
        )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    remove_cols = [c for c in ds["train"].column_names if c not in {"input_ids", "attention_mask", "labels"}]
    tok_ds = ds.map(preprocess, batched=True, remove_columns=remove_cols)
    scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], use_stemmer=True)

    def compute_metrics(eval_preds):
        preds, labels = eval_preds
        if isinstance(preds, tuple):
            preds = preds[0]
        preds = np.where(preds != -100, preds, tokenizer.pad_token_id)
        labels = np.where(labels != -100, labels, tokenizer.pad_token_id)
        decoded_preds = tokenizer.batch_decode(preds, skip_special_tokens=True)
        decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

        r1, r2, rl = [], [], []
        for pred, ref in zip(decoded_preds, decoded_labels):
            sc = scorer.score(ref.strip(), pred.strip())
            r1.append(sc["rouge1"].fmeasure)
            r2.append(sc["rouge2"].fmeasure)
            rl.append(sc["rougeL"].fmeasure)
        return {
            "rouge1": round(float(np.mean(r1)), 4),
            "rouge2": round(float(np.mean(r2)), 4),
            "rougeL": round(float(np.mean(rl)), 4),
        }

    ckpt_root = PROJECT_ROOT / "model_checkpoints" / "summarization"
    ft_dir = ckpt_root / "fine_tuned"
    use_fp16 = bool(preset.get("fp16", False) and torch.cuda.is_available())
    use_bf16 = bool(preset.get("bf16", False) and torch.cuda.is_available())

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(ckpt_root / "runs"),
        per_device_train_batch_size=preset["batch_size"],
        per_device_eval_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["gradient_accumulation_steps"],
        learning_rate=preset["learning_rate"],
        weight_decay=preset["weight_decay"],
        num_train_epochs=preset["num_epochs"],
        predict_with_generate=True,
        generation_max_length=max_target_len,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="rougeL",
        fp16=use_fp16,
        bf16=use_bf16,
        logging_steps=20,
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=tok_ds["train"],
        eval_dataset=tok_ds["validation"],
        data_collator=DataCollatorForSeq2Seq(tokenizer=tokenizer, model=model),
        compute_metrics=compute_metrics,
    )
    trainer.train()

    test_out = trainer.predict(tok_ds["test"])
    test_metrics = compute_metrics((test_out.predictions, test_out.label_ids))

    ft_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ft_dir))
    tokenizer.save_pretrained(str(ft_dir))

    training_config_out = {
        "preset": args.preset,
        "base_model": cfg["base_model"],
        "dataset_name": cfg["dataset_name"],
        "max_source_length": cfg["max_source_length"],
        "max_target_length": cfg["max_target_length"],
        "seed": cfg["seed"],
        "train_samples": len(ds["train"]),
        "validation_samples": len(ds["validation"]),
        "test_samples": len(ds["test"]),
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        **preset,
    }
    (ckpt_root / "training_config.json").write_text(json.dumps(training_config_out, indent=2), encoding="utf-8")

    metrics_out = {
        "model_key": "summarization",
        "dataset_name": cfg["dataset_name"],
        "split_name": "test",
        "num_samples": len(ds["test"]),
        "metrics": test_metrics,
        "confusion_matrix": None,
        "training_history": [
            {k: v for k, v in e.items() if isinstance(v, (int, float))}
            for e in trainer.state.log_history
        ],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "note": f"Real ROUGE scores from {args.preset} fine-tuned T5-small on {len(ds['test'])} SciTLDR test samples.",
    }
    (ckpt_root / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("Saved fine-tuned T5-small summarizer and ROUGE metrics:", test_metrics)


if __name__ == "__main__":
    main()
