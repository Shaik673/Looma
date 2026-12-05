"""Fine-tuning and evaluation script for Model 2: SciBERT SciERC NER + Relation Extraction."""

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
from typing import Dict, List

import numpy as np
from seqeval.metrics import f1_score as seq_f1, precision_score as seq_prec, recall_score as seq_rec
from sklearn.metrics import precision_recall_fscore_support
from sklearn.utils.class_weight import compute_class_weight
import torch
from torch.utils.data import DataLoader, Dataset
from datasets import load_dataset
from transformers import (
    AutoModelForTokenClassification,
    AutoTokenizer,
    DataCollatorForTokenClassification,
    Trainer,
    TrainingArguments,
    set_seed,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.entity_relation_model import SciBertRelationClassifier  # noqa: E402
from app.pipelines.labels import (  # noqa: E402
    ENTITY_MARKER_TOKENS,
    NER_ID2LABEL,
    NER_LABEL2ID,
    NER_LABELS,
    REL_LABEL2ID,
    SCIERC_RELATION_LABELS,
)
from training.entity_relation_extraction.prepare_data import prepare_scierc_datasets  # noqa: E402


def _insert_markers(tokens: List[str], e1: List[int], e2: List[int]) -> str:
    out: List[str] = []
    for idx, tok in enumerate(tokens):
        if idx == e1[0]:
            out.append("[E1]")
        if idx == e2[0]:
            out.append("[E2]")
        out.append(tok)
        if idx == e1[1]:
            out.append("[/E1]")
        if idx == e2[1]:
            out.append("[/E2]")
    return " ".join(out)


class RelationDataset(Dataset):
    def __init__(self, jsonl_path: Path, tokenizer, max_length: int = 192):
        self.records = [
            json.loads(line)
            for line in jsonl_path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.tokenizer = tokenizer
        self.max_length = max_length

    def __len__(self):
        return len(self.records)

    def __getitem__(self, idx):
        rec = self.records[idx]
        marked = _insert_markers(rec["tokens"], rec["e1"], rec["e2"])
        enc = self.tokenizer(
            marked,
            truncation=True,
            max_length=self.max_length,
        )
        return {
            "input_ids": enc["input_ids"],
            "attention_mask": enc["attention_mask"],
            "label": REL_LABEL2ID[rec["label"]],
        }


def _collate_relation_batch(batch, pad_token_id: int):
    max_len = max(len(x["input_ids"]) for x in batch)
    input_ids, attention_mask, labels = [], [], []
    for x in batch:
        pad_n = max_len - len(x["input_ids"])
        input_ids.append(x["input_ids"] + [pad_token_id] * pad_n)
        attention_mask.append(x["attention_mask"] + [0] * pad_n)
        labels.append(x["label"])
    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "labels": torch.tensor(labels, dtype=torch.long),
    }


def train_ner(data_dir: Path, cfg: Dict, preset: Dict, out_dir: Path) -> Dict:
    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "ner_train.jsonl"),
            "dev": str(data_dir / "ner_dev.jsonl"),
            "test": str(data_dir / "ner_test.jsonl"),
        },
    )
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])

    def tokenize_and_align(examples):
        tokenized = tokenizer(
            examples["tokens"],
            truncation=True,
            max_length=cfg["ner_max_length"],
            is_split_into_words=True,
        )
        aligned_labels = []
        for i, tags in enumerate(examples["ner_tags"]):
            word_ids = tokenized.word_ids(batch_index=i)
            prev_word_idx = None
            label_ids = []
            for word_idx in word_ids:
                if word_idx is None:
                    label_ids.append(-100)
                elif word_idx != prev_word_idx:
                    label_ids.append(NER_LABEL2ID[tags[word_idx]])
                else:
                    label_ids.append(-100)
                prev_word_idx = word_idx
            aligned_labels.append(label_ids)
        tokenized["labels"] = aligned_labels
        return tokenized

    tok_ds = ds.map(tokenize_and_align, batched=True, remove_columns=["doc_key", "tokens", "ner_tags"])
    model = AutoModelForTokenClassification.from_pretrained(
        cfg["base_model"],
        num_labels=len(NER_LABELS),
        id2label=NER_ID2LABEL,
        label2id=NER_LABEL2ID,
        use_safetensors=False,
    )

    def compute_ner_metrics(eval_pred):
        logits, labels = eval_pred
        preds = np.argmax(logits, axis=-1)
        true_seqs, pred_seqs = [], []
        for p_row, l_row in zip(preds, labels):
            t_seq, p_seq = [], []
            for p_val, l_val in zip(p_row, l_row):
                if l_val != -100:
                    t_seq.append(NER_ID2LABEL[int(l_val)])
                    p_seq.append(NER_ID2LABEL[int(p_val)])
            true_seqs.append(t_seq)
            pred_seqs.append(p_seq)
        return {
            "entity_precision": round(float(seq_prec(true_seqs, pred_seqs)), 4),
            "entity_recall": round(float(seq_rec(true_seqs, pred_seqs)), 4),
            "entity_f1": round(float(seq_f1(true_seqs, pred_seqs)), 4),
        }

    use_fp16 = bool(preset.get("fp16", False) and torch.cuda.is_available())
    args = TrainingArguments(
        output_dir=str(out_dir.parent / "runs_ner"),
        per_device_train_batch_size=preset["batch_size"],
        per_device_eval_batch_size=preset["batch_size"],
        gradient_accumulation_steps=preset["gradient_accumulation_steps"],
        learning_rate=preset["learning_rate"],
        weight_decay=preset["weight_decay"],
        num_train_epochs=preset["ner_epochs"],
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="entity_f1",
        fp16=use_fp16,
        logging_steps=20,
        seed=cfg["seed"],
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=args,
        train_dataset=tok_ds["train"],
        eval_dataset=tok_ds["dev"],
        data_collator=DataCollatorForTokenClassification(tokenizer=tokenizer),
        compute_metrics=compute_ner_metrics,
    )
    trainer.train()
    test_res = trainer.predict(tok_ds["test"])
    metrics = compute_ner_metrics((test_res.predictions, test_res.label_ids))

    ner_dir = out_dir / "ner"
    ner_dir.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(ner_dir))
    tokenizer.save_pretrained(str(ner_dir))
    return {
        "metrics": metrics,
        "test_sentences": len(ds["test"]),
        "history": [
            {k: v for k, v in e.items() if isinstance(v, (int, float))}
            for e in trainer.state.log_history
        ],
    }


def train_relation(data_dir: Path, cfg: Dict, preset: Dict, out_dir: Path) -> Dict:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(cfg["base_model"])
    tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})
    e1_id = tokenizer.convert_tokens_to_ids("[E1]")
    e2_id = tokenizer.convert_tokens_to_ids("[E2]")

    train_ds = RelationDataset(data_dir / "rel_train.jsonl", tokenizer, cfg["rel_max_length"])
    dev_ds = RelationDataset(data_dir / "rel_dev.jsonl", tokenizer, cfg["rel_max_length"])
    test_ds = RelationDataset(data_dir / "rel_test.jsonl", tokenizer, cfg["rel_max_length"])

    train_labels = np.array([REL_LABEL2ID[r["label"]] for r in train_ds.records])
    present = np.unique(train_labels)
    raw_w = compute_class_weight("balanced", classes=present, y=train_labels)
    w_arr = np.ones(len(SCIERC_RELATION_LABELS), dtype=np.float32)
    for cls_i, w in zip(present, raw_w):
        w_arr[int(cls_i)] = min(float(w), 5.0)
    class_weights = torch.tensor(w_arr, dtype=torch.float32, device=device)

    model = SciBertRelationClassifier(
        pretrained_model_name_or_path=cfg["base_model"],
        num_labels=len(SCIERC_RELATION_LABELS),
        vocab_size=len(tokenizer),
        e1_token_id=e1_id,
        e2_token_id=e2_id,
    ).to(device)

    collate = lambda b: _collate_relation_batch(b, tokenizer.pad_token_id or 0)
    train_loader = DataLoader(train_ds, batch_size=preset["batch_size"], shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_ds, batch_size=preset["batch_size"], collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=preset["batch_size"], collate_fn=collate)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=preset["learning_rate"], weight_decay=preset["weight_decay"]
    )

    def eval_loader(loader):
        model.eval()
        all_preds, all_true = [], []
        with torch.no_grad():
            for batch in loader:
                out = model(
                    input_ids=batch["input_ids"].to(device),
                    attention_mask=batch["attention_mask"].to(device),
                )
                preds = torch.argmax(out["logits"], dim=-1).cpu().tolist()
                all_preds.extend(preds)
                all_true.extend(batch["labels"].tolist())
        # Evaluate positive relation labels (exclude NO-RELATION index 0)
        pos_labels = list(range(1, len(SCIERC_RELATION_LABELS)))
        p, r, f1, _ = precision_recall_fscore_support(
            all_true, all_preds, labels=pos_labels, average="micro", zero_division=0
        )
        return {
            "relation_precision": round(float(p), 4),
            "relation_recall": round(float(r), 4),
            "relation_f1": round(float(f1), 4),
        }

    best_f1 = -1.0
    history = []
    rel_dir = out_dir / "relation"
    rel_dir.mkdir(parents=True, exist_ok=True)

    for epoch in range(1, preset["rel_epochs"] + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            optimizer.zero_grad()
            out = model(
                input_ids=batch["input_ids"].to(device),
                attention_mask=batch["attention_mask"].to(device),
                labels=batch["labels"].to(device),
                class_weights=class_weights,
            )
            loss = out["loss"]
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += float(loss.item())

        dev_metrics = eval_loader(dev_loader)
        avg_loss = round(total_loss / max(1, len(train_loader)), 4)
        history.append({"epoch": epoch, "loss": avg_loss, **dev_metrics})
        print(f"Rel Epoch {epoch} | loss={avg_loss} | dev={dev_metrics}")

        if dev_metrics["relation_f1"] >= best_f1:
            best_f1 = dev_metrics["relation_f1"]
            tokenizer.save_pretrained(str(rel_dir))
            model.save_pretrained_bundle(
                rel_dir,
                meta={"labels": SCIERC_RELATION_LABELS, "best_dev_f1": best_f1},
            )

    # Load best & evaluate test
    best_ckpt = torch.load(rel_dir / "relation_model.pt", map_location=device, weights_only=False)
    model.load_state_dict(best_ckpt["state_dict"])
    test_metrics = eval_loader(test_loader)
    return {
        "metrics": test_metrics,
        "test_pairs": len(test_ds),
        "history": history,
    }


def eval_saved_ner(data_dir: Path, cfg: Dict, ner_dir: Path) -> Dict:
    ds = load_dataset(
        "json",
        data_files={"test": str(data_dir / "ner_test.jsonl")},
    )
    tokenizer = AutoTokenizer.from_pretrained(str(ner_dir))
    model = AutoModelForTokenClassification.from_pretrained(str(ner_dir))
    model.eval()

    true_seqs, pred_seqs = [], []
    for ex in ds["test"]:
        enc = tokenizer(
            ex["tokens"],
            truncation=True,
            max_length=cfg["ner_max_length"],
            is_split_into_words=True,
            return_tensors="pt",
        )
        word_ids = enc.word_ids(batch_index=0)
        with torch.no_grad():
            logits = model(**enc).logits[0]
        preds = torch.argmax(logits, dim=-1).tolist()
        t_seq, p_seq = [], []
        prev_w = None
        for p_id, w_id in zip(preds, word_ids):
            if w_id is not None and w_id != prev_w:
                t_seq.append(ex["ner_tags"][w_id])
                p_seq.append(NER_ID2LABEL[int(p_id)])
            prev_w = w_id
        true_seqs.append(t_seq)
        pred_seqs.append(p_seq)
    return {
        "metrics": {
            "entity_precision": round(float(seq_prec(true_seqs, pred_seqs)), 4),
            "entity_recall": round(float(seq_rec(true_seqs, pred_seqs)), 4),
            "entity_f1": round(float(seq_f1(true_seqs, pred_seqs)), 4),
        },
        "test_sentences": len(ds["test"]),
    }


def main():
    parser = argparse.ArgumentParser(description="Train & evaluate SciBERT SciERC NER + Relation models.")
    parser.add_argument("--preset", choices=["cpu_dev", "gpu_full"], default="cpu_dev")
    parser.add_argument("--config", type=Path, default=PROJECT_ROOT / "training" / "configs" / "entity_relation_config.json")
    parser.add_argument("--data-dir", type=Path, default=None)
    parser.add_argument("--skip-ner-if-exists", action="store_true")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    preset = cfg[f"{args.preset}_preset"]
    set_seed(cfg["seed"])

    raw_dir = PROJECT_ROOT / "datasets" / "raw" / "scierc"
    data_dir = args.data_dir or (PROJECT_ROOT / "datasets" / "processed" / "scierc")
    if not (data_dir / "ner_train.jsonl").exists():
        prepare_scierc_datasets(
            raw_dir,
            data_dir,
            max_train_docs=preset["max_train_docs"],
            max_dev_docs=preset["max_dev_docs"],
            max_test_docs=preset["max_test_docs"],
            neg_ratio=cfg["negative_sampling_ratio"],
            seed=cfg["seed"],
        )

    ckpt_root = PROJECT_ROOT / "model_checkpoints" / "entity_relation"
    ft_dir = ckpt_root / "fine_tuned"
    ner_dir = ft_dir / "ner"
    if args.skip_ner_if_exists and (ner_dir / "config.json").exists():
        print("Evaluating existing fine-tuned NER checkpoint...")
        ner_res = eval_saved_ner(data_dir, cfg, ner_dir)
    else:
        ner_res = train_ner(data_dir, cfg, preset, ft_dir)
    rel_res = train_relation(data_dir, cfg, preset, ft_dir)

    training_config_out = {
        "preset": args.preset,
        "base_model": cfg["base_model"],
        "dataset_name": cfg["dataset_name"],
        "seed": cfg["seed"],
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        **preset,
    }
    (ckpt_root / "training_config.json").write_text(json.dumps(training_config_out, indent=2), encoding="utf-8")

    metrics_out = {
        "model_key": "entity_relation",
        "dataset_name": "SciERC",
        "split_name": "test",
        "num_samples": ner_res["test_sentences"],
        "metrics": {
            **ner_res["metrics"],
            **rel_res["metrics"],
            "test_relation_pairs": rel_res["test_pairs"],
        },
        "confusion_matrix": None,
        "training_history": rel_res["history"],
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "note": f"Real SciERC test metrics ({args.preset} preset) for entity-level NER (seqeval) and relation-level micro-F1.",
    }
    (ckpt_root / "metrics.json").write_text(json.dumps(metrics_out, indent=2), encoding="utf-8")
    print("Saved fine-tuned SciERC NER+Relation models and metrics:", metrics_out["metrics"])


if __name__ == "__main__":
    main()
