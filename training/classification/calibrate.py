"""Fit temperature scaling on validation logits and compute ECE & Brier Score for Model 1."""

import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = PROJECT_ROOT / "model_checkpoints" / "classification"
FT_DIR = CKPT_ROOT / "fine_tuned"
DATA_DIR = PROJECT_ROOT / "datasets" / "processed" / "classification"


def compute_ece(probs: np.ndarray, labels: np.ndarray, n_bins: int = 10) -> float:
    """Compute Expected Calibration Error (ECE) over equal-width confidence bins."""
    confidences = np.max(probs, axis=1)
    predictions = np.argmax(probs, axis=1)
    accuracies = (predictions == labels).astype(np.float64)
    bin_boundaries = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(labels)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = bin_boundaries[i], bin_boundaries[i + 1]
        if i == 0:
            mask = (confidences >= lo) & (confidences <= hi)
        else:
            mask = (confidences > lo) & (confidences <= hi)
        count = np.sum(mask)
        if count > 0:
            ece += (count / n) * abs(float(np.mean(accuracies[mask])) - float(np.mean(confidences[mask])))
    return round(float(ece), 4)


def compute_brier_score(probs: np.ndarray, labels: np.ndarray) -> float:
    """Compute multi-class Brier Score."""
    n, k = probs.shape
    if n == 0:
        return 0.0
    one_hot = np.zeros((n, k), dtype=np.float64)
    one_hot[np.arange(n), labels] = 1.0
    return round(float(np.mean(np.sum((probs - one_hot) ** 2, axis=1))), 4)


def find_optimal_temperature(logits: np.ndarray, labels: np.ndarray) -> float:
    """Find scalar temperature T minimizing validation NLL via grid + refinement."""
    logits_t = torch.tensor(logits, dtype=torch.float32)
    labels_t = torch.tensor(labels, dtype=torch.long)

    best_t = 1.0
    best_nll = float("inf")
    for t in np.linspace(0.35, 3.5, 64):
        nll = float(F.cross_entropy(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)

    # Local fine search around best_t
    for t in np.linspace(max(0.25, best_t - 0.15), best_t + 0.15, 31):
        nll = float(F.cross_entropy(logits_t / float(t), labels_t).item())
        if nll < best_nll:
            best_nll = nll
            best_t = float(t)
    return round(best_t, 4)


def _collect_logits(model, tokenizer, rows: List[Dict], max_len: int = 384) -> Tuple[np.ndarray, np.ndarray]:
    all_logits: List[np.ndarray] = []
    all_labels: List[int] = []
    batch_size = 16
    for i in range(0, len(rows), batch_size):
        batch = rows[i : i + batch_size]
        enc = tokenizer(
            [r["text"] for r in batch],
            padding=True,
            truncation=True,
            max_length=max_len,
            return_tensors="pt",
        )
        with torch.no_grad():
            out = model(**enc).logits.cpu().numpy()
        all_logits.append(out)
        all_labels.extend(int(r["label"]) for r in batch)
    return np.vstack(all_logits), np.array(all_labels, dtype=np.int64)


def main() -> None:
    if not FT_DIR.exists():
        raise FileNotFoundError(f"Fine-tuned checkpoint not found at {FT_DIR}")
    val_path = DATA_DIR / "validation.jsonl"
    test_path = DATA_DIR / "test.jsonl"
    if not val_path.exists():
        raise FileNotFoundError(f"Validation dataset not found at {val_path}")

    val_rows = [json.loads(line) for line in val_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    test_rows = (
        [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if test_path.exists()
        else val_rows
    )

    tokenizer = AutoTokenizer.from_pretrained(str(FT_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(FT_DIR))
    model.eval()

    val_logits, val_labels = _collect_logits(model, tokenizer, val_rows)
    opt_t = find_optimal_temperature(val_logits, val_labels)

    test_logits, test_labels = _collect_logits(model, tokenizer, test_rows)
    raw_probs = torch.softmax(torch.tensor(test_logits), dim=-1).numpy()
    cal_probs = torch.softmax(torch.tensor(test_logits) / opt_t, dim=-1).numpy()

    cal_data = {
        "temperature": opt_t,
        "validation_samples": len(val_rows),
        "test_samples": len(test_rows),
        "uncalibrated_ece": compute_ece(raw_probs, test_labels),
        "calibrated_ece": compute_ece(cal_probs, test_labels),
        "uncalibrated_brier_score": compute_brier_score(raw_probs, test_labels),
        "calibrated_brier_score": compute_brier_score(cal_probs, test_labels),
    }
    (CKPT_ROOT / "calibration.json").write_text(json.dumps(cal_data, indent=2), encoding="utf-8")

    metrics_path = CKPT_ROOT / "metrics.json"
    if metrics_path.exists():
        m = json.loads(metrics_path.read_text(encoding="utf-8"))
        m.setdefault("metrics", {})
        m["metrics"]["ece"] = cal_data["calibrated_ece"]
        m["metrics"]["brier_score"] = cal_data["calibrated_brier_score"]
        m["metrics"]["temperature"] = opt_t
        metrics_path.write_text(json.dumps(m, indent=2), encoding="utf-8")

    print(json.dumps(cal_data, indent=2))


if __name__ == "__main__":
    main()
