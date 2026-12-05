"""Unified evaluation status reporter across all three Looma NLP pipelines."""

import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CKPT_ROOT = PROJECT_ROOT / "model_checkpoints"


def summarize_evaluations():
    for key in ("classification", "entity_relation", "summarization"):
        metrics_file = CKPT_ROOT / key / "metrics.json"
        ft_dir = CKPT_ROOT / key / "fine_tuned"
        print(f"=== {key.upper()} ===")
        print("  Fine-tuned checkpoint present:", ft_dir.exists())
        if metrics_file.exists():
            data = json.loads(metrics_file.read_text(encoding="utf-8"))
            print("  Dataset:", data.get("dataset_name"))
            print("  Samples:", data.get("num_samples"))
            print("  Metrics:", json.dumps(data.get("metrics", {})))
        else:
            print("  Status: Not yet evaluated (no metrics.json)")


if __name__ == "__main__":
    summarize_evaluations()
