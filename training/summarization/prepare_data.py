"""Dataset preparation for Model 3: Scientific Paper Summarization (SciTLDR)."""

import argparse
import json
from pathlib import Path
import socket
from typing import Dict, List

from datasets import load_dataset

_orig = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _format_split(ds_split, max_samples: int | None) -> List[Dict]:
    records: List[Dict] = []
    seen_ids = set()
    for row in ds_split:
        pid = str(row.get("paper_id") or "")
        if pid and pid in seen_ids:
            continue
        seen_ids.add(pid)
        source = row.get("source")
        if isinstance(source, list):
            source_text = " ".join(source)
        else:
            source_text = str(source or "")
        target = row.get("target")
        if isinstance(target, list):
            target_text = str(target[0]) if target else ""
        else:
            target_text = str(target or "")
        source_text = source_text.strip()
        target_text = target_text.strip()
        if not source_text or not target_text:
            continue
        records.append(
            {
                "paper_id": pid,
                "input_text": f"summarize: {source_text}",
                "target_text": target_text,
            }
        )
        if max_samples is not None and len(records) >= max_samples:
            break
    return records


def prepare_scitldr_dataset(
    output_dir: Path,
    max_train: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    ds = load_dataset("Blaise-g/scitldr")
    caps = {"train": max_train, "validation": max_val, "test": max_test}
    summary = {"dataset": "Blaise-g/scitldr", "license": "Apache-2.0", "splits": {}}

    for split in ("train", "validation", "test"):
        formatted = _format_split(ds[split], caps[split])
        out_file = output_dir / f"{split}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for r in formatted:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        summary["splits"][split] = len(formatted)

    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SciTLDR summarization dataset.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "summarization")
    parser.add_argument("--max-train", type=int, default=400)
    parser.add_argument("--max-val", type=int, default=80)
    parser.add_argument("--max-test", type=int, default=100)
    args = parser.parse_args()
    print(json.dumps(prepare_scitldr_dataset(args.output_dir, args.max_train, args.max_val, args.max_test), indent=2))
