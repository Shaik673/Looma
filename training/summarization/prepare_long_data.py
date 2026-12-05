"""Prepare long-document & review-paper summarization dataset (SumSurvery + ccdv/arxiv-summarization + SciTLDR)."""

import argparse
import json
from pathlib import Path
import random
import socket
from typing import Dict, List

_orig = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def prepare_sumsurvery_and_arxiv(
    sumsurvery_dir: Path,
    output_dir: Path,
    max_sumsurvery: int = 8000,
    max_arxiv: int = 8000,
    include_arxiv_hf: bool = True,
    seed: int = 42,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    records: List[Dict] = []

    src_file = sumsurvery_dir / "train.source"
    tgt_file = sumsurvery_dir / "train.target"
    if src_file.exists() and tgt_file.exists():
        print(f"Streaming up to {max_sumsurvery} survey/review pairs from {sumsurvery_dir}...")
        with src_file.open("r", encoding="utf-8", errors="replace") as fs, tgt_file.open("r", encoding="utf-8", errors="replace") as ft:
            for idx, (s_line, t_line) in enumerate(zip(fs, ft)):
                if len(records) >= max_sumsurvery:
                    break
                s_clean = s_line.strip()
                t_clean = t_line.strip()
                if len(s_clean.split()) < 40 or len(t_clean.split()) < 15:
                    continue
                records.append(
                    {
                        "paper_id": f"sumsurvery_{idx}",
                        "source": "SumSurvery",
                        "input_text": s_clean,
                        "target_text": t_clean,
                    }
                )

    if include_arxiv_hf and max_arxiv > 0:
        from datasets import load_dataset

        print(f"Streaming up to {max_arxiv} pairs from ccdv/arxiv-summarization (section)...")
        ds = load_dataset("ccdv/arxiv-summarization", "section", split="train", streaming=True)
        for idx, row in enumerate(ds):
            if idx >= max_arxiv:
                break
            art = (row.get("article") or "").strip()
            abs_txt = (row.get("abstract") or "").strip()
            if len(art.split()) < 40 or len(abs_txt.split()) < 15:
                continue
            records.append(
                {
                    "paper_id": f"arxiv_sum_{idx}",
                    "source": "ccdv/arxiv-summarization",
                    "input_text": art,
                    "target_text": abs_txt,
                }
            )

    rng.shuffle(records)
    n = len(records)
    n_tr = int(n * 0.85)
    n_val = int(n * 0.075)
    splits = {
        "train": records[:n_tr],
        "validation": records[n_tr : n_tr + n_val],
        "test": records[n_tr + n_val :],
    }

    for split_name, rows in splits.items():
        with (output_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "datasets": ["SumSurvery", "ccdv/arxiv-summarization"] if include_arxiv_hf else ["SumSurvery"],
        "splits": {k: len(v) for k, v in splits.items()},
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare long-document & survey summarization dataset.")
    parser.add_argument("--sumsurvery-dir", type=Path, default=PROJECT_ROOT / "datasets" / "SumSurvery")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "summarization_long")
    parser.add_argument("--max-sumsurvery", type=int, default=8000)
    parser.add_argument("--max-arxiv", type=int, default=8000)
    parser.add_argument("--skip-arxiv-hf", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            prepare_sumsurvery_and_arxiv(
                args.sumsurvery_dir,
                args.output_dir,
                args.max_sumsurvery,
                args.max_arxiv,
                include_arxiv_hf=not args.skip_arxiv_hf,
            ),
            indent=2,
        )
    )
