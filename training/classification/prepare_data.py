"""Dataset preparation for Model 1: Scientific Research Domain Classification (arXiv)."""

import argparse
from collections import Counter
import json
from pathlib import Path
import random
import socket
import sys
from typing import Dict, List

import httpx

_orig = socket.getaddrinfo
socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: _orig(h, p, socket.AF_INET, t, pr, fl)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.labels import DOMAIN_LABELS, map_arxiv_category_path_to_domain  # noqa: E402


def _fetch_rows_via_hf_server(split: str, target_count: int) -> List[Dict]:
    """Fast paginated fetch from HF datasets-server without downloading full 204k-row parquet."""
    rows: List[Dict] = []
    offset = 0
    batch = 100
    max_scan = max(target_count * 4, 2500)
    with httpx.Client(timeout=20) as client:
        while len(rows) < target_count and offset < max_scan:
            url = (
                "https://datasets-server.huggingface.co/rows"
                f"?dataset=TimSchopf%2Farxiv_categories&config=default&split={split}&offset={offset}&length={batch}"
            )
            resp = client.get(url)
            if resp.status_code != 200:
                break
            payload = resp.json().get("rows", [])
            if not payload:
                break
            for item in payload:
                rows.append(item["row"])
            offset += batch
    return rows


def _stratified_cap(records: List[Dict], max_samples: int | None, seed: int) -> List[Dict]:
    if max_samples is None or len(records) <= max_samples:
        return records
    rng = random.Random(seed)
    by_label: Dict[str, List[Dict]] = {lbl: [] for lbl in DOMAIN_LABELS}
    for r in records:
        by_label[r["label_name"]].append(r)

    per_class = max(1, max_samples // len(DOMAIN_LABELS))
    selected: List[Dict] = []
    leftover: List[Dict] = []
    for lbl in DOMAIN_LABELS:
        bucket = by_label[lbl]
        rng.shuffle(bucket)
        selected.extend(bucket[:per_class])
        leftover.extend(bucket[per_class:])

    if len(selected) < max_samples and leftover:
        rng.shuffle(leftover)
        selected.extend(leftover[: max_samples - len(selected)])
    rng.shuffle(selected)
    return selected[:max_samples]


def prepare_classification_dataset(
    output_dir: Path,
    max_train: int | None = None,
    max_val: int | None = None,
    max_test: int | None = None,
    seed: int = 42,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    use_fast_api = max_train is not None and max_train <= 3000

    if not use_fast_api:
        from datasets import load_dataset

        ds = load_dataset("TimSchopf/arxiv_categories")
    else:
        ds = {
            "train": _fetch_rows_via_hf_server("train", max_train * 3),
            "validation": _fetch_rows_via_hf_server("validation", (max_val or 300) * 3),
            "test": _fetch_rows_via_hf_server("test", (max_test or 300) * 3),
        }

    seen_ids = set()
    seen_titles = set()
    splits_out: Dict[str, List[Dict]] = {}
    caps = {"train": max_train, "validation": max_val, "test": max_test}
    label2id = {lbl: idx for idx, lbl in enumerate(DOMAIN_LABELS)}

    for split_name in ("train", "validation", "test"):
        rows: List[Dict] = []
        for item in ds[split_name]:
            paper_id = str(item.get("id", ""))
            title = (item.get("title") or "").strip()
            abstract = (item.get("abstract") or "").strip()
            norm_title = title.lower()
            if not title or not abstract or paper_id in seen_ids or norm_title in seen_titles:
                continue
            domain = map_arxiv_category_path_to_domain(item.get("categories") or [])
            if domain is None:
                continue
            seen_ids.add(paper_id)
            seen_titles.add(norm_title)
            rows.append(
                {
                    "id": paper_id,
                    "text": f"{title}\n\n{abstract}",
                    "label_name": domain,
                    "label": label2id[domain],
                    "raw_categories": item.get("categories"),
                }
            )
        capped = _stratified_cap(rows, caps[split_name], seed=seed)
        splits_out[split_name] = capped
        out_file = output_dir / f"{split_name}.jsonl"
        with out_file.open("w", encoding="utf-8") as f:
            for r in capped:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "dataset": "TimSchopf/arxiv_categories",
        "labels": DOMAIN_LABELS,
        "splits": {
            k: {
                "count": len(v),
                "distribution": dict(Counter(r["label_name"] for r in v)),
            }
            for k, v in splits_out.items()
        },
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare arXiv domain classification dataset.")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "classification")
    parser.add_argument("--max-train", type=int, default=1200)
    parser.add_argument("--max-val", type=int, default=250)
    parser.add_argument("--max-test", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    summary = prepare_classification_dataset(
        args.output_dir, args.max_train, args.max_val, args.max_test, args.seed
    )
    print(json.dumps(summary, indent=2))
