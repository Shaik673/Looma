"""Prepare multi-discipline classification dataset from OpenAlex S3 JSONL.gz shards."""

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
import random
import sys
from typing import Dict, List, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.labels import EXTENDED_DOMAIN_LABELS  # noqa: E402

OPENALEX_FIELD_TO_LOOMA: Dict[str, str] = {
    "Artificial Intelligence": "Artificial Intelligence",
    "Computer Vision and Pattern Recognition": "Computer Vision",
    "Computational Theory and Mathematics": "Machine Learning",
    "Software": "Software Engineering",
    "Information Systems": "Data Mining & IR",
    "Signal Processing": "Machine Learning",
    "Computer Networks and Communications": "Software Engineering",
    "Mathematics": "Mathematics",
    "Applied Mathematics": "Mathematics",
    "Statistics and Probability": "Mathematics",
    "Physics and Astronomy": "Physics",
    "Nuclear and High Energy Physics": "Physics",
    "Atomic and Molecular Physics, and Optics": "Physics",
    "Condensed Matter Physics": "Physics",
    "Medicine": "Biomedical Research",
    "Biochemistry, Genetics and Molecular Biology": "Biomedical Research",
    "Neuroscience": "Biomedical Research",
    "Immunology and Microbiology": "Biomedical Research",
    "Pharmacology, Toxicology and Pharmaceutics": "Biomedical Research",
    "Environmental Science": "Environmental & Earth Sciences",
    "Earth and Planetary Sciences": "Environmental & Earth Sciences",
    "Agricultural and Biological Sciences": "Environmental & Earth Sciences",
    "Materials Science": "Materials Science & Engineering",
    "Chemical Engineering": "Materials Science & Engineering",
    "Chemistry": "Materials Science & Engineering",
}


def reconstruct_abstract(inv_index: Optional[Dict[str, List[int]]]) -> str:
    if not inv_index or not isinstance(inv_index, dict):
        return ""
    max_pos = 0
    for positions in inv_index.values():
        if positions:
            max_pos = max(max_pos, max(positions))
    if max_pos > 1500:
        return ""
    tokens = [""] * (max_pos + 1)
    for word, positions in inv_index.items():
        for pos in positions:
            if 0 <= pos <= max_pos:
                tokens[pos] = word
    return " ".join(t for t in tokens if t).strip()


def map_openalex_topic(work: Dict) -> Optional[str]:
    pt = work.get("primary_topic") or {}
    subfield = (pt.get("subfield") or {}).get("display_name") or ""
    field = (pt.get("field") or {}).get("display_name") or ""
    topic_name = (pt.get("display_name") or "").lower()

    if "natural language" in topic_name or "computational linguistics" in topic_name:
        return "Natural Language Processing"
    if "computer vision" in topic_name or "image" in topic_name:
        return "Computer Vision"
    if "robot" in topic_name or "autonomous vehicle" in topic_name:
        return "Robotics"
    if "machine learning" in topic_name or "deep learning" in topic_name:
        return "Machine Learning"

    for key in (subfield, field):
        if key in OPENALEX_FIELD_TO_LOOMA:
            return OPENALEX_FIELD_TO_LOOMA[key]
    return None


def prepare_openalex_dataset(
    snapshot_dir: Path,
    output_dir: Path,
    max_per_class: int = 3000,
    seed: int = 42,
) -> Dict:
    gz_files = sorted(snapshot_dir.rglob("*.gz"))
    if not gz_files:
        raise FileNotFoundError(f"No OpenAlex .gz shards found under {snapshot_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    label2id = {lbl: idx for idx, lbl in enumerate(EXTENDED_DOMAIN_LABELS)}
    buckets: Dict[str, List[Dict]] = {lbl: [] for lbl in EXTENDED_DOMAIN_LABELS}
    seen_ids = set()

    for gz_path in gz_files:
        print(f"Scanning {gz_path.name}...")
        with gzip.open(gz_path, "rt", encoding="utf-8", errors="replace") as f:
            for line in f:
                if not line.strip():
                    continue
                try:
                    w = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if w.get("language") != "en":
                    continue
                wid = str(w.get("id") or "")
                title = (w.get("title") or "").strip()
                if not title or not wid or wid in seen_ids:
                    continue
                domain = map_openalex_topic(w)
                if domain is None or len(buckets[domain]) >= max_per_class:
                    continue
                abstract = reconstruct_abstract(w.get("abstract_inverted_index"))
                if len(abstract.split()) < 30:
                    continue
                seen_ids.add(wid)
                buckets[domain].append(
                    {
                        "id": wid,
                        "text": f"{title}\n\n{abstract}",
                        "label_name": domain,
                        "label": label2id[domain],
                        "work_type": w.get("type", "article"),
                    }
                )
        if all(len(v) >= max_per_class for v in buckets.values()):
            break

    train_rows, val_rows, test_rows = [], [], []
    for lbl, items in buckets.items():
        rng.shuffle(items)
        n = len(items)
        n_tr = int(n * 0.8)
        n_val = int(n * 0.1)
        train_rows.extend(items[:n_tr])
        val_rows.extend(items[n_tr : n_tr + n_val])
        test_rows.extend(items[n_tr + n_val :])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)
    rng.shuffle(test_rows)

    for split_name, rows in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
        with (output_dir / f"{split_name}.jsonl").open("w", encoding="utf-8") as out_f:
            for r in rows:
                out_f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "dataset": "OpenAlex Works Snapshot",
        "labels": EXTENDED_DOMAIN_LABELS,
        "splits": {
            "train": {"count": len(train_rows), "distribution": dict(Counter(r["label_name"] for r in train_rows))},
            "validation": {"count": len(val_rows), "distribution": dict(Counter(r["label_name"] for r in val_rows))},
            "test": {"count": len(test_rows), "distribution": dict(Counter(r["label_name"] for r in test_rows))},
        },
    }
    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare multi-discipline OpenAlex dataset for Model 1.")
    parser.add_argument("--snapshot-dir", type=Path, default=PROJECT_ROOT / "openalex-snapshot")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "classification_openalex")
    parser.add_argument("--max-per-class", type=int, default=2500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    print(json.dumps(prepare_openalex_dataset(args.snapshot_dir, args.output_dir, args.max_per_class, args.seed), indent=2))
