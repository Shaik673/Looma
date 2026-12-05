"""Dataset preparation for Model 2: SciERC Scientific Entity and Relation Extraction."""

import argparse
import io
import json
from pathlib import Path
import random
import re
import socket
import sys
import tarfile
from typing import Dict, List, Tuple

import httpx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.labels import SCIERC_ENTITY_TYPES, SCIERC_RELATION_LABELS  # noqa: E402

SCIERC_RAW_URL = "https://nlp.cs.washington.edu/sciIE/data/sciERC_raw.tar.gz"


def _enable_ipv4_if_needed():
    orig = socket.getaddrinfo
    socket.getaddrinfo = lambda h, p, f=0, t=0, pr=0, fl=0: orig(h, p, socket.AF_INET, t, pr, fl)


def download_and_extract_scierc(raw_dir: Path) -> Path:
    raw_dir.mkdir(parents=True, exist_ok=True)
    if list(raw_dir.glob("*.ann")) and list(raw_dir.glob("*.txt")):
        return raw_dir

    _enable_ipv4_if_needed()
    print(f"Downloading SciERC raw archive (3.3 MB) from {SCIERC_RAW_URL}...")
    with httpx.Client(follow_redirects=True, timeout=60, verify=False) as client:
        resp = client.get(SCIERC_RAW_URL)
        resp.raise_for_status()

    with tarfile.open(fileobj=io.BytesIO(resp.content), mode="r:gz") as tf:
        for member in tf.getmembers():
            name = Path(member.name).name
            if name.endswith(".txt") or name.endswith(".ann"):
                extracted = tf.extractfile(member)
                if extracted is not None:
                    (raw_dir / name).write_bytes(extracted.read())
    return raw_dir


def _tokenize_with_char_spans(text: str) -> List[Tuple[str, int, int]]:
    return [(m.group(0), m.start(), m.end()) for m in re.finditer(r"\S+", text)]


def _split_sentences_char_spans(text: str) -> List[Tuple[int, int]]:
    """Split Brat document text into sentence character intervals."""
    spans: List[Tuple[int, int]] = []
    start = 0
    for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", text):
        end = m.start()
        if end > start:
            spans.append((start, end))
        start = m.end()
    if start < len(text):
        spans.append((start, len(text)))
    return spans


def _parse_brat_doc(
    doc_id: str, txt_path: Path, ann_path: Path, neg_ratio: float, rng: random.Random
) -> Tuple[List[Dict], List[Dict]]:
    text = txt_path.read_text(encoding="utf-8", errors="replace")
    ann_lines = ann_path.read_text(encoding="utf-8", errors="replace").splitlines()

    entities: Dict[str, Dict] = {}
    relations: List[Tuple[str, str, str]] = []

    for line in ann_lines:
        if line.startswith("T"):
            parts = line.split("\t")
            if len(parts) < 3:
                continue
            tid = parts[0].strip()
            meta = parts[1].split()
            etype = meta[0]
            if etype not in SCIERC_ENTITY_TYPES:
                continue
            # Handle discontinuous Brat spans by taking outer start/end
            try:
                start_char = int(meta[1])
                end_char = int(parts[1].replace(";", " ").split()[-1])
            except ValueError:
                continue
            entities[tid] = {
                "tid": tid,
                "type": etype,
                "start": start_char,
                "end": end_char,
            }
        elif line.startswith("R"):
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            fields = parts[1].split()
            if len(fields) < 3:
                continue
            rtype = fields[0]
            if rtype not in SCIERC_RELATION_LABELS:
                continue
            arg1 = fields[1].split(":", 1)[-1]
            arg2 = fields[2].split(":", 1)[-1]
            if arg1 in entities and arg2 in entities:
                relations.append((rtype, arg1, arg2))

    ner_examples: List[Dict] = []
    rel_examples: List[Dict] = []

    for s_start, s_end in _split_sentences_char_spans(text):
        sent_text = text[s_start:s_end]
        tok_spans = _tokenize_with_char_spans(sent_text)
        if len(tok_spans) < 3:
            continue
        tokens = [t[0] for t in tok_spans]
        tags = ["O"] * len(tokens)

        # Map entities inside this sentence to token index spans
        sent_ent_tok_spans: Dict[str, Tuple[int, int]] = {}
        for tid, ent in entities.items():
            if ent["start"] >= s_start and ent["end"] <= s_end:
                rel_s = ent["start"] - s_start
                rel_e = ent["end"] - s_start
                matched_indices = [
                    idx
                    for idx, (_, ts, te) in enumerate(tok_spans)
                    if max(ts, rel_s) < min(te, rel_e)
                ]
                if not matched_indices:
                    continue
                t_start, t_end = matched_indices[0], matched_indices[-1]
                sent_ent_tok_spans[tid] = (t_start, t_end)
                tags[t_start] = f"B-{ent['type']}"
                for k in range(t_start + 1, t_end + 1):
                    tags[k] = f"I-{ent['type']}"

        ner_examples.append({"doc_key": doc_id, "tokens": tokens, "ner_tags": tags})

        pos_map: Dict[Tuple[str, str], str] = {}
        for rtype, arg1, arg2 in relations:
            if arg1 in sent_ent_tok_spans and arg2 in sent_ent_tok_spans:
                pos_map[(arg1, arg2)] = rtype

        tids = list(sent_ent_tok_spans.keys())
        neg_candidates = []
        for t1 in tids:
            for t2 in tids:
                if t1 == t2:
                    continue
                e1 = sent_ent_tok_spans[t1]
                e2 = sent_ent_tok_spans[t2]
                # Skip overlapping spans
                if not (e1[1] < e2[0] or e2[1] < e1[0]):
                    continue
                if (t1, t2) in pos_map:
                    rel_examples.append(
                        {
                            "tokens": tokens,
                            "e1": list(e1),
                            "e2": list(e2),
                            "label": pos_map[(t1, t2)],
                        }
                    )
                else:
                    neg_candidates.append((e1, e2))

        if neg_candidates:
            k_neg = min(len(neg_candidates), max(1, int(max(1, len(pos_map)) * neg_ratio)))
            for e1, e2 in rng.sample(neg_candidates, k_neg):
                rel_examples.append(
                    {
                        "tokens": tokens,
                        "e1": list(e1),
                        "e2": list(e2),
                        "label": "NO-RELATION",
                    }
                )

    return ner_examples, rel_examples


def prepare_scierc_datasets(
    raw_dir: Path,
    processed_dir: Path,
    max_train_docs: int | None = None,
    max_dev_docs: int | None = None,
    max_test_docs: int | None = None,
    neg_ratio: float = 2.0,
    seed: int = 42,
) -> Dict:
    download_and_extract_scierc(raw_dir)
    processed_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)

    doc_ids = sorted(p.stem for p in raw_dir.glob("*.ann") if (raw_dir / f"{p.stem}.txt").exists())
    rng.shuffle(doc_ids)

    n = len(doc_ids)
    n_train = int(n * 0.7)
    n_dev = int(n * 0.1)
    splits_docs = {
        "train": doc_ids[:n_train],
        "dev": doc_ids[n_train : n_train + n_dev],
        "test": doc_ids[n_train + n_dev :],
    }
    caps = {"train": max_train_docs, "dev": max_dev_docs, "test": max_test_docs}
    summary = {"dataset": "SciERC (UW Raw Brat Release)", "total_docs": n, "splits": {}}

    for split in ("train", "dev", "test"):
        chosen = splits_docs[split]
        if caps[split] is not None:
            chosen = chosen[: caps[split]]
        ner_all, rel_all = [], []
        for did in chosen:
            ne, re_list = _parse_brat_doc(
                did, raw_dir / f"{did}.txt", raw_dir / f"{did}.ann", neg_ratio, rng
            )
            ner_all.extend(ne)
            rel_all.extend(re_list)

        with (processed_dir / f"ner_{split}.jsonl").open("w", encoding="utf-8") as f:
            for item in ner_all:
                f.write(json.dumps(item) + "\n")
        with (processed_dir / f"rel_{split}.jsonl").open("w", encoding="utf-8") as f:
            for item in rel_all:
                f.write(json.dumps(item) + "\n")

        summary["splits"][split] = {
            "documents": len(chosen),
            "ner_sentences": len(ner_all),
            "relation_pairs": len(rel_all),
        }

    (processed_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare SciERC NER & Relation datasets.")
    parser.add_argument("--raw-dir", type=Path, default=PROJECT_ROOT / "datasets" / "raw" / "scierc")
    parser.add_argument("--processed-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "scierc")
    parser.add_argument("--max-train-docs", type=int, default=None)
    parser.add_argument("--max-dev-docs", type=int, default=None)
    parser.add_argument("--max-test-docs", type=int, default=None)
    args = parser.parse_args()
    out = prepare_scierc_datasets(
        args.raw_dir, args.processed_dir, args.max_train_docs, args.max_dev_docs, args.max_test_docs
    )
    print(json.dumps(out, indent=2))
