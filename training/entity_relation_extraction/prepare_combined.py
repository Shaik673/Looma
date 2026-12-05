"""Prepare combined multi-domain NER & Relation dataset from SciERC, SciREX, and MeasEval."""

import argparse
import csv
import json
from pathlib import Path
import random
import re
import sys
from typing import Dict, List, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT / "backend"))

from app.pipelines.labels import SCIERC_ENTITY_TYPES  # noqa: E402

MAX_SCIREX_SENTENCES_PER_DOC = 40


def _load_scirex(scirex_dir: Path, max_docs: int | None, neg_ratio: float, rng: random.Random) -> Dict[str, Tuple[List[Dict], List[Dict]]]:
    out: Dict[str, Tuple[List[Dict], List[Dict]]] = {}
    for split, fname in [("train", "train.jsonl"), ("dev", "dev.jsonl"), ("test", "test.jsonl")]:
        path = scirex_dir / fname
        ner_ex, rel_ex = [], []
        if not path.exists():
            out[split] = (ner_ex, rel_ex)
            continue

        with path.open("r", encoding="utf-8") as f:
            docs = []
            for idx, line in enumerate(f):
                if max_docs is not None and idx >= max_docs:
                    break
                if line.strip():
                    docs.append(json.loads(line))

        for doc in docs:
            words: List[str] = doc.get("words", [])
            sentences: List[List[int]] = doc.get("sentences", [])
            ner_spans: List[List] = doc.get("ner", [])
            n_ary: List[Dict] = doc.get("n_ary_relations", [])

            # Map document-level n-ary tuples to pairwise relation types
            pair_rel_lookup: Dict[Tuple[str, str], str] = {}
            for rel in n_ary:
                m_txt = (rel.get("Method") or "").lower().replace("_", " ").strip()
                t_txt = (rel.get("Task") or "").lower().replace("_", " ").strip()
                mat_txt = (rel.get("Material") or "").lower().replace("_", " ").strip()
                met_txt = (rel.get("Metric") or "").lower().replace("_", " ").strip()
                if m_txt and t_txt:
                    pair_rel_lookup[(m_txt, t_txt)] = "USED-FOR"
                if m_txt and mat_txt:
                    pair_rel_lookup[(m_txt, mat_txt)] = "EVALUATED-WITH"
                if m_txt and met_txt:
                    pair_rel_lookup[(m_txt, met_txt)] = "EVALUATED-WITH"

            for s_start, s_end in sentences[:MAX_SCIREX_SENTENCES_PER_DOC]:
                sent_tokens = words[s_start:s_end]
                if len(sent_tokens) < 4:
                    continue
                tags = ["O"] * len(sent_tokens)
                local_ents: List[Tuple[int, int, str, str]] = []
                for es, ee, etype in ner_spans:
                    if etype not in SCIERC_ENTITY_TYPES:
                        continue
                    ls, le = es - s_start, ee - 1 - s_start
                    if 0 <= ls <= le < len(sent_tokens):
                        tags[ls] = f"B-{etype}"
                        for k in range(ls + 1, le + 1):
                            tags[k] = f"I-{etype}"
                        span_str = " ".join(sent_tokens[ls : le + 1]).lower()
                        local_ents.append((ls, le, etype, span_str))

                if any(t != "O" for t in tags):
                    ner_ex.append({"doc_key": doc.get("doc_id", ""), "tokens": sent_tokens, "ner_tags": tags})

                if len(local_ents) >= 2:
                    neg_cands = []
                    pos_cnt = 0
                    for i, (s1, e1, _, txt1) in enumerate(local_ents[:6]):
                        for j, (s2, e2, _, txt2) in enumerate(local_ents[:6]):
                            if i == j or not (e1 < s2 or e2 < s1):
                                continue
                            rtype = pair_rel_lookup.get((txt1, txt2))
                            if rtype:
                                pos_cnt += 1
                                rel_ex.append({"tokens": sent_tokens, "e1": [s1, e1], "e2": [s2, e2], "label": rtype})
                            else:
                                neg_cands.append(([s1, e1], [s2, e2]))
                    if neg_cands and pos_cnt > 0:
                        for e1, e2 in rng.sample(neg_cands, min(len(neg_cands), int(pos_cnt * neg_ratio) + 1)):
                            rel_ex.append({"tokens": sent_tokens, "e1": e1, "e2": e2, "label": "NO-RELATION"})

        out[split] = (ner_ex, rel_ex)
    return out


def _load_measeval(measeval_dir: Path, rng: random.Random) -> Dict[str, Tuple[List[Dict], List[Dict]]]:
    """Convert MeasEval (multi-disciplinary measurements) into SciERC-compatible NER + RE pairs."""
    out: Dict[str, Tuple[List[Dict], List[Dict]]] = {"train": ([], []), "dev": ([], []), "test": ([], [])}
    split_dirs = [
        ("train", measeval_dir / "data" / "train"),
        ("test", measeval_dir / "data" / "eval"),
    ]
    type_map = {
        "MeasuredEntity": "OtherScientificTerm",
        "MeasuredProperty": "Metric",
        "Quantity": "Metric",
    }

    for split, sdir in split_dirs:
        tsv_dir = sdir / "tsv"
        txt_dir = sdir / "text"
        if not tsv_dir.exists() or not txt_dir.exists():
            continue
        ner_ex, rel_ex = [], []
        for tsv_path in sorted(tsv_dir.glob("*.tsv")):
            txt_path = txt_dir / f"{tsv_path.stem}.txt"
            if not txt_path.exists():
                continue
            full_text = txt_path.read_text(encoding="utf-8", errors="replace")
            anns: Dict[str, Dict] = {}
            with tsv_path.open("r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f, delimiter="\t")
                for row in reader:
                    atype = row.get("annotType", "")
                    if atype not in type_map:
                        continue
                    try:
                        s_off = int(row["startOffset"])
                        e_off = int(row["endOffset"])
                    except (ValueError, TypeError):
                        continue
                    other = {}
                    if row.get("other"):
                        try:
                            other = json.loads(row["other"])
                        except json.JSONDecodeError:
                            pass
                    anns[row["annotId"]] = {
                        "id": row["annotId"],
                        "type": type_map[atype],
                        "raw_type": atype,
                        "start": s_off,
                        "end": e_off,
                        "other": other,
                    }

            # Split into sentences and map MeasEval offsets
            sent_start = 0
            for m in re.finditer(r"(?<=[.!?])\s+(?=[A-Z0-9])|\n+", full_text):
                sent_end = m.start()
                sent_text = full_text[sent_start:sent_end]
                tok_spans = [(tm.group(0), tm.start(), tm.end()) for tm in re.finditer(r"\S+", sent_text)]
                if len(tok_spans) >= 4:
                    tokens = [t[0] for t in tok_spans]
                    tags = ["O"] * len(tokens)
                    ent_tok_map: Dict[str, Tuple[int, int]] = {}
                    for aid, a in anns.items():
                        if a["start"] >= sent_start and a["end"] <= sent_end:
                            rs, re_ = a["start"] - sent_start, a["end"] - sent_start
                            matched = [i for i, (_, ts, te) in enumerate(tok_spans) if max(ts, rs) < min(te, re_)]
                            if matched:
                                ts_i, te_i = matched[0], matched[-1]
                                ent_tok_map[aid] = (ts_i, te_i)
                                tags[ts_i] = f"B-{a['type']}"
                                for k in range(ts_i + 1, te_i + 1):
                                    tags[k] = f"I-{a['type']}"
                    if any(t != "O" for t in tags):
                        ner_ex.append({"doc_key": tsv_path.stem, "tokens": tokens, "ner_tags": tags})
                    for aid, a in anns.items():
                        if aid not in ent_tok_map:
                            continue
                        for rel_key, rel_label in [("HasQuantity", "EVALUATED-WITH"), ("HasProperty", "FEATURE-OF")]:
                            tgt_id = a["other"].get(rel_key)
                            if tgt_id and tgt_id in ent_tok_map:
                                e1, e2 = ent_tok_map[aid], ent_tok_map[tgt_id]
                                if e1[1] < e2[0] or e2[1] < e1[0]:
                                    rel_ex.append({"tokens": tokens, "e1": list(e1), "e2": list(e2), "label": rel_label})
                sent_start = m.end()

        if split == "train" and ner_ex:
            # Carve 15% of train into dev
            cut = int(len(ner_ex) * 0.85)
            out["train"] = (ner_ex[:cut], rel_ex[: int(len(rel_ex) * 0.85)])
            out["dev"] = (ner_ex[cut:], rel_ex[int(len(rel_ex) * 0.85) :])
        else:
            out[split] = (ner_ex, rel_ex)
    return out


def prepare_combined_datasets(
    scierc_processed_dir: Path,
    scirex_dir: Path,
    measeval_dir: Path,
    output_dir: Path,
    max_scirex_docs: int | None = 150,
    seed: int = 42,
) -> Dict:
    output_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    scirex = _load_scirex(scirex_dir, max_docs=max_scirex_docs, neg_ratio=1.5, rng=rng)
    measeval = _load_measeval(measeval_dir, rng=rng)
    summary = {"datasets": ["SciERC", "SciREX", "MeasEval"], "splits": {}}

    for split in ("train", "dev", "test"):
        ner_all, rel_all = [], []
        for prefix, bucket in [("ner", ner_all), ("rel", rel_all)]:
            p = scierc_processed_dir / f"{prefix}_{split}.jsonl"
            if p.exists():
                bucket.extend(json.loads(ln) for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip())
        ner_all.extend(scirex[split][0])
        rel_all.extend(scirex[split][1])
        ner_all.extend(measeval[split][0])
        rel_all.extend(measeval[split][1])

        rng.shuffle(ner_all)
        rng.shuffle(rel_all)
        with (output_dir / f"ner_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in ner_all:
                f.write(json.dumps(r) + "\n")
        with (output_dir / f"rel_{split}.jsonl").open("w", encoding="utf-8") as f:
            for r in rel_all:
                f.write(json.dumps(r) + "\n")
        summary["splits"][split] = {"ner_sentences": len(ner_all), "relation_pairs": len(rel_all)}

    (output_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Combine SciERC + SciREX + MeasEval datasets for Model 2.")
    parser.add_argument("--scierc-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "scierc")
    parser.add_argument("--scirex-dir", type=Path, default=PROJECT_ROOT / "datasets" / "release_data")
    parser.add_argument("--measeval-dir", type=Path, default=PROJECT_ROOT / "datasets" / "MeasEval-main")
    parser.add_argument("--output-dir", type=Path, default=PROJECT_ROOT / "datasets" / "processed" / "scierc_combined")
    parser.add_argument("--max-scirex-docs", type=int, default=150)
    args = parser.parse_args()
    print(json.dumps(prepare_combined_datasets(args.scierc_dir, args.scirex_dir, args.measeval_dir, args.output_dir, args.max_scirex_docs), indent=2))
