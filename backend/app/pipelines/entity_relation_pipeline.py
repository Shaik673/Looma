"""Model 2: Scientific Entity and Relation Extraction Pipeline (SciBERT NER + Entity-Marker RE)."""

import gc
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForTokenClassification, AutoTokenizer

from app.core.config import get_settings
from app.core.logging import get_logger
from app.pipelines.entity_relation_model import SciBertRelationClassifier
from app.pipelines.labels import (
    ENTITY_MARKER_TOKENS,
    NER_ID2LABEL,
    NER_LABEL2ID,
    NER_LABELS,
    REL_ID2LABEL,
    SCIERC_RELATION_LABELS,
)
from app.services.document_processor import ExtractedDocument
from app.services.model_registry import get_model_registry
from app.utils.text_utils import split_sentences_with_offsets

logger = get_logger(__name__)

MAX_SENTENCES_PER_PAPER = 85
MAX_ENTITIES_PER_SENTENCE_FOR_RE = 7
MAX_RELATIONS_PER_SENTENCE = 3
MAX_CONJUNCTIONS_PER_PAPER = 2
RELATION_CONFIDENCE_THRESHOLD = 0.50
BROAD_RELATION_THRESHOLD = 0.68  # Higher bar for PART-OF / HYPONYM-OF
CONJUNCTION_THRESHOLD = 0.92       # Suppress weak CONJUNCTION chains

# Label-specific NER confidence thresholds (higher bar for noisy OtherScientificTerm)
NER_TYPE_THRESHOLDS: Dict[str, float] = {
    "Method": 0.42,
    "Task": 0.42,
    "Metric": 0.45,
    "Material": 0.42,
    "OtherScientificTerm": 0.50,
    "Generic": 0.60,
}

# Generic document/structural terms that should not become scientific entities unless part of a specific compound
STRUCTURAL_NOISE_TERMS = {
    "title", "abstract", "introduction", "body section", "body sections",
    "input document", "input documents", "paper", "study", "document",
    "methodology", "relations", "relation", "section", "sections",
    "text", "excerpt", "excerpts", "figure", "table", "appendix",
    "conclusion", "conclusions", "references", "summary", "summaries",
    "given document", "source document", "source text",
}

STOPWORDS = {
    "a", "an", "the", "this", "that", "these", "those", "it", "its", "they", "them", "their",
    "we", "our", "us", "you", "your", "he", "she", "his", "her", "which", "who", "whom", "whose",
    "what", "where", "when", "why", "how", "and", "or", "but", "nor", "so", "yet", "for", "of",
    "in", "on", "at", "to", "from", "by", "with", "about", "as", "into", "like", "through",
    "after", "over", "between", "out", "against", "during", "without", "before", "under",
    "around", "among", "via", "per", "upon", "within", "across", "is", "are", "was", "were",
    "be", "been", "being", "am", "has", "have", "had", "having", "do", "does", "did", "doing",
    "can", "could", "will", "would", "shall", "should", "may", "might", "must", "also", "such",
    "more", "most", "other", "some", "any", "each", "every", "all", "both", "few", "many",
    "much", "several", "than", "then", "there", "here", "very", "only", "just", "even", "well",
    "still", "however", "therefore", "thus", "hence", "furthermore", "moreover", "although",
    "though", "while", "whereas", "if",
}

TRAILING_FRAGMENT_WORDS = STOPWORDS | {
    "aware", "based", "driven", "oriented", "guided", "level", "specific", "related",
    "dependent", "free", "like", "wise", "pre", "non", "sub", "multi", "inter", "cross",
}

STANDALONE_ADJECTIVES_OR_FRAGMENTS = {
    "aware", "molecular", "neural", "deep", "pre", "training", "rank", "time", "ten", "one",
    "two", "three", "four", "five", "high", "low", "large", "small", "new", "novel", "existing",
    "previous", "effective", "efficient", "robust", "better", "best", "linear", "nonlinear",
    "local", "global", "general", "specific", "typical", "standard", "various", "multiple",
    "different", "similar", "main", "major", "minor", "key", "core", "first", "second", "third",
    "last", "final", "recent", "current", "proposed", "original", "raw", "full", "partial",
}

REPORTING_OR_ACTION_VERBS = {
    "propose", "proposes", "proposed", "introduce", "introduces", "introduced", "present",
    "presents", "presented", "demonstrate", "demonstrates", "demonstrated", "show", "shows",
    "showed", "shown", "evaluate", "evaluates", "evaluated", "achieve", "achieves", "achieved",
    "outperform", "outperforms", "outperformed", "use", "uses", "used", "using", "apply",
    "applies", "applied", "train", "trains", "trained", "test", "tests", "tested", "compare",
    "compares", "compared", "analyze", "analyzes", "analyzed", "improve", "improves", "improved",
    "reduce", "reduces", "reduced", "reducing", "increase", "increases", "increased", "increasing",
    "enable", "enables", "enabled", "enabling", "based", "obtain", "obtains", "obtained",
    "report", "reports", "reported", "find", "found", "observe", "observes", "observed",
    "require", "requires", "required", "provide", "provides", "provided", "providing",
    "replace", "replaces", "replaced", "replacing", "elevate", "elevates", "elevated", "elevating",
    "lower", "lowers", "lowered", "lowering", "carry", "carries", "carried", "carrying",
    "mitigate", "mitigates", "mitigated", "mitigating", "enhance", "enhances", "enhanced", "enhancing",
    "support", "supports", "supported", "supporting", "maintain", "maintains", "maintained",
    "create", "creates", "created", "creating", "cause", "causes", "caused", "causing",
    "drive", "drives", "driven", "driving", "affect", "affects", "affected", "affecting",
    "absorb", "absorbs", "absorbed", "absorbing", "retain", "retains", "retained", "retaining",
    "cool", "cools", "cooled", "shade", "shades", "shaded", "water", "waters", "watering",
}

VAGUE_GENERIC_NOUNS = {
    "approach", "approaches", "method", "methods", "model", "models", "system", "systems",
    "paper", "work", "works", "study", "studies", "task", "tasks", "result", "results",
    "problem", "problems", "framework", "architecture", "technique", "techniques", "algorithm",
    "algorithms", "dataset", "datasets", "corpus", "corpora", "benchmark", "benchmarks",
    "experiment", "experiments", "evaluation", "metric", "metrics", "data", "set", "part",
    "section", "figure", "table", "value", "values", "number", "numbers", "case", "cases",
}

METRIC_KEYWORDS = {
    "f1", "f-1", "accuracy", "acc", "precision", "recall", "rouge", "rouge-1", "rouge-2",
    "rouge-l", "bleu", "meteor", "bertscore", "auc", "auroc", "roc", "rmse", "mae", "mse",
    "mape", "r2", "perplexity", "ppl", "loss", "score", "scores", "rate", "latency",
    "throughput", "speedup", "error", "mrr", "map", "ndcg", "iou", "miou", "exact match",
    "em", "macro-f1", "micro-f1", "top-1", "top-5", "wer", "cer", "pearson", "spearman",
}


def _snap_to_word_boundaries(sentence: str, start: int, end: int) -> Tuple[int, int]:
    """Expand subword-aligned char offsets to enclosing word/compound boundaries."""
    n = len(sentence)
    s = max(0, min(start, n))
    e = max(s, min(end, n))
    while s > 0 and (sentence[s - 1].isalnum() or sentence[s - 1] in "-_@"):
        s -= 1
    while e < n and (sentence[e].isalnum() or sentence[e] in "-_@"):
        e += 1
    return s, e


def _normalize_compound_term(text: str) -> str:
    """Reconstruct common split scientific metrics and compound terms."""
    t = re.sub(r"\s+", " ", text).strip()
    t = re.sub(r"\bhits\s*[-@]\s*at\s*[-@]\s*(ten|10)\b", "hits@10", t, flags=re.IGNORECASE)
    t = re.sub(r"\bhits\s*@\s*(\d+)\b", r"hits@\1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmacro\s*-\s*f\b", "macro-F1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bmicro\s*-\s*f\b", "micro-F1", t, flags=re.IGNORECASE)
    t = re.sub(r"\bpre\s*-\s*training\b", "pretraining", t, flags=re.IGNORECASE)
    return t


def _expand_single_word_modifier(sentence: str, s: int, e: int) -> Tuple[int, int]:
    """Contextually expand an orphaned single lowercase noun to include its preceding noun/adjective modifier."""
    sub = sentence[s:e].strip()
    if " " in sub or "-" in sub or not sub.islower() or sub in STANDALONE_ADJECTIVES_OR_FRAGMENTS:
        return s, e
    # Look immediately before s for a single preceding modifier word (e.g. "algal mats", "sea-level rise", "coral cover")
    prefix = sentence[:s]
    m = re.search(r"([A-Za-z][A-Za-z\-]{1,}[A-Za-z])\s+$", prefix)
    if not m:
        return s, e
    prev_word = m.group(1)
    prev_low = prev_word.lower()
    if prev_low in STOPWORDS or prev_low in REPORTING_OR_ACTION_VERBS:
        return s, e
    # Do not expand across sentence/clause boundaries
    if "." in prefix[m.start() :] or "," in prefix[m.start() :]:
        return s, e
    return m.start(1), e


def _is_infinitive_or_verb_context(sentence: str, s: int, sub: str) -> bool:
    """Reject single lowercase words functioning as infinitive verbs ('to rise', 'to cover')."""
    if " " in sub or not sub.islower():
        return False
    prefix = sentence[:s].rstrip()
    return bool(re.search(r"\bto$", prefix, re.IGNORECASE))


def _is_relation_type_compatible(rtype: str, subj_type: str, obj_type: str) -> bool:
    """Enforce semantic type compatibility on SciERC relation predictions."""
    if rtype == "EVALUATED-WITH":
        return subj_type in {"Method", "Task", "OtherScientificTerm"} and obj_type in {"Material", "Metric"}
    if rtype == "USED-FOR":
        return subj_type in {"Method", "Material", "OtherScientificTerm"} and obj_type in {"Task", "Method"}
    if rtype == "COMPARE":
        return subj_type == obj_type and subj_type in {"Method", "Material", "Metric"}
    if rtype in {"FEATURE-OF", "PART-OF"}:
        return subj_type != "Metric" and obj_type != "Metric"
    return True


def _clean_and_validate_span(
    sentence: str, start: int, end: int, entity_type: str
) -> Optional[Tuple[str, int, int, str]]:
    """
    Normalize entity span and enforce semantic type alignment.
    Returns (cleaned_text, start_char, end_char, aligned_entity_type) or None if rejected.
    """
    s, e = _snap_to_word_boundaries(sentence, start, end)
    raw = sentence[s:e]

    # Reject dangling-hyphen prefix/suffix fragments (e.g., "degree-", "-at-") before trimming
    if raw.strip().startswith("-") or raw.strip().endswith("-"):
        return None

    # Contextually expand orphaned single lowercase words to their preceding modifier ("algal mats", "coral cover")
    s, e = _expand_single_word_modifier(sentence, s, e)
    raw = sentence[s:e]

    # Trim outer punctuation/whitespace while adjusting offsets
    left_trim = len(raw) - len(raw.lstrip(" \t.,;:!?\"'()[]{}"))
    right_trim = len(raw) - len(raw.rstrip(" \t.,;:!?\"'()[]{}"))
    s += left_trim
    e -= right_trim
    if e <= s:
        return None

    # Strip leading determiners ("the SciBERT" -> "SciBERT")
    sub = sentence[s:e]
    if _is_infinitive_or_verb_context(sentence, s, sub):
        return None
    det_match = re.match(r"^(?:the|a|an|this|that|these|those|our|its)\s+(.+)$", sub, re.IGNORECASE)
    if det_match:
        s += len(sub) - len(det_match.group(1))
        sub = det_match.group(1)

    text = _normalize_compound_term(sub)
    if len(text) < 2 or len(text) > 85:
        return None

    words = text.split()
    if len(words) > 6:
        return None

    lower = text.lower()
    lower_words = [w.lower().strip(".,;:!?\"'()[]{}-") for w in words]

    # Reject dangling hyphens or pure numbers/punctuation
    if text.startswith("-") or text.endswith("-"):
        return None
    if re.fullmatch(r"[\d.,%+\-*/=<>()\[\]]+", text):
        return None

    # Reject structural document terminology (context-aware: reject standalone or plural structural nouns)
    if lower in STRUCTURAL_NOISE_TERMS:
        return None
    if len(words) == 2 and lower_words[-1] in {"section", "sections", "document", "documents", "paper", "papers"} and lower_words[0] in {"body", "input", "given", "source", "this", "the", "main"}:
        return None

    # Reject stopwords, reporting/action verbs, standalone adjectives/fragments, or incomplete trailing words
    if lower in STOPWORDS or lower in REPORTING_OR_ACTION_VERBS or lower in STANDALONE_ADJECTIVES_OR_FRAGMENTS:
        return None
    if lower_words[0] in STOPWORDS or lower_words[-1] in STOPWORDS:
        return None
    if lower_words[-1] in {"and", "or", "over", "with", "for", "of", "in", "on", "to", "from", "by"}:
        return None
    if len(words) == 1 and (len(text) <= 2 and not text.isupper()):
        return None
    # Reject standalone lowercase adjectives (-able/-ible/-ive/-ing) that are not complete noun concepts
    if len(words) == 1 and text.islower() and re.search(r"(?:able|ible|ive|ing)$", lower):
        return None
    # Reject spans starting with an action/reporting verb or present participle ("replaces permeable", "elevating afternoon", "carry oils")
    if lower_words[0] in REPORTING_OR_ACTION_VERBS:
        return None
    if len(words) >= 2 and lower_words[0].endswith("ing") and not any(
        kw in lower for kw in ("learning", "mining", "modeling", "modelling", "processing", "computing", "reasoning", "training", "greening")
    ):
        return None
    # Reject spans ending in a known adjective modifier ("replaces permeable", "lowering radiant")
    if lower_words[-1] in {"permeable", "radiant", "native", "elevating", "lowering", "afternoon"}:
        return None
    if sum(1 for w in lower_words if w in STOPWORDS) > len(lower_words) / 2:
        return None

    # Reject finite clause fragments
    if re.search(r"\b(?:is|are|was|were|be|been|being|that|which|who|where)\b", lower):
        return None

    # Semantic type alignment
    if entity_type == "Generic":
        if lower in VAGUE_GENERIC_NOUNS or len(words) == 1:
            return None
        entity_type = "OtherScientificTerm"

    if entity_type == "Metric":
        has_metric_kw = any(kw in lower for kw in METRIC_KEYWORDS) or text.endswith("%") or "hits@" in lower
        if not has_metric_kw:
            return None

    if entity_type == "Material":
        if lower in VAGUE_GENERIC_NOUNS:
            return None

    if entity_type in {"Method", "Task"} and len(words) == 1 and lower in VAGUE_GENERIC_NOUNS:
        return None

    return text, s, e, entity_type


class EntityRelationPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.registry = get_model_registry()
        self.device = self.registry.device
        self._ner_tokenizer = None
        self._ner_model = None
        self._rel_tokenizer = None
        self._rel_model: Optional[SciBertRelationClassifier] = None
        self._mode: Optional[str] = None

    def _load(self) -> str:
        status = self.registry.resolve_model_status("entity_relation")
        if status == "unavailable":
            raise RuntimeError(
                "Entity/Relation extraction model is unavailable and fallback is disabled."
            )
        if self._ner_model is not None and self._rel_model is not None and self._mode == status:
            return status

        self.unload()
        if status == "fine_tuned":
            ft_root = self.registry.fine_tuned_dir("entity_relation")
            ner_dir = ft_root / "ner"
            rel_dir = ft_root / "relation"
            logger.info("Loading fine-tuned SciERC NER & Relation models from %s", ft_root)

            self._ner_tokenizer = AutoTokenizer.from_pretrained(str(ner_dir))
            self._ner_model = AutoModelForTokenClassification.from_pretrained(str(ner_dir))

            self._rel_tokenizer = AutoTokenizer.from_pretrained(str(rel_dir))
            ckpt = torch.load(rel_dir / "relation_model.pt", map_location="cpu", weights_only=False)
            self._rel_model = SciBertRelationClassifier(
                pretrained_model_name_or_path=str(rel_dir),
                num_labels=ckpt["num_labels"],
                vocab_size=ckpt["vocab_size"],
                e1_token_id=ckpt["e1_token_id"],
                e2_token_id=ckpt["e2_token_id"],
                load_encoder_weights=False,
            )
            self._rel_model.load_state_dict(ckpt["state_dict"])
        else:
            base = self.settings.NER_BASE_MODEL
            logger.info(
                "Loading base pretrained SciBERT (%s) for NER & Relation Extraction in pretrained_dev mode",
                base,
            )
            self._ner_tokenizer = AutoTokenizer.from_pretrained(base)
            self._ner_model = AutoModelForTokenClassification.from_pretrained(
                base,
                num_labels=len(NER_LABELS),
                id2label=NER_ID2LABEL,
                label2id=NER_LABEL2ID,
                use_safetensors=False,
            )
            self._rel_tokenizer = AutoTokenizer.from_pretrained(base)
            self._rel_tokenizer.add_special_tokens({"additional_special_tokens": ENTITY_MARKER_TOKENS})
            e1_id = self._rel_tokenizer.convert_tokens_to_ids("[E1]")
            e2_id = self._rel_tokenizer.convert_tokens_to_ids("[E2]")
            self._rel_model = SciBertRelationClassifier(
                pretrained_model_name_or_path=base,
                num_labels=len(SCIERC_RELATION_LABELS),
                vocab_size=len(self._rel_tokenizer),
                e1_token_id=e1_id,
                e2_token_id=e2_id,
            )

        self._ner_model.to(self.device)
        self._ner_model.eval()
        self._rel_model.to(self.device)
        self._rel_model.eval()
        self._mode = status
        self.registry.set_loaded("entity_relation", True)
        return status

    def unload(self) -> None:
        for attr in ("_ner_model", "_ner_tokenizer", "_rel_model", "_rel_tokenizer"):
            obj = getattr(self, attr, None)
            if obj is not None:
                del obj
                setattr(self, attr, None)
        self._mode = None
        self.registry.set_loaded("entity_relation", False)
        gc.collect()

    def _decode_ner_spans(
        self, sentence: str, logits: torch.Tensor, offsets: List[Tuple[int, int]]
    ) -> List[Dict[str, Any]]:
        probs = F.softmax(logits, dim=-1)
        pred_ids = torch.argmax(probs, dim=-1).tolist()
        id2label = self._ner_model.config.id2label  # type: ignore

        spans: List[Dict[str, Any]] = []
        current: Optional[Dict[str, Any]] = None

        for idx, (pred_id, (s_off, e_off)) in enumerate(zip(pred_ids, offsets)):
            if s_off == 0 and e_off == 0:
                continue
            tag = id2label[int(pred_id)]
            conf = float(probs[idx, int(pred_id)].item())

            if tag == "O":
                if current is not None:
                    spans.append(current)
                    current = None
                continue

            prefix, etype = tag.split("-", 1)
            if prefix == "B" or (current is not None and current["entity_type"] != etype):
                if current is not None:
                    spans.append(current)
                current = {
                    "entity_type": etype,
                    "start_char": int(s_off),
                    "end_char": int(e_off),
                    "scores": [conf],
                }
            elif prefix == "I":
                if current is None:
                    current = {
                        "entity_type": etype,
                        "start_char": int(s_off),
                        "end_char": int(e_off),
                        "scores": [conf],
                    }
                else:
                    current["end_char"] = int(e_off)
                    current["scores"].append(conf)

        if current is not None:
            spans.append(current)

        # Merge adjacent spans separated only by space/hyphen/at-sign (e.g., "mean reciprocal" + "rank", "hits" + "-at-" + "ten")
        merged_spans: List[Dict[str, Any]] = []
        for sp in spans:
            if merged_spans:
                prev = merged_spans[-1]
                gap = sentence[prev["end_char"] : sp["start_char"]]
                if (
                    0 <= len(gap) <= 4
                    and re.fullmatch(r"[\s\-@/]*", gap)
                    and (prev["entity_type"] == sp["entity_type"] or gap.strip() in {"-", "@"})
                ):
                    prev["end_char"] = sp["end_char"]
                    prev["scores"].extend(sp["scores"])
                    continue
            merged_spans.append(sp)

        cleaned_spans: List[Dict[str, Any]] = []
        seen_ranges: List[Tuple[int, int]] = []
        for sp in merged_spans:
            validated = _clean_and_validate_span(
                sentence, sp["start_char"], sp["end_char"], sp["entity_type"]
            )
            if validated is None:
                continue
            text, s_char, e_char, aligned_type = validated
            # Deduplicate overlapping spans within the same sentence
            if any(not (e_char <= rs or re_ <= s_char) for rs, re_ in seen_ranges):
                continue
            avg_conf = round(sum(sp["scores"]) / len(sp["scores"]), 4)
            min_req = NER_TYPE_THRESHOLDS.get(aligned_type, 0.45)
            if avg_conf < min_req:
                continue
            seen_ranges.append((s_char, e_char))
            cleaned_spans.append(
                {
                    "entity_text": text,
                    "entity_type": aligned_type,
                    "start_char": s_char,
                    "end_char": e_char,
                    "confidence": avg_conf,
                }
            )
        return cleaned_spans

    def _mark_entity_pair(
        self, sentence: str, e1: Dict[str, Any], e2: Dict[str, Any]
    ) -> str:
        s1, end1 = e1["start_char"], e1["end_char"]
        s2, end2 = e2["start_char"], e2["end_char"]

        if s1 < s2:
            return (
                sentence[:s1]
                + f"[E1] {sentence[s1:end1]} [/E1]"
                + sentence[end1:s2]
                + f"[E2] {sentence[s2:end2]} [/E2]"
                + sentence[end2:]
            )
        return (
            sentence[:s2]
            + f"[E2] {sentence[s2:end2]} [/E2]"
            + sentence[end2:s1]
            + f"[E1] {sentence[s1:end1]} [/E1]"
            + sentence[end1:]
        )

    def extract_from_sentences(
        self, sentence_items: List[Dict[str, Any]]
    ) -> Dict[str, Any]:
        t0 = time.perf_counter()
        status = self._load()
        assert (
            self._ner_tokenizer is not None
            and self._ner_model is not None
            and self._rel_tokenizer is not None
            and self._rel_model is not None
        )

        all_entities: List[Dict[str, Any]] = []
        all_relations: List[Dict[str, Any]] = []
        ent_counter = 0

        for item in sentence_items[:MAX_SENTENCES_PER_PAPER]:
            sentence = item["sentence"]
            enc = self._ner_tokenizer(
                sentence,
                return_offsets_mapping=True,
                truncation=True,
                max_length=256,
                return_tensors="pt",
            )
            offsets = enc.pop("offset_mapping")[0].tolist()
            enc_device = {k: v.to(self.device) for k, v in enc.items()}

            with torch.no_grad():
                logits = self._ner_model(**enc_device).logits[0].cpu()

            spans = self._decode_ner_spans(sentence, logits, offsets)
            sent_entities: List[Dict[str, Any]] = []
            for sp in spans:
                ent_counter += 1
                ent_record = {
                    "temp_id": f"ent_{ent_counter}",
                    "section_id": item.get("section_id"),
                    "entity_text": sp["entity_text"],
                    "entity_type": sp["entity_type"],
                    "start_char": sp["start_char"],
                    "end_char": sp["end_char"],
                    "page_number": item.get("page_number"),
                    "source_sentence": sentence,
                    "confidence": sp["confidence"],
                }
                all_entities.append(ent_record)
                sent_entities.append(ent_record)

            if len(sent_entities) >= 2:
                candidates = sent_entities[:MAX_ENTITIES_PER_SENTENCE_FOR_RE]
                marked_texts: List[str] = []
                pair_refs: List[Tuple[Dict[str, Any], Dict[str, Any]]] = []
                for i in range(len(candidates)):
                    for j in range(len(candidates)):
                        if i == j:
                            continue
                        e1, e2 = candidates[i], candidates[j]
                        if not (e1["end_char"] <= e2["start_char"] or e2["end_char"] <= e1["start_char"]):
                            continue
                        marked_texts.append(self._mark_entity_pair(sentence, e1, e2))
                        pair_refs.append((e1, e2))

                if marked_texts:
                    rel_enc = self._rel_tokenizer(
                        marked_texts,
                        padding=True,
                        truncation=True,
                        max_length=256,
                        return_tensors="pt",
                    ).to(self.device)
                    with torch.no_grad():
                        rel_out = self._rel_model(
                            input_ids=rel_enc["input_ids"],
                            attention_mask=rel_enc["attention_mask"],
                        )
                        rel_probs = F.softmax(rel_out["logits"], dim=-1).cpu()

                    sent_rels: List[Dict[str, Any]] = []
                    for idx_p, (e1, e2) in enumerate(pair_refs):
                        p_vec = rel_probs[idx_p]
                        no_rel_prob = float(p_vec[0].item())
                        best_id = int(torch.argmax(p_vec).item())
                        best_label = REL_ID2LABEL[best_id]
                        best_conf = float(p_vec[best_id].item())
                        margin = best_conf - no_rel_prob
                        if best_label == "NO-RELATION" or margin < 0.22:
                            continue
                        if not _is_relation_type_compatible(best_label, e1["entity_type"], e2["entity_type"]):
                            continue
                        if best_label == "CONJUNCTION":
                            if not (e1["entity_type"] in {"Method", "Task", "Material"} and e2["entity_type"] in {"Method", "Task", "Material"}):
                                continue
                            req_thresh = CONJUNCTION_THRESHOLD
                        elif best_label in {"PART-OF", "HYPONYM-OF"}:
                            req_thresh = BROAD_RELATION_THRESHOLD
                        else:
                            req_thresh = RELATION_CONFIDENCE_THRESHOLD
                        if best_conf >= req_thresh:
                            sent_rels.append(
                                {
                                    "subject_temp_id": e1["temp_id"],
                                    "subject_text": e1["entity_text"],
                                    "subject_type": e1["entity_type"],
                                    "relation_type": best_label,
                                    "object_temp_id": e2["temp_id"],
                                    "object_text": e2["entity_text"],
                                    "object_type": e2["entity_type"],
                                    "source_sentence": sentence,
                                    "page_number": item.get("page_number"),
                                    "confidence": round(best_conf, 4),
                                    "_priority": (0 if best_label == "CONJUNCTION" else 1, best_conf),
                                }
                            )
                    # Keep top high-signal relations per sentence and cap CONJUNCTION flooding
                    sent_rels.sort(key=lambda r: r["_priority"], reverse=True)
                    sent_conj_used = 0
                    for r in sent_rels:
                        if len([x for x in all_relations if x["source_sentence"] == sentence]) >= MAX_RELATIONS_PER_SENTENCE:
                            break
                        if r["relation_type"] == "CONJUNCTION":
                            if sent_conj_used >= 1 or sum(1 for x in all_relations if x["relation_type"] == "CONJUNCTION") >= MAX_CONJUNCTIONS_PER_PAPER:
                                continue
                            sent_conj_used += 1
                        r.pop("_priority", None)
                        all_relations.append(r)

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.settings.LOW_MEMORY_MODE:
            self.unload()

        return {
            "model_status": status,
            "entities": all_entities,
            "relations": all_relations,
            "inference_time_ms": elapsed_ms,
        }

    def extract_from_document(
        self, extracted: ExtractedDocument, section_rows: List[Any]
    ) -> Dict[str, Any]:
        priority_order = {
            "abstract": 0,
            "introduction": 1,
            "methodology": 2,
            "experiments": 3,
            "results": 4,
            "discussion": 5,
            "conclusion": 6,
            "other": 7,
            "body": 8,
            "front_matter": 9,
        }
        sorted_sections = sorted(
            [s for s in section_rows if s.section_type != "references"],
            key=lambda s: (priority_order.get(s.section_type, 8), s.order_index),
        )

        sentence_items: List[Dict[str, Any]] = []
        content_sections = [s for s in sorted_sections if s.section_type != "front_matter"]
        target_sections = content_sections if content_sections else sorted_sections
        for sec in target_sections:
            spans = split_sentences_with_offsets(sec.content, page_number=sec.start_page)
            for sp in spans:
                if len(sp.text.split()) < 5 or sp.text.strip().endswith(":"):
                    continue
                sentence_items.append(
                    {
                        "sentence": sp.text,
                        "section_id": sec.id,
                        "page_number": sp.page_number or sec.start_page or 1,
                    }
                )
        return self.extract_from_sentences(sentence_items)


_er_pipeline: Optional[EntityRelationPipeline] = None


def get_entity_relation_pipeline() -> EntityRelationPipeline:
    global _er_pipeline
    if _er_pipeline is None:
        _er_pipeline = EntityRelationPipeline()
    return _er_pipeline
