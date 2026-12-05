"""Model 3: Section-Aware Scientific Paper Summarization Pipeline (T5-Small)."""

import gc
import re
import time
from typing import Any, Dict, List, Optional, Tuple

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from app.core.config import get_settings
from app.core.logging import get_logger
from app.services.document_processor import DetectedSection, ExtractedDocument
from app.services.model_registry import get_model_registry
from app.utils.text_utils import split_sentences_with_offsets

logger = get_logger(__name__)

MAX_CHUNKS_TO_SUMMARIZE = 6

ACRONYM_MAP = {
    "nlp": "NLP",
    "bert": "BERT",
    "scibert": "SciBERT",
    "scierc": "SciERC",
    "scitldr": "SciTLDR",
    "t5": "T5",
    "llm": "LLM",
    "llms": "LLMs",
    "rouge": "ROUGE",
    "bleu": "BLEU",
    "ner": "NER",
    "f1": "F1",
    "api": "API",
    "pdf": "PDF",
    "gpu": "GPU",
    "cpu": "CPU",
    "gnn": "GNN",
    "cnn": "CNN",
    "rnn": "RNN",
    "lstm": "LSTM",
    "rag": "RAG",
    "kg": "KG",
}


def _clean_summary_text(text: str) -> str:
    """Normalize punctuation, capitalization, acronyms, and trim incomplete trailing fragments."""
    if not text:
        return ""
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = re.sub(r"\s+([.,;:!?])", r"\1", cleaned)
    cleaned = re.sub(r"([.,;:!?])([A-Za-z])", r"\1 \2", cleaned)

    # Trim dangling incomplete trailing clause if no terminal punctuation
    if cleaned and cleaned[-1] not in ".!?":
        last_end = max(cleaned.rfind("."), cleaned.rfind("!"), cleaned.rfind("?"))
        if last_end >= 35:
            cleaned = cleaned[: last_end + 1]
        else:
            cleaned = re.sub(r"[,;:\-\s]+$", "", cleaned) + "."

    # Restore scientific acronyms
    def _replace_acronym(match: re.Match) -> str:
        word = match.group(0)
        return ACRONYM_MAP.get(word.lower(), word)

    cleaned = re.sub(r"\b[A-Za-z0-9]{2,8}\b", _replace_acronym, cleaned)

    # Capitalize start of each sentence
    sentences = re.split(r"(?<=[.!?])\s+", cleaned)
    normalized_sents: List[str] = []
    seen = set()
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        s = s[0].upper() + s[1:]
        norm_key = re.sub(r"[^a-z0-9 ]", "", s.lower())
        if norm_key not in seen:
            seen.add(norm_key)
            normalized_sents.append(s)
    return " ".join(normalized_sents)


def _jaccard_similarity(a: str, b: str) -> float:
    toks_a = set(re.findall(r"[a-z0-9]+", a.lower()))
    toks_b = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not toks_a or not toks_b:
        return 0.0
    return len(toks_a & toks_b) / len(toks_a | toks_b)


def _is_sentence_duplicate(candidate: str, reference_texts: List[str], threshold: float = 0.55) -> bool:
    """Compare candidate against every individual sentence in reference_texts."""
    for ref in reference_texts:
        if not ref:
            continue
        if _jaccard_similarity(candidate, ref) >= threshold:
            return True
        for sent in re.split(r"(?<=[.!?])\s+", ref):
            if sent.strip() and _jaccard_similarity(candidate, sent.strip()) >= threshold:
                return True
    return False


DEGENERATE_BOILERPLATE_PATTERNS = (
    r"the input document is a synthesis",
    r"synthesis of the input documents",
    r"this paper is a summary of",
    r"the document discusses the input",
    r"the given document",
    r"in this input document",
    r"^summarize\s*:",
)

SUMMARY_STOPWORDS = {
    "a", "an", "the", "is", "are", "was", "were", "be", "been", "being", "of", "in",
    "to", "for", "with", "on", "at", "by", "from", "and", "or", "that", "this", "it",
    "as", "we", "our", "their", "which", "using", "based", "paper", "study", "work",
}


def _is_degenerate_summary(summary: str, source_text: str) -> bool:
    """Detect empty, tautological, repetitive, or ungrounded generated summaries."""
    if not summary or len(summary.strip()) < 20:
        return True
    words = summary.strip().split()
    if len(words) < 5:
        return True
    low = summary.lower()
    if any(re.search(pat, low) for pat in DEGENERATE_BOILERPLATE_PATTERNS):
        return True

    # 3-gram repetition check
    tokens = re.findall(r"[a-z0-9]+", low)
    if len(tokens) >= 9:
        trigrams = [tuple(tokens[i : i + 3]) for i in range(len(tokens) - 2)]
        unique_ratio = len(set(trigrams)) / max(1, len(trigrams))
        if unique_ratio < 0.58:
            return True

    # Grounding check against source text
    src_tokens = set(re.findall(r"[a-z0-9]+", source_text.lower())) - SUMMARY_STOPWORDS
    sum_tokens = set(tokens) - SUMMARY_STOPWORDS
    if len(src_tokens) >= 12 and len(sum_tokens) >= 4:
        overlap = len(src_tokens & sum_tokens) / max(1, len(sum_tokens))
        if overlap < 0.16:
            return True

    return False


def _extractive_fallback(source_text: str, max_sentences: int = 2) -> str:
    """Select clean, non-tautological extractive sentences when generation fails validation."""
    sents = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", source_text).strip())
        if len(s.strip().split()) >= 7
    ]
    if not sents:
        return ""
    return _clean_summary_text(" ".join(sents[:max_sentences]))


class SummarizationPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.registry = get_model_registry()
        self.device = self.registry.device
        self._tokenizer = None
        self._model = None
        self._mode: Optional[str] = None

    def _load(self) -> str:
        status = self.registry.resolve_model_status("summarization")
        if status == "unavailable":
            raise RuntimeError(
                "Summarization model is unavailable and fallback is disabled."
            )
        if self._model is not None and self._mode == status:
            return status

        self.unload()
        if status == "fine_tuned":
            ckpt_dir = self.registry.fine_tuned_dir("summarization")
            logger.info("Loading fine-tuned T5 summarizer from %s", ckpt_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
            self._model = AutoModelForSeq2SeqLM.from_pretrained(str(ckpt_dir))
        else:
            base = self.settings.SUMMARIZER_BASE_MODEL
            logger.info("Loading pretrained %s in pretrained_dev mode", base)
            self._tokenizer = AutoTokenizer.from_pretrained(base)
            self._model = AutoModelForSeq2SeqLM.from_pretrained(base)

        self._model.to(self.device)
        self._model.eval()
        self._mode = status
        self.registry.set_loaded("summarization", True)
        return status

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._mode = None
        self.registry.set_loaded("summarization", False)
        gc.collect()

    def _chunk_section_by_tokens(
        self, section: DetectedSection, max_tokens: int = 420, stride: int = 40
    ) -> List[str]:
        assert self._tokenizer is not None
        token_ids = self._tokenizer.encode(section.content, add_special_tokens=False)
        if not token_ids:
            return []
        if len(token_ids) <= max_tokens:
            return [section.content]
        chunks: List[str] = []
        step = max(64, max_tokens - stride)
        for start in range(0, len(token_ids), step):
            window = token_ids[start : start + max_tokens]
            chunks.append(self._tokenizer.decode(window, skip_special_tokens=True))
            if start + max_tokens >= len(token_ids):
                break
        return chunks

    def _generate_summary(
        self,
        input_text: str,
        max_new_tokens: int = 110,
        min_length: int = 24,
        summary_type: str = "section",
    ) -> Tuple[str, str]:
        """Generate a validated summary and return (summary_text, provenance_label)."""
        assert self._tokenizer is not None and self._model is not None
        model_type = getattr(self._model.config, "model_type", "t5")
        is_led = model_type == "led"
        prompt = input_text.strip() if is_led else f"summarize: {input_text.strip()}"
        max_in_len = 4096 if is_led else min(1024, getattr(self._tokenizer, "model_max_length", 512))
        enc = self._tokenizer(
            prompt,
            max_length=max_in_len,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)

        preset_params = {
            "short": {"num_beams": 4, "repetition_penalty": 1.25, "length_penalty": 1.0},
            "detailed": {"num_beams": 4, "repetition_penalty": 1.25, "length_penalty": 1.15},
            "section": {"num_beams": 3, "repetition_penalty": 1.2, "length_penalty": 1.1},
            "structured": {"num_beams": 3, "repetition_penalty": 1.25, "length_penalty": 1.05},
        }.get(summary_type, {"num_beams": 3, "repetition_penalty": 1.2, "length_penalty": 1.1})

        def _run_gen(rep_penalty: float, beams: int) -> str:
            gen_kwargs: Dict[str, Any] = {
                "max_new_tokens": max_new_tokens,
                "min_length": min(min_length, max(8, len(input_text.split()) // 2)),
                "num_beams": beams,
                "no_repeat_ngram_size": 3,
                "repetition_penalty": rep_penalty,
                "length_penalty": preset_params["length_penalty"],
                "early_stopping": True,
            }
            if is_led:
                global_attn = torch.zeros_like(enc["input_ids"])
                global_attn[:, 0] = 1
                gen_kwargs["global_attention_mask"] = global_attn
            with torch.no_grad():
                out_ids = self._model.generate(**enc, **gen_kwargs)
            return _clean_summary_text(
                self._tokenizer.decode(out_ids[0], skip_special_tokens=True).strip()
            )

        cand = _run_gen(preset_params["repetition_penalty"], preset_params["num_beams"])
        if _is_degenerate_summary(cand, input_text):
            # Controlled single retry with stronger repetition penalty
            cand_retry = _run_gen(1.48, 4)
            if not _is_degenerate_summary(cand_retry, input_text):
                return cand_retry, "Paraphrased from Source"
            fallback = _extractive_fallback(input_text, max_sentences=2 if summary_type == "detailed" else 1)
            if fallback:
                return fallback, "Directly Extracted"
            return "Summary unavailable for this excerpt.", "Not Supported / Unavailable"
        return cand, "Paraphrased from Source"

    def _extract_source_grounded_items(
        self,
        sections: List[DetectedSection],
        keywords: Tuple[str, ...],
        limit: int = 4,
        exclude_texts: Optional[List[str]] = None,
        reject_keywords: Tuple[str, ...] = (),
        base_confidence: float = 0.86,
    ) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        existing = list(exclude_texts or [])
        for sec in sections:
            if sec.section_type == "references":
                continue
            for sp in split_sentences_with_offsets(sec.content, page_number=sec.start_page):
                lower = sp.text.lower()
                if reject_keywords and any(rk in lower for rk in reject_keywords):
                    continue
                matched_cues = [kw for kw in keywords if kw in lower]
                if matched_cues:
                    cand = _clean_summary_text(sp.text)
                    if _is_sentence_duplicate(cand, existing, threshold=0.58):
                        continue
                    existing.append(cand)
                    conf = min(0.96, round(base_confidence + 0.04 * (len(matched_cues) - 1), 2))
                    items.append(
                        {
                            "text": cand,
                            "provenance": "Directly Extracted",
                            "source_sentence": sp.text,
                            "start_char": sp.start_char,
                            "end_char": sp.end_char,
                            "source_section": sec.section_name,
                            "page_number": sp.page_number or sec.start_page,
                            "evidence_confidence": conf,
                        }
                    )
                    if len(items) >= limit:
                        return items
        return items

    def summarize_document(self, extracted: ExtractedDocument) -> Dict[str, Any]:
        t0 = time.perf_counter()
        status = self._load()

        non_ref_sections = [
            s for s in extracted.sections if s.section_type not in {"references", "front_matter"}
        ]
        if not non_ref_sections:
            non_ref_sections = extracted.sections

        # 1. Abstract-first short TL;DR
        abstract_text = extracted.abstract or (
            non_ref_sections[0].content if non_ref_sections else extracted.full_text[:2000]
        )
        short_summary, short_prov = self._generate_summary(
            abstract_text, max_new_tokens=72, min_length=18, summary_type="short"
        )

        # 2. Section-aware & token-aware chunk summaries
        chunk_summaries: List[Dict[str, Any]] = []
        for sec in non_ref_sections:
            if len(chunk_summaries) >= MAX_CHUNKS_TO_SUMMARIZE:
                break
            chunks = self._chunk_section_by_tokens(sec, max_tokens=420)
            for idx, chunk_text in enumerate(chunks):
                if len(chunk_summaries) >= MAX_CHUNKS_TO_SUMMARIZE:
                    break
                if len(chunk_text.split()) < 25:
                    continue
                cs, cs_prov = self._generate_summary(
                    chunk_text, max_new_tokens=90, min_length=20, summary_type="section"
                )
                if cs:
                    chunk_summaries.append(
                        {
                            "section_name": sec.section_name,
                            "section_type": sec.section_type,
                            "chunk_index": idx,
                            "start_page": sec.start_page,
                            "end_page": sec.end_page,
                            "summary": cs,
                            "provenance": cs_prov,
                        }
                    )

        # 3. Synthesize final detailed summary from non-abstract body chunks when available
        body_chunks = [c for c in chunk_summaries if c["section_type"] != "abstract"] or chunk_summaries
        detailed_prov = "Paraphrased from Source"
        if body_chunks:
            combined_chunks = " ".join(c["summary"] for c in body_chunks)
            detailed_summary, detailed_prov = self._generate_summary(
                combined_chunks, max_new_tokens=165, min_length=40, summary_type="detailed"
            )
            det_sents = re.split(r"(?<=[.!?])\s+", detailed_summary)
            filtered_det = [
                s for s in det_sents
                if s.strip() and not _is_sentence_duplicate(s, [short_summary], threshold=0.62)
            ]
            if filtered_det:
                detailed_summary = " ".join(filtered_det)
            elif not detailed_summary or _jaccard_similarity(detailed_summary, short_summary) > 0.78:
                detailed_summary = _clean_summary_text(combined_chunks)
                detailed_prov = "Directly Extracted"
        else:
            detailed_summary = short_summary
            detailed_prov = short_prov

        # 4. Dedicated Key Contributions Extraction (never fabricate from random chunks)
        contrib_keywords = (
            "we propose",
            "we present",
            "we introduce",
            "this work develops",
            "this paper develops",
            "our approach",
            "we demonstrate",
            "experimental results show",
            "our contribution",
            "we design",
        )
        key_contributions = self._extract_source_grounded_items(
            non_ref_sections,
            contrib_keywords,
            limit=4,
            exclude_texts=[short_summary, detailed_summary],
            reject_keywords=("limitation", "limitations", "drawback", "threats to validity", "constrained by", "cannot generalize"),
            base_confidence=0.88,
        )

        # 5. Structured Research Problem, Proposed Methodology, Major Findings, Future Directions
        problem_sections = [
            s for s in non_ref_sections
            if s.section_type in {"problem_statement", "introduction", "related_work", "abstract"}
        ] or non_ref_sections
        problem_cues = (
            "struggle", "challenge", "problem", "gap", "bottleneck", "remains difficult",
            "existing systems", "prior work", "traditional", "to address this", "motivation",
        )
        research_problem = self._extract_source_grounded_items(
            problem_sections, problem_cues, limit=2, base_confidence=0.84
        )

        method_sections = [
            s for s in non_ref_sections
            if s.section_type in {"proposed_approach", "methodology"}
        ]
        method_cues = (
            "we propose", "we formulate", "architecture", "algorithm", "pipeline",
            "trained", "model", "framework", "dataset", "equation",
        )
        proposed_methodology = self._extract_source_grounded_items(
            method_sections or non_ref_sections, method_cues, limit=3, base_confidence=0.85
        )

        findings_sections = [
            s for s in non_ref_sections
            if s.section_type in {"experiments", "results", "conclusion"}
        ] or non_ref_sections
        findings_cues = (
            "results show", "we demonstrate", "outperforms", "achieves", "improves",
            "experimental results", "empirical", "we observe", "accuracy", "f1", "rouge",
        )
        major_findings = self._extract_source_grounded_items(
            findings_sections, findings_cues, limit=3, base_confidence=0.87
        )

        # 6. Strict Limitation Classification (separate Motivation/Problem Context from actual Proposed-Work Limitations)
        lim_sections = [
            s for s in non_ref_sections
            if s.section_type in {"limitations", "discussion", "conclusion"}
        ]
        # Only match explicit limitations of the proposed work / study constraints, rejecting generic problem/background cues
        lim_keywords = (
            "limitation",
            "limitations of our",
            "our approach is limited",
            "our method is limited",
            "drawback of our",
            "threats to validity",
            "scope of this study",
            "we acknowledge that",
            "cannot generalize",
            "did not evaluate",
            "constrained by",
        )
        motivation_reject_cues = (
            "existing systems",
            "prior work",
            "traditional",
            "automated literature intelligence systems often",
            "often struggle",
            "remain challenging",
        )
        limitations = self._extract_source_grounded_items(
            lim_sections,
            lim_keywords,
            limit=3,
            exclude_texts=[short_summary, detailed_summary] + [c["text"] for c in key_contributions],
            reject_keywords=motivation_reject_cues,
            base_confidence=0.86,
        )

        future_sections = [
            s for s in non_ref_sections
            if s.section_type in {"future_work", "conclusion", "discussion", "limitations"}
        ]
        future_cues = (
            "future work", "future research", "future direction", "in future",
            "we plan to", "promising avenue", "remains to be explored",
        )
        future_directions = self._extract_source_grounded_items(
            future_sections, future_cues, limit=2, base_confidence=0.85
        )

        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)
        if self.settings.LOW_MEMORY_MODE:
            self.unload()

        return {
            "model_name": (
                "t5-small-scientific-summarizer-ft"
                if status == "fine_tuned"
                else self.settings.SUMMARIZER_BASE_MODEL
            ),
            "model_version": "1.0.0" if status == "fine_tuned" else "0.1.0-pretrained-dev",
            "model_status": status,
            "short_summary": short_summary,
            "short_summary_provenance": short_prov,
            "detailed_summary": detailed_summary,
            "detailed_summary_provenance": detailed_prov,
            "key_contributions": key_contributions,
            "limitations": limitations,
            "research_problem": research_problem,
            "proposed_methodology": proposed_methodology,
            "major_findings": major_findings,
            "future_directions": future_directions,
            "chunk_summaries": chunk_summaries,
            "inference_time_ms": elapsed_ms,
        }


_sum_pipeline: Optional[SummarizationPipeline] = None


def get_summarization_pipeline() -> SummarizationPipeline:
    global _sum_pipeline
    if _sum_pipeline is None:
        _sum_pipeline = SummarizationPipeline()
    return _sum_pipeline
