"""Intelligent, context-aware academic research title generation and validation."""

import re
from typing import Any, List, Optional, Tuple

GENERIC_TITLE_PATTERNS = (
    r"^an?\s+analysis\s+of\s+(?:the\s+)?(?:given|this|input)\s+document$",
    r"^an?\s+study\s+of\s+",
    r"^research\s+on\s+scientific\s+methods$",
    r"^untitled\b",
    r"^scientific\s+(?:document|paper|text)$",
    r"^overview\s+of\s+(?:the\s+)?document$",
    r"^summary\s+of\s+",
)

ACRONYM_PRESERVE = {
    "nlp": "NLP",
    "ai": "AI",
    "ml": "ML",
    "dl": "DL",
    "llm": "LLM",
    "llms": "LLMs",
    "bert": "BERT",
    "scibert": "SciBERT",
    "scierc": "SciERC",
    "scirex": "SciREX",
    "t5": "T5",
    "led": "LED",
    "gnn": "GNN",
    "cnn": "CNN",
    "rnn": "RNN",
    "rag": "RAG",
    "kg": "KG",
    "ner": "NER",
    "pdf": "PDF",
    "doi": "DOI",
    "ece": "ECE",
    "iot": "IoT",
    "gpu": "GPU",
    "cpu": "CPU",
    "3d": "3D",
}

TITLE_STOPWORDS = {
    "a", "an", "and", "as", "at", "by", "for", "from", "in", "into", "of",
    "on", "or", "the", "to", "via", "with", "over", "under", "toward", "towards",
}


def _to_academic_title_case(raw: str) -> str:
    words = re.sub(r"\s+", " ", raw).strip(" .,:;-—\"'").split()
    if not words:
        return ""
    out: List[str] = []
    for idx, w in enumerate(words):
        low = w.lower()
        if low in ACRONYM_PRESERVE:
            out.append(ACRONYM_PRESERVE[low])
        elif w.isupper() and 2 <= len(w) <= 6:
            out.append(w)
        elif idx == 0 or idx == len(words) - 1 or low not in TITLE_STOPWORDS:
            if "-" in w:
                out.append("-".join(p.capitalize() if p.lower() not in ACRONYM_PRESERVE else ACRONYM_PRESERVE[p.lower()] for p in w.split("-")))
            else:
                out.append(w[0].upper() + w[1:].lower() if len(w) > 1 else w.upper())
        else:
            out.append(low)
    return " ".join(out)


def _jaccard_words(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9]+", a.lower()))
    tb = set(re.findall(r"[a-z0-9]+", b.lower()))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def is_valid_generated_title(candidate: str, source_text: str) -> bool:
    """Validate that a generated title is concise, non-generic, non-verbatim, and grammatical."""
    if not candidate or len(candidate.strip()) < 15:
        return False
    clean = re.sub(r"\s+", " ", candidate).strip(" .,:;\"'")
    words = clean.split()
    if not (5 <= len(words) <= 18):
        return False
    low = clean.lower()
    if any(re.match(pat, low) for pat in GENERIC_TITLE_PATTERNS):
        return False
    if low.startswith(("this paper", "in this", "we propose", "we present", "the paper", "this study")):
        return False
    # Reject near-verbatim copy of any sentence in the source document
    for sent in re.split(r"(?<=[.!?])\s+", source_text[:4000]):
        s_clean = sent.strip()
        if len(s_clean.split()) >= 6 and _jaccard_words(clean, s_clean) >= 0.82:
            return False
    return True


def _extract_thematic_phrases(context: str) -> Tuple[List[str], List[str]]:
    """Extract high-signal scientific noun phrases and domain/method cues for title synthesis."""
    # Domain/method patterns ordered by specificity
    method_cues: List[str] = []
    topic_cues: List[str] = []

    cue_patterns = [
        (r"\b(?:scibert|bert|t5|flan-t5|led|transformer|graph neural network|neural network|llm|language model|machine learning|deep learning|nlp)\b", method_cues),
        (r"\b(?:knowledge graph|entity extraction|relation extraction|domain classification|summarization|sentiment analysis|information extraction|question answering)\b", topic_cues),
        (r"\b(?:riparian buffer|denitrification|soil saturation|hydrology|urban heat island|rainwater capture|canopy shading|surface runoff)\b", topic_cues),
        (r"\b(?:high-entropy alloy|refractory alloy|creep deformation|dislocation climb|atomic diffusion|microstructure)\b", topic_cues),
    ]
    low = context.lower()
    for pat, target_list in cue_patterns:
        for m in re.finditer(pat, low):
            phrase = m.group(0).strip()
            if phrase not in target_list:
                target_list.append(phrase)

    # Extract capitalized/technical multi-word noun phrases from context
    np_matches = re.findall(
        r"\b([A-Za-z][A-Za-z0-9\-]{2,}(?:\s+[A-Za-z0-9\-]{2,}){1,3})\b",
        context[:3000],
    )
    bad_starts = {
        "this", "that", "these", "those", "the", "our", "we", "they", "however",
        "therefore", "moreover", "furthermore", "although", "while", "when", "where",
        "in", "on", "for", "with", "from", "by", "to", "of", "and", "or",
    }
    scored: List[Tuple[int, str]] = []
    seen_low = set()
    for np_raw in np_matches:
        wlist = np_raw.split()
        if wlist[0].lower() in bad_starts or wlist[-1].lower() in bad_starts:
            continue
        norm = np_raw.lower()
        if norm in seen_low or len(norm) < 8:
            continue
        seen_low.add(norm)
        freq = low.count(norm)
        score = freq * 2 + (1 if len(wlist) in (2, 3) else 0)
        scored.append((score, np_raw))
    scored.sort(reverse=True)
    for _, phrase in scored[:6]:
        if phrase.lower() not in topic_cues and phrase.lower() not in method_cues:
            topic_cues.append(phrase)

    return method_cues[:3], topic_cues[:4]


def _synthesize_structured_title(context: str, predicted_domain: Optional[str] = None) -> str:
    """Synthesize a clean 6-14 word academic title from extracted thematic cues."""
    methods, topics = _extract_thematic_phrases(context)
    if topics and methods:
        t1 = topics[0]
        t2 = topics[1] if len(topics) > 1 else None
        m1 = methods[0]
        if t2 and _jaccard_words(t1, t2) < 0.4:
            raw = f"{m1}-Based Framework for {t1} and {t2}"
        else:
            raw = f"{m1}-Based Framework for {t1}"
    elif len(topics) >= 2:
        raw = f"Investigating {topics[0]} and {topics[1]}"
        if predicted_domain:
            raw = f"{topics[0]} and {topics[1]} in {predicted_domain}"
    elif topics:
        raw = f"Advances in {topics[0]}" + (f" for {predicted_domain}" if predicted_domain else "")
    elif predicted_domain:
        raw = f"Computational Modeling and Empirical Analysis in {predicted_domain}"
    else:
        raw = "Computational Modeling and Empirical Analysis of Scientific Literature"

    title = _to_academic_title_case(raw)
    words = title.split()
    if len(words) > 15:
        title = " ".join(words[:14])
    return title


def generate_research_title(
    abstract: Optional[str],
    sections: List[Any],
    full_text: str,
    predicted_domain: Optional[str] = None,
    t5_generator_fn: Optional[Any] = None,
) -> str:
    """
    Generate a concise, context-aware academic research title (6-14 words)
    using abstract + body sections (problem, methodology, conclusion),
    with T5 synthesis and strict validation.
    """
    parts: List[str] = []
    if abstract and len(abstract.strip()) >= 30:
        parts.append(abstract.strip()[:900])

    priority_types = {
        "introduction",
        "problem_statement",
        "proposed_approach",
        "methodology",
        "conclusion",
    }
    for sec in sections:
        sec_type = getattr(sec, "section_type", "")
        content = getattr(sec, "content", "")
        if sec_type in priority_types and content:
            parts.append(content[:450])
        if sum(len(p) for p in parts) >= 1600:
            break

    if not parts:
        parts.append(full_text[:1500])

    context = "\n".join(parts)

    # 1. Attempt T5 contextual title generation if a generator callable is supplied
    if t5_generator_fn is not None:
        try:
            prompt = (
                "generate a concise academic research paper title summarizing the problem, "
                f"method, and topic: {context[:1200]}"
            )
            raw_cand = t5_generator_fn(prompt)
            cand = _to_academic_title_case(raw_cand)
            if is_valid_generated_title(cand, context):
                return cand
        except Exception:
            pass

    # 2. Synthesize structured thematic title from extracted method + topic + domain signals
    synthesized = _synthesize_structured_title(context, predicted_domain=predicted_domain)
    if is_valid_generated_title(synthesized, context):
        return synthesized

    return _to_academic_title_case(
        f"Scientific Investigation and Methodology in {predicted_domain or 'Applied Research'}"
    )
