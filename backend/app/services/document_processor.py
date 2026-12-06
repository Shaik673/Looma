"""PDF, TXT, and raw scientific text ingestion, section detection, and metadata parsing."""

from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
import re
from typing import Any, Dict, List, Optional, Tuple

import fitz  # PyMuPDF

from app.utils.text_utils import (
    extract_doi,
    extract_publication_year,
    normalize_whitespace,
)


class DocumentExtractionError(Exception):
    """Raised when a document cannot be extracted into readable scientific text."""


@dataclass
class PageText:
    page_number: int
    raw_text: str
    cleaned_text: str


@dataclass
class DetectedSection:
    section_name: str
    section_type: str
    order_index: int
    start_page: Optional[int]
    end_page: Optional[int]
    content: str
    token_count: int


@dataclass
class ExtractedDocument:
    title: str
    authors: List[str]
    abstract: Optional[str]
    publication_year: Optional[int]
    doi: Optional[str]
    raw_metadata: Dict[str, Any]
    page_count: int
    pages: List[PageText]
    full_text: str
    sections: List[DetectedSection]
    warnings: List[str] = field(default_factory=list)
    venue: Optional[str] = None
    keywords: List[str] = field(default_factory=list)
    title_source: str = "extracted"  # "extracted" | "ai_generated" | "user_edited"
    word_count: int = 0
    quality_level: str = "sufficient"  # "too_short" | "limited_context" | "sufficient"


SECTION_PATTERNS: List[Tuple[str, re.Pattern]] = [
    ("abstract", re.compile(r"^(?:\d+\.?\s*)?abstract\b", re.IGNORECASE)),
    ("introduction", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:introduction|overview|background\s+and\s+introduction)\b", re.IGNORECASE)),
    ("related_work", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:related\s+work|literature\s+review|prior\s+work|background)\b", re.IGNORECASE)),
    ("problem_statement", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:problem\s+(?:statement|formulation|definition)|motivation(?:\s+and\s+problem)?|research\s+gap)\b", re.IGNORECASE)),
    ("proposed_approach", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:proposed\s+(?:approach|method|framework|architecture|model|system)|system\s+architecture|model\s+architecture|framework\s+overview)\b", re.IGNORECASE)),
    ("methodology", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:methodology|methods?|materials?\s+and\s+methods?|approach|architecture|experimental\s+design)\b", re.IGNORECASE)),
    ("experiments", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:experiments?|experimental\s+(?:setup|evaluation|settings?|results?)|evaluation|datasets?\s+and\s+(?:setup|metrics)|implementation\s+details|results?(?:\s+and\s+discussion)?|empirical\s+results|findings|ablation\s+stud(?:y|ies))\b", re.IGNORECASE)),
    ("limitations", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:limitations?(?:\s+and\s+(?:future\s+work|discussion))?|threats\s+to\s+validity)\b", re.IGNORECASE)),
    ("future_work", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:future\s+(?:work|directions?|research(?:\s+directions?)?))\b", re.IGNORECASE)),
    ("discussion", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:discussion|error\s+analysis|qualitative\s+analysis)\b", re.IGNORECASE)),
    ("conclusion", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:conclusions?(?:\s+and\s+future\s+work)?|summary\s+and\s+conclusions?|concluding\s+remarks)\b", re.IGNORECASE)),
    ("references", re.compile(r"^(?:[IVX\d]+(?:\.\d+)?\.?\s*)?(?:references|bibliography|acknowledg(?:e)?ments?)\b", re.IGNORECASE)),
]


def _remove_repeating_headers_footers(page_lines: List[List[str]]) -> List[List[str]]:
    """Remove lines that appear identically at the top/bottom of >= 50% of pages."""
    if len(page_lines) < 3:
        return page_lines
    threshold = max(2, int(len(page_lines) * 0.5))
    edge_counts: Counter = Counter()
    for lines in page_lines:
        non_empty = [ln.strip() for ln in lines if ln.strip()]
        if not non_empty:
            continue
        candidates = set(non_empty[:2] + non_empty[-2:])
        for c in candidates:
            if len(c) <= 120:
                edge_counts[c] += 1

    to_strip = {
        txt
        for txt, cnt in edge_counts.items()
        if cnt >= threshold and not txt.lower().startswith("abstract")
    }
    cleaned_pages: List[List[str]] = []
    for lines in page_lines:
        filtered = []
        for idx, ln in enumerate(lines):
            stripped = ln.strip()
            # Also strip standalone page numbers like "1", "- 2 -", "Page 3"
            if re.fullmatch(r"(?:page\s*)?[-–]?\s*\d{1,3}\s*[-–]?", stripped, re.IGNORECASE):
                continue
            if (idx < 3 or idx >= len(lines) - 3) and stripped in to_strip:
                continue
            filtered.append(ln)
        cleaned_pages.append(filtered)
    return cleaned_pages


def _classify_heading(line: str) -> Optional[str]:
    stripped = line.strip()
    is_colon_heading = stripped.endswith(":") and not stripped.endswith(".:")
    clean = re.sub(r"^#{1,6}\s*", "", stripped).rstrip(":").strip()
    if not clean or len(clean) > 95 or clean.endswith("."):
        return None
    if not is_colon_heading and (clean.count(",") > 1 or len(clean.split()) > 10):
        return None
    for sec_type, pat in SECTION_PATTERNS:
        if pat.match(clean):
            return sec_type
    # Colon-terminated subheading like "Soil Saturation, Carbon Supply, and Microbial Activity:"
    if is_colon_heading and 2 <= len(clean.split()) <= 14:
        return "other"
    # Numbered generic section heading like "3. Problem Formulation"
    if re.match(r"^(?:\d+(?:\.\d+)?|[IVX]+)\.\s+[A-Z][A-Za-z\s\-]{2,55}$", clean):
        return "other"
    # Markdown heading like "## Problem Formulation"
    if stripped.startswith("#") and 2 <= len(clean.split()) <= 8:
        return "other"
    return None


NON_AUTHOR_META_KEYWORDS = {
    "untitled", "microsoft", "word", "latex", "tex", "acrobat", "admin", "administrator",
    "user", "unknown", "scanner", "pdf", "writer", "creator", "adobe", "mac", "windows",
}

NON_AUTHOR_HEADING_WORDS = {
    "abstract", "introduction", "overview", "background", "methodology", "methods",
    "experiments", "evaluation", "results", "discussion", "conclusion", "conclusions",
    "references", "shading", "capture", "rainwater", "canopy", "urban", "heat", "island",
    "surface", "runoff", "cooling", "mitigation", "management", "dynamics", "impacts",
    "effects", "analysis", "study", "review", "survey", "learning", "neural", "networks",
    "knowledge", "graph", "intelligence", "classification", "extraction", "summarization",
    "ecological", "balance", "livability", "recharge", "infiltration", "filtration",
    "soil", "saturation", "carbon", "supply", "buffer", "design", "water", "quality",
    "land", "microbial", "activity", "seasonal", "hydrology", "agricultural", "riparian",
}

ACADEMIC_NOUN_SUFFIX_RE = re.compile(
    r"(?:tion|sion|ment|ness|ance|ence|ity|ics|ogy|ized|ised)$",
    re.IGNORECASE,
)

# Supports initials ("A. B. Smith"), hyphenated/apostrophe/Unicode names ("José García", "O'Connor"), and particles ("van der Berg")
PERSON_NAME_PATTERN = re.compile(
    r"^(?:[A-ZÀ-ÖØ-Þ]\.(?:\s*[A-ZÀ-ÖØ-Þ]\.)*|[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'\-]{1,24})"
    r"(?:\s+(?:van|von|der|den|de|la|del|da|di|el|al|[A-ZÀ-ÖØ-Þ]\.|[A-ZÀ-ÖØ-Þ][a-zà-öø-ÿ'\-]{1,24})){1,4}$"
)


def _is_valid_meta_title(meta_title: str) -> bool:
    t = meta_title.strip()
    if len(t) < 8:
        return False
    low = t.lower()
    if any(bad in low for bad in ("untitled", ".pdf", ".docx", ".tex", "microsoft word")):
        return False
    return True


def _extract_title_via_font_layout(page: fitz.Page) -> Optional[str]:
    """Extract the complete title from Page 1 using font-size hierarchy."""
    try:
        page_dict = page.get_text("dict")
    except Exception:
        return None
    page_height = page.rect.height or 800
    candidates: List[Tuple[float, float, str]] = []
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:
            continue
        bbox = block.get("bbox", [0, 0, 0, 0])
        if bbox[1] > page_height * 0.55:
            continue  # Title must appear in upper half of Page 1
        span_sizes: List[float] = []
        block_text_parts: List[str] = []
        for line in block.get("lines", []):
            line_txt = "".join(s.get("text", "") for s in line.get("spans", [])).strip()
            if line_txt:
                block_text_parts.append(line_txt)
            for s in line.get("spans", []):
                if s.get("text", "").strip():
                    span_sizes.append(float(s.get("size", 0)))
        txt = re.sub(r"\s+", " ", " ".join(block_text_parts)).strip()
        if not txt or len(txt) < 10 or len(txt) > 320:
            continue
        if re.match(r"^(?:arXiv:|preprint|published|proceedings|journal|vol\.|doi:|http)", txt, re.IGNORECASE):
            continue
        if re.match(r"^abstract\b", txt, re.IGNORECASE) or "@" in txt:
            continue
        if span_sizes:
            max_sz = max(span_sizes)
            candidates.append((max_sz, -bbox[1], txt))

    if not candidates:
        return None
    candidates.sort(reverse=True)
    top_size, _, top_text = candidates[0]
    # Only trust font-layout title if it's larger than typical 10pt body text or clearly a header
    if top_size >= 11.5 and not top_text.endswith("."):
        return top_text
    return None


def _parse_explicit_header_fields(text: str) -> Dict[str, Any]:
    """Deterministically parse explicit key-value metadata lines in the top header."""
    fields: Dict[str, Any] = {
        "title": None,
        "authors": [],
        "year": None,
        "doi": None,
        "venue": None,
        "keywords": [],
        "abstract": None,
    }
    lines = [ln.strip() for ln in text.splitlines()[:30] if ln.strip()]
    for ln in lines:
        m_title = re.match(r"^(?:paper\s+)?title\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_title and not fields["title"]:
            fields["title"] = m_title.group(1).strip()
            continue
        m_auth = re.match(r"^authors?\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_auth and not fields["authors"]:
            raw_a = m_auth.group(1).strip()
            if raw_a.lower() not in {"none", "unknown", "n/a", "unavailable", "not available"}:
                parts = [p.strip() for p in re.split(r"[;,]|\band\b", raw_a) if len(p.strip()) >= 3]
                fields["authors"] = [p for p in parts if not any(ch.isdigit() for ch in p)][:12]
            continue
        m_year = re.match(r"^(?:publication\s+)?year\s*:\s*(\d{4})\b", ln, re.IGNORECASE)
        if m_year and not fields["year"]:
            yr = int(m_year.group(1))
            if 1950 <= yr <= 2035:
                fields["year"] = yr
            continue
        m_doi = re.match(r"^doi\s*:\s*(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)", ln, re.IGNORECASE)
        if m_doi and not fields["doi"]:
            fields["doi"] = m_doi.group(1).rstrip(".,;)")
            continue
        m_venue = re.match(r"^(?:journal|conference|venue|published\s+in|proceedings)\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_venue and not fields["venue"]:
            v = m_venue.group(1).strip()
            if v.lower() not in {"none", "unknown", "n/a", "unavailable"}:
                fields["venue"] = v[:250]
            continue
        m_kw = re.match(r"^(?:keywords?|index\s+terms)\s*[:\-—]\s*(.+)$", ln, re.IGNORECASE)
        if m_kw and not fields["keywords"]:
            kws = [k.strip(" .;") for k in re.split(r"[;,·•]", m_kw.group(1)) if len(k.strip()) >= 2]
            fields["keywords"] = kws[:15]
            continue
        m_abs = re.match(r"^abstract\s*[:.\-—]\s*(.+)$", ln, re.IGNORECASE)
        if m_abs and not fields["abstract"]:
            fields["abstract"] = m_abs.group(1).strip()
            continue

    # Also scan unlabelled header lines for publication venue if not explicitly tagged
    if not fields["venue"]:
        for ln in lines[:12]:
            if re.match(
                r"^(?:proceedings\s+of|published\s+(?:in|as)|ieee\s+transactions|acm\s+transactions|journal\s+of|nature\s+|science\s+|neurips|icml|iclr|acl\s+\d|emnlp|cvpr|aaai)",
                ln,
                re.IGNORECASE,
            ):
                if len(ln) <= 200:
                    fields["venue"] = ln[:200]
                    break
    return fields


def _score_candidate_title_line(line: str, pos: int) -> float:
    """Score an unlabelled header line (first 10 lines) as a candidate research title."""
    stripped = line.strip()
    if not stripped or "@" in stripped:
        return -10.0
    if re.match(r"^(?:arXiv:|preprint|published|proceedings|journal|vol\.|doi:|http|abstract\b|keywords?\b|authors?\b|year\b)", stripped, re.IGNORECASE):
        return -10.0
    words = stripped.split()
    n_words = len(words)
    if n_words < 3 or n_words > 22 or len(stripped) > 200:
        return -5.0
    if stripped.endswith(".") and n_words > 10:
        return -5.0
    if stripped.endswith(":"):
        return -2.0
    score = max(0.0, 4.0 - pos * 0.45)
    # Capitalization ratio (Title Case)
    cap_words = sum(1 for w in words if w and w[0].isupper())
    cap_ratio = cap_words / max(1, n_words)
    if cap_ratio >= 0.55:
        score += 2.5
    elif cap_ratio >= 0.35:
        score += 1.0
    if not stripped.endswith((".", "!", "?")):
        score += 1.5
    if 5 <= n_words <= 16:
        score += 1.5
    # Penalize comma-separated author/affiliation lists
    if stripped.count(",") >= 2 and cap_ratio > 0.7:
        score -= 3.0
    return score


def _extract_title_and_authors(
    first_page_text: str,
    pdf_meta: Dict[str, Any],
    fallback_title: str,
    layout_title: Optional[str] = None,
    explicit_title: Optional[str] = None,
    header_fields: Optional[Dict[str, Any]] = None,
) -> Tuple[str, List[str], str]:
    """Return (title, authors, title_source) where title_source is 'extracted' or 'ai_generated'."""
    hf = header_fields or _parse_explicit_header_fields(first_page_text)
    title_source = "extracted"

    if explicit_title and explicit_title.strip() and explicit_title.strip() not in {"Untitled Scientific Text", "Untitled Scientific Document"}:
        title = explicit_title.strip()
    elif hf.get("title"):
        title = hf["title"]
    else:
        meta_title = (pdf_meta.get("title") or "").strip()
        if _is_valid_meta_title(meta_title):
            title = meta_title
        elif layout_title:
            title = layout_title
        else:
            lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
            top_lines = lines[:10]
            scored = [(_score_candidate_title_line(ln, idx), idx, ln) for idx, ln in enumerate(top_lines)]
            scored.sort(key=lambda x: x[0], reverse=True)
            if scored and scored[0][0] >= 3.5:
                best_score, best_idx, best_ln = scored[0]
                # Check if next line is an immediate title continuation
                title_parts = [best_ln]
                if best_idx + 1 < len(top_lines):
                    nxt = top_lines[best_idx + 1]
                    if (
                        len(best_ln.split()) < 8
                        and _score_candidate_title_line(nxt, best_idx + 1) >= 2.5
                        and "," not in nxt
                        and not nxt.endswith(":")
                    ):
                        title_parts.append(nxt)
                title = " ".join(title_parts).strip()
            else:
                # No clear title found — mark for intelligent AI title generation
                title = ""
                title_source = "ai_generated"

    authors: List[str] = list(hf.get("authors") or [])
    meta_author = (pdf_meta.get("author") or "").strip()
    if not authors and meta_author and not any(bad in meta_author.lower() for bad in NON_AUTHOR_META_KEYWORDS):
        raw_parts = [a.strip() for a in re.split(r"[;,]|\band\b", meta_author) if len(a.strip()) >= 3]
        authors = [a for a in raw_parts if 2 <= len(a.split()) <= 5 and not any(ch.isdigit() for ch in a)][:12]
    elif not authors:
        lines = [ln.strip() for ln in first_page_text.splitlines() if ln.strip()]
        affil_kw_re = re.compile(
            r"\b(?:university|institute|department|dept\.?|faculty|school|college|laboratory|lab|center|centre|hospital|google|microsoft|meta|amazon|ibm)\b",
            re.IGNORECASE,
        )
        for ln in lines[1:22]:
            if re.match(r"^(?:abstract|1\.?\s+introduction|introduction|keywords|index\s+terms)\b", ln, re.IGNORECASE):
                break
            # Skip pure affiliation / email / metadata lines
            if re.match(r"^(?:[\d*†‡§∗]+\s*)?(?:department|university|institute|faculty|school|college|correspondence|email|e-mail|http|doi:|arxiv:|published|received|accepted)", ln, re.IGNORECASE):
                continue
            if len(ln.split()) > 26 or ln.endswith((".", ":")):
                continue
            # Clean inline emails, parenthetical affiliations, and trailing affiliation after em-dash
            cleaned_ln = re.sub(r"\([^)]*@[^)]*\)", "", ln)
            cleaned_ln = re.sub(r"\S+@\S+", "", cleaned_ln)
            cleaned_ln = re.sub(r"^(?:by|authors?:)\s+", "", cleaned_ln, flags=re.IGNORECASE)
            if affil_kw_re.search(cleaned_ln):
                # Strip trailing affiliation clause after dash/comma if present, else skip affiliation-only line
                if "—" in cleaned_ln or "–" in cleaned_ln or " - " in cleaned_ln:
                    cleaned_ln = re.split(r"\s*[—–]\s*|\s+-\s+", cleaned_ln)[0]
                elif "," in cleaned_ln:
                    # Keep only comma-separated segments that do not look like affiliations
                    kept_segs = [seg for seg in cleaned_ln.split(",") if not affil_kw_re.search(seg)]
                    cleaned_ln = ", ".join(kept_segs)
                else:
                    continue
            # Remove superscript digits/symbols attached to author names ("Alice Smith1,2*" -> "Alice Smith")
            cleaned_ln = re.sub(r"(?<=[a-zA-ZÀ-ÿ.])[\d*†‡§∗¶]+(?:\s*,\s*[\d*†‡§∗¶]+)*", "", cleaned_ln)
            cleaned_ln = re.sub(r"(?:^|\s)[\d*†‡§∗¶]+(?=[A-ZÀ-ÖØ-Þ])", " ", cleaned_ln)

            parts = [p.strip() for p in re.split(r",|\band\b|&|;|·|•", cleaned_ln) if p.strip()]
            line_words = [w.strip(".,;:()") for w in cleaned_ln.split()]
            if any(ACADEMIC_NOUN_SUFFIX_RE.search(w) for w in line_words if len(w) >= 5):
                continue
            for p in parts:
                cleaned_p = re.sub(r"^[\d*†‡§∗¶\s]+|[\d*†‡§∗¶\s]+$", "", p).strip()
                if not PERSON_NAME_PATTERN.match(cleaned_p):
                    continue
                p_words = {w.lower().strip(".") for w in cleaned_p.split()}
                if p_words & NON_AUTHOR_HEADING_WORDS:
                    continue
                # Ensure it isn't the title itself
                if title and cleaned_p.lower() in title.lower() and len(cleaned_p) > 8:
                    continue
                authors.append(cleaned_p)
        authors = list(dict.fromkeys(authors))[:12]

    return title[:500], authors, title_source


METHODOLOGY_CUES = (
    "algorithm", "architecture", "model", "neural", "encoder", "decoder", "layer",
    "equation", "loss function", "objective", "hyperparameter", "training", "optimize",
    "dataset", "benchmark", "protocol", "experimental", "measurement", "sampling",
    "pipeline", "framework", "classifier", "extractor", "summarizer", "we compute",
    "we formulate", "we train", "we evaluate", "step-by-step", "procedure",
)
MOTIVATION_PROBLEM_CUES = (
    "struggle", "gap", "challenge", "problem", "motivation", "bottleneck",
    "remains difficult", "often fail", "existing systems", "prior work",
    "traditional approaches", "despite progress", "research question",
)
PROPOSED_APPROACH_CUES = (
    "we propose", "we introduce", "we present", "our approach", "this paper develops",
    "our framework", "our system", "we design",
)
EXPERIMENTS_CUES = (
    "experiment", "evaluation", "results show", "outperforms", "baseline",
    "ablation", "accuracy", "f1", "rouge", "bleu", "precision", "recall", "table ",
)
LIMITATIONS_CUES = (
    "limitation", "threat to validity", "constraint", "drawback", "our approach is limited",
    "we acknowledge", "scope of this work", "cannot handle",
)
FUTURE_WORK_CUES = (
    "future work", "future research", "future direction", "in future", "we plan to",
    "next step", "promising avenue",
)
CONCLUSION_CUES = (
    "in conclusion", "to conclude", "we conclude", "in summary", "summarizing our findings",
)


def _refine_section_type_by_content(sec_type: str, content: str) -> str:
    """Validate and refine section_type using semantic content cues."""
    low = content.lower()
    if sec_type == "methodology":
        has_method = any(c in low for c in METHODOLOGY_CUES)
        has_problem = sum(1 for c in MOTIVATION_PROBLEM_CUES if c in low) >= 2
        if not has_method and has_problem:
            return "problem_statement"
        return "methodology"

    if sec_type in {"body", "other"}:
        if any(c in low for c in FUTURE_WORK_CUES):
            return "future_work"
        if any(c in low for c in LIMITATIONS_CUES):
            return "limitations"
        if any(c in low for c in CONCLUSION_CUES):
            return "conclusion"
        if sum(1 for c in EXPERIMENTS_CUES if c in low) >= 2:
            return "experiments"
        if sum(1 for c in PROPOSED_APPROACH_CUES if c in low) >= 1 and any(c in low for c in METHODOLOGY_CUES):
            return "proposed_approach"
        if sum(1 for c in METHODOLOGY_CUES if c in low) >= 3:
            return "methodology"
        if sum(1 for c in MOTIVATION_PROBLEM_CUES if c in low) >= 2:
            return "problem_statement"
    return sec_type


def _assess_input_quality(word_count: int, page_count: int, has_references: bool) -> Tuple[str, List[str]]:
    """Evaluate document word count and return (quality_level, warnings)."""
    if word_count < 150:
        return (
            "too_short",
            [
                f"Input contains {word_count} words (< 150 words). Input is too short for reliable research analysis; classification, summarization, and graph coverage may be incomplete."
            ],
        )
    if word_count <= 200:
        return (
            "limited_context",
            [
                f"Input contains {word_count} words (150–200 words). Limited context provided; extracted sections, entities, and summaries reflect a brief excerpt."
            ],
        )
    warnings: List[str] = []
    if page_count <= 1 and not has_references:
        warnings.append(
            f"Input contains {word_count} words. Excerpts may not represent the complete paper unless the full manuscript is provided."
        )
    return ("sufficient", warnings)


def detect_sections(pages: List[PageText]) -> List[DetectedSection]:
    """Detect academic sections across page-numbered lines."""
    raw_sections: List[Dict[str, Any]] = []
    current_name = "Header / Front Matter"
    current_type = "front_matter"
    current_start_page = pages[0].page_number if pages else 1
    current_end_page = current_start_page
    buffer: List[str] = []

    for page in pages:
        for line in page.cleaned_text.splitlines():
            sec_type = _classify_heading(line)
            if sec_type is not None:
                text_content = normalize_whitespace("\n".join(buffer))
                if text_content:
                    raw_sections.append(
                        {
                            "section_name": current_name,
                            "section_type": current_type,
                            "start_page": current_start_page,
                            "end_page": current_end_page,
                            "content": text_content,
                        }
                    )
                current_name = line.strip().rstrip(":")
                current_type = sec_type
                current_start_page = page.page_number
                current_end_page = page.page_number
                buffer = []
            else:
                # Handle inline "Abstract—This paper..." or "Abstract. This paper..."
                inline_abs = re.match(r"^abstract\s*[:.\-—]\s*(.+)$", line.strip(), re.IGNORECASE)
                if inline_abs and current_type == "front_matter":
                    text_content = normalize_whitespace("\n".join(buffer))
                    if text_content:
                        raw_sections.append(
                            {
                                "section_name": current_name,
                                "section_type": current_type,
                                "start_page": current_start_page,
                                "end_page": current_end_page,
                                "content": text_content,
                            }
                        )
                    current_name = "Abstract"
                    current_type = "abstract"
                    current_start_page = page.page_number
                    current_end_page = page.page_number
                    buffer = [inline_abs.group(1)]
                else:
                    buffer.append(line)
                    current_end_page = page.page_number

    tail = normalize_whitespace("\n".join(buffer))
    if tail:
        raw_sections.append(
            {
                "section_name": current_name,
                "section_type": current_type,
                "start_page": current_start_page,
                "end_page": current_end_page,
                "content": tail,
            }
        )

    # Fallback: if all text ended up in a single front_matter/body block, split multi-paragraph text into logical sections
    if len(raw_sections) <= 1 and pages:
        combined = normalize_whitespace("\n\n".join(p.cleaned_text for p in pages))
        paragraphs = [p.strip() for p in re.split(r"\n\s*\n", combined) if p.strip()]
        # Also split single-newline paragraphs when each line is a substantial prose paragraph
        if len(paragraphs) < 2:
            line_paras = [ln.strip() for ln in combined.splitlines() if ln.strip()]
            if len(line_paras) >= 2 and sum(1 for lp in line_paras if len(lp.split()) >= 15) >= 2:
                paragraphs = line_paras
        if len(paragraphs) >= 2:
            raw_sections = []
            start_idx = 0
            # Short first paragraph is typically title/author header
            if len(paragraphs[0].split()) <= 25 and not paragraphs[0].endswith("."):
                raw_sections.append(
                    {
                        "section_name": "Title & Front Matter",
                        "section_type": "front_matter",
                        "start_page": pages[0].page_number,
                        "end_page": pages[0].page_number,
                        "content": paragraphs[0],
                    }
                )
                start_idx = 1
            if start_idx < len(paragraphs):
                raw_sections.append(
                    {
                        "section_name": "Abstract / Overview",
                        "section_type": "abstract",
                        "start_page": pages[0].page_number,
                        "end_page": pages[-1].page_number,
                        "content": paragraphs[start_idx],
                    }
                )
                start_idx += 1
            for b_idx, para in enumerate(paragraphs[start_idx:], start=1):
                raw_sections.append(
                    {
                        "section_name": f"Section {b_idx}",
                        "section_type": "body",
                        "start_page": pages[0].page_number,
                        "end_page": pages[-1].page_number,
                        "content": para,
                    }
                )
        elif not raw_sections:
            raw_sections.append(
                {
                    "section_name": "Full Document",
                    "section_type": "body",
                    "start_page": pages[0].page_number,
                    "end_page": pages[-1].page_number,
                    "content": combined,
                }
            )

    detected: List[DetectedSection] = []
    for idx, sec in enumerate(raw_sections):
        words = len(sec["content"].split())
        refined_type = _refine_section_type_by_content(sec["section_type"], sec["content"])
        detected.append(
            DetectedSection(
                section_name=sec["section_name"][:250],
                section_type=refined_type,
                order_index=idx,
                start_page=sec["start_page"],
                end_page=sec["end_page"],
                content=sec["content"],
                token_count=int(words * 1.3),
            )
        )
    return detected


def process_pdf_file(
    file_path: Path, fallback_title: str, explicit_title: Optional[str] = None
) -> ExtractedDocument:
    """Extract text page-by-page from a PDF using PyMuPDF block structure."""
    if not file_path.exists():
        raise DocumentExtractionError(f"Uploaded file not found: {file_path}")

    try:
        doc = fitz.open(str(file_path))
    except Exception as exc:
        raise DocumentExtractionError(f"Failed to open PDF: {exc}") from exc

    layout_title: Optional[str] = None
    try:
        if doc.is_encrypted:
            raise DocumentExtractionError(
                "This PDF is password-protected/encrypted. Please unlock it before uploading."
            )
        page_count = len(doc)
        if page_count == 0:
            raise DocumentExtractionError("The uploaded PDF contains 0 pages.")

        pdf_meta = dict(doc.metadata or {})
        raw_pages: List[str] = []
        image_count = 0
        for p_idx, page in enumerate(doc):
            if p_idx == 0:
                layout_title = _extract_title_via_font_layout(page)
            # Extract blocks so paragraph boundaries (\n\n) are preserved across academic PDFs
            blocks = page.get_text("blocks", sort=True) or []
            text_blocks = [
                b[4].strip() for b in blocks if len(b) >= 5 and b[6] == 0 and b[4].strip()
            ]
            txt = "\n\n".join(text_blocks) if text_blocks else (page.get_text("text", sort=True) or "")
            raw_pages.append(txt)
            if not txt.strip():
                image_count += len(page.get_images())
    finally:
        doc.close()

    total_chars = sum(len(p.strip()) for p in raw_pages)
    if total_chars < 80:
        if image_count > 0:
            raise DocumentExtractionError(
                "This PDF appears to be scanned or image-only (no selectable text layer detected). "
                "OCR preprocessing (e.g., Tesseract / OCRmyPDF) is required before analysis."
            )
        raise DocumentExtractionError(
            "No readable scientific text could be extracted from this PDF."
        )

    split_lines = [p.splitlines() for p in raw_pages]
    cleaned_lines_per_page = _remove_repeating_headers_footers(split_lines)

    pages: List[PageText] = []
    for idx, (raw, cl_lines) in enumerate(zip(raw_pages, cleaned_lines_per_page), start=1):
        cleaned = normalize_whitespace("\n".join(cl_lines))
        pages.append(PageText(page_number=idx, raw_text=raw, cleaned_text=cleaned))

    full_text = "\n\n".join(p.cleaned_text for p in pages if p.cleaned_text).strip()
    sections = detect_sections(pages)
    header_fields = _parse_explicit_header_fields(pages[0].cleaned_text)

    title, authors, title_source = _extract_title_and_authors(
        pages[0].cleaned_text,
        pdf_meta,
        fallback_title,
        layout_title=layout_title,
        explicit_title=explicit_title,
        header_fields=header_fields,
    )
    abstract = header_fields.get("abstract") or next((s.content for s in sections if s.section_type == "abstract"), None)
    if title_source == "ai_generated" or not title:
        from app.services.title_generator import generate_research_title
        title = generate_research_title(abstract, sections, full_text)
        title_source = "ai_generated"

    doi = header_fields.get("doi") or extract_doi(full_text, pdf_meta)
    pub_year = header_fields.get("year") or extract_publication_year(full_text, pdf_meta)
    venue = header_fields.get("venue")
    keywords = list(header_fields.get("keywords") or [])
    word_count = len(full_text.split())
    has_refs = any(s.section_type == "references" for s in sections)
    quality_level, quality_warnings = _assess_input_quality(word_count, page_count, has_refs)

    warnings: List[str] = list(quality_warnings)
    empty_pages = sum(1 for p in pages if len(p.cleaned_text) < 20)
    if empty_pages > 0:
        warnings.append(f"{empty_pages} of {page_count} page(s) contained little or no extractable text.")

    raw_meta = {k: str(v) for k, v in pdf_meta.items() if v}
    raw_meta.update(
        {
            "venue": venue,
            "keywords": keywords,
            "title_source": title_source,
            "word_count": word_count,
            "quality_level": quality_level,
            "warnings": warnings,
        }
    )

    return ExtractedDocument(
        title=title[:500],
        authors=authors,
        abstract=abstract,
        publication_year=pub_year,
        doi=doi,
        raw_metadata=raw_meta,
        page_count=page_count,
        pages=pages,
        full_text=full_text,
        sections=sections,
        warnings=warnings,
        venue=venue,
        keywords=keywords,
        title_source=title_source,
        word_count=word_count,
        quality_level=quality_level,
    )


def process_plain_text(raw_text: str, title: Optional[str] = None) -> ExtractedDocument:
    """Process TXT files or pasted scientific text through the same section/metadata pipeline."""
    cleaned = normalize_whitespace(raw_text)
    if len(cleaned) < 50:
        raise DocumentExtractionError(
            "Input text is too short (< 50 characters) to perform scientific analysis."
        )

    pages = [PageText(page_number=1, raw_text=raw_text, cleaned_text=cleaned)]
    sections = detect_sections(pages)
    header_fields = _parse_explicit_header_fields(cleaned)
    extracted_title, authors, title_source = _extract_title_and_authors(
        cleaned,
        {},
        title or "Untitled Scientific Document",
        explicit_title=title if (title and title not in {"Untitled Scientific Text", "Untitled Scientific Document"}) else None,
        header_fields=header_fields,
    )
    abstract = header_fields.get("abstract") or next((s.content for s in sections if s.section_type == "abstract"), None)
    if title_source == "ai_generated" or not extracted_title:
        from app.services.title_generator import generate_research_title
        final_title = generate_research_title(abstract, sections, cleaned)
        title_source = "ai_generated"
    else:
        final_title = extracted_title

    doi = header_fields.get("doi") or extract_doi(cleaned)
    pub_year = header_fields.get("year") or extract_publication_year(cleaned)
    venue = header_fields.get("venue")
    keywords = list(header_fields.get("keywords") or [])
    word_count = len(cleaned.split())
    has_refs = any(s.section_type == "references" for s in sections)
    quality_level, warnings = _assess_input_quality(word_count, 1, has_refs)

    return ExtractedDocument(
        title=final_title[:500],
        authors=authors,
        abstract=abstract,
        publication_year=pub_year,
        doi=doi,
        raw_metadata={
            "source": "plain_text",
            "venue": venue,
            "keywords": keywords,
            "title_source": title_source,
            "word_count": word_count,
            "quality_level": quality_level,
            "warnings": warnings,
        },
        page_count=1,
        pages=pages,
        full_text=cleaned,
        sections=sections,
        warnings=warnings,
        venue=venue,
        keywords=keywords,
        title_source=title_source,
        word_count=word_count,
        quality_level=quality_level,
    )
