"""Text normalization, sentence segmentation, and metadata extraction utilities."""

import re
from dataclasses import dataclass
from typing import List, Optional, Tuple


@dataclass
class SentenceSpan:
    text: str
    start_char: int
    end_char: int
    page_number: Optional[int] = None


DOI_PATTERN = re.compile(r"\b(10\.\d{4,9}/[-._;()/:A-Za-z0-9]+)\b")
YEAR_PATTERN = re.compile(r"\b(19[89]\d|20[0-3]\d)\b")

# Common abbreviations that should not split sentences
ABBREV_PATTERN = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Tab|Sec|Refs?|et al|i\.e|e\.g|vs|Dr|Prof|No|Vol|pp|Proc|Conf)\.$",
    re.IGNORECASE,
)


def normalize_whitespace(text: str) -> str:
    """Fix hyphenated line-breaks from academic PDFs and normalize whitespace."""
    # Rejoin hyphenated words broken across lines: "representa-\ntion" -> "representation"
    text = re.sub(r"([A-Za-z])-\s*\n\s*([a-z])", r"\1\2", text)
    # Collapse multiple spaces/tabs on single lines
    text = re.sub(r"[ \t\r\f\v]+", " ", text)
    # Collapse 3+ newlines into 2 newlines
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def split_sentences_with_offsets(
    text: str, page_number: Optional[int] = None
) -> List[SentenceSpan]:
    """Split text into sentences while preserving exact character offsets."""
    if not text or not text.strip():
        return []

    spans: List[SentenceSpan] = []
    start = 0
    length = len(text)
    i = 0

    while i < length:
        ch = text[i]
        if ch in ".!?":
            # Look ahead for whitespace + capital letter/digit or end of string
            j = i + 1
            while j < length and text[j] in ')"\']':
                j += 1
            if j == length or text[j] in " \n\t":
                candidate = text[start : i + 1].strip()
                # Skip abbreviations and decimal numbers like 3.14
                is_decimal = (
                    ch == "."
                    and i > 0
                    and i + 1 < length
                    and text[i - 1].isdigit()
                    and text[i + 1].isdigit()
                )
                if not is_decimal and not ABBREV_PATTERN.search(candidate):
                    next_non_ws = j
                    while next_non_ws < length and text[next_non_ws] in " \n\t":
                        next_non_ws += 1
                    if next_non_ws == length or text[next_non_ws].isupper() or text[next_non_ws].isdigit() or text[next_non_ws] == "\n":
                        seg_raw = text[start:j]
                        leading_ws = len(seg_raw) - len(seg_raw.lstrip())
                        trailing_ws = len(seg_raw) - len(seg_raw.rstrip())
                        s_start = start + leading_ws
                        s_end = j - trailing_ws
                        if s_end > s_start and len(text[s_start:s_end]) >= 12:
                            spans.append(
                                SentenceSpan(
                                    text=text[s_start:s_end],
                                    start_char=s_start,
                                    end_char=s_end,
                                    page_number=page_number,
                                )
                            )
                        start = next_non_ws
                        i = next_non_ws
                        continue
        i += 1

    if start < length:
        rem = text[start:].strip()
        if len(rem) >= 12:
            leading_ws = len(text[start:]) - len(text[start:].lstrip())
            s_start = start + leading_ws
            s_end = s_start + len(rem)
            spans.append(
                SentenceSpan(
                    text=rem,
                    start_char=s_start,
                    end_char=s_end,
                    page_number=page_number,
                )
            )
    return spans


def extract_doi(text: str, pdf_metadata: Optional[dict] = None) -> Optional[str]:
    """Extract DOI from PDF metadata, explicit DOI/doi.org URLs, or full document text."""
    # 1. Check PDF metadata fields (e.g. subject/keywords/doi)
    if pdf_metadata:
        for val in pdf_metadata.values():
            if not val:
                continue
            m_meta = DOI_PATTERN.search(str(val))
            if m_meta:
                return m_meta.group(1).rstrip(".,;)]}")

    # 2. Check explicit doi.org / dx.doi.org / doi: prefix across full text (including wrapped slash)
    wrapped_pat = re.compile(
        r"(?:https?://(?:dx\.)?doi\.org/|doi\s*:\s*)(10\.\d{4,9}/\s*[-._;()/:A-Za-z0-9]+)",
        re.IGNORECASE,
    )
    m_wrap = wrapped_pat.search(text)
    if m_wrap:
        cleaned = re.sub(r"\s+", "", m_wrap.group(1)).rstrip(".,;)]}")
        if DOI_PATTERN.fullmatch(cleaned):
            return cleaned

    # 3. Fallback: bare DOI anywhere in full text (front matter, headers, footers, last page)
    match = DOI_PATTERN.search(text)
    return match.group(1).rstrip(".,;)]}") if match else None


def extract_publication_year(text: str, pdf_metadata: Optional[dict] = None) -> Optional[int]:
    # 1. Explicit publication/copyright/arXiv/journal markers in header/front matter
    header = text[:5000]
    marker_patterns = [
        r"(?:©|Copyright|\(c\)|Published(?:\s+online)?|Received|Accepted|Proceedings\s+of|Preprint|DOI)[^\n]{0,50}\b(19[89]\d|20[0-3]\d)\b",
        r"\b(?:19[89]\d|20[0-3]\d)\s*(?:IEEE|ACM|Springer|Elsevier|Nature|Science|Wiley|PLOS|MDPI|arXiv)\b",
        r"\barXiv:(19|20)(\d{2})\.\d{4,5}\b",
    ]
    for pat in marker_patterns:
        m = re.search(pat, header, re.IGNORECASE)
        if m:
            if len(m.groups()) == 2:
                yr = int(f"{m.group(1)}{m.group(2)}")
            else:
                yr = int(m.group(1))
            if 1980 <= yr <= 2030:
                return yr

    # 2. PDF creationDate / modDate metadata only if reliable
    if pdf_metadata:
        for key in ("creationDate", "modDate"):
            val = str(pdf_metadata.get(key) or "")
            m = re.search(r"D:(\d{4})", val)
            if m:
                yr = int(m.group(1))
                if 1980 <= yr <= 2030:
                    return yr

    return None


def normalize_entity_name(text: str) -> str:
    """Conservative entity canonicalization preserving scientific distinctions."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    # Strip trailing punctuation
    cleaned = cleaned.strip(".,;:()[]{}\"'")
    # Remove leading determiners only
    cleaned = re.sub(r"^(?:the|a|an)\s+", "", cleaned, flags=re.IGNORECASE)
    return cleaned.lower()


def chunk_text_by_words(text: str, max_words: int = 320, overlap_words: int = 40) -> List[Tuple[str, int, int]]:
    """Word-level fallback chunking when tokenizer is not passed."""
    words = text.split()
    if not words:
        return []
    chunks: List[Tuple[str, int, int]] = []
    step = max(1, max_words - overlap_words)
    idx = 0
    while idx < len(words):
        end = min(len(words), idx + max_words)
        chunks.append((" ".join(words[idx:end]), idx, end))
        if end == len(words):
            break
        idx += step
    return chunks
