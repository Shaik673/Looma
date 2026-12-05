"""Structured PDF report generator using PyMuPDF Story (HTML -> multi-page PDF)."""

from datetime import datetime, timezone
import html
import io
from typing import Any, Dict, List, Optional

import fitz  # PyMuPDF


def _esc(val: Any) -> str:
    return html.escape(str(val or ""))


def _render_items_list(items: List[Dict[str, Any]], empty_msg: str) -> str:
    if not items:
        return f"<p class='muted'>{_esc(empty_msg)}</p>"
    rows = []
    for item in items:
        txt = _esc(item.get("text", ""))
        prov = _esc(item.get("provenance", "Extracted"))
        sec = _esc(item.get("source_section") or "")
        pg = item.get("page_number")
        conf = item.get("evidence_confidence")
        meta_parts = [prov]
        if sec:
            meta_parts.append(sec)
        if pg:
            meta_parts.append(f"p.{pg}")
        if conf is not None:
            meta_parts.append(f"{round(float(conf) * 100)}% evidence conf")
        rows.append(
            f"<li><strong>{txt}</strong><br/><span class='meta'>{' • '.join(meta_parts)}</span></li>"
        )
    return "<ul>" + "".join(rows) + "</ul>"


def build_paper_pdf_report(
    paper: Any,
    metadata: Optional[Any],
    classification: Optional[Any],
    summarization: Optional[Any],
    sections: List[Any],
    entities: List[Any],
    relations: List[Any],
) -> bytes:
    """Render a clean, structured, multi-page scientific intelligence PDF report."""
    raw_meta = dict(getattr(metadata, "raw_metadata", None) or {})
    title = getattr(metadata, "title", None) or getattr(paper, "title", "Scientific Research Report")
    title_source = raw_meta.get("title_source", "extracted").replace("_", " ").title()
    authors = ", ".join(getattr(metadata, "authors", None) or []) or "Not extracted"
    year = getattr(metadata, "publication_year", None) or "—"
    doi = getattr(metadata, "doi", None) or "—"
    venue = raw_meta.get("venue") or "—"
    keywords = ", ".join(raw_meta.get("keywords") or []) or "—"

    raw_cls = dict(getattr(classification, "raw_output", None) or {}) if classification else {}
    cls_label = getattr(classification, "predicted_label", None) or "Unavailable"
    cls_conf = f"{round(float(getattr(classification, 'confidence', 0.0) or 0.0) * 100, 1)}%" if classification else "—"
    cls_temp = raw_cls.get("temperature", 1.0)
    cls_cal = "Calibrated" if raw_cls.get("calibrated") else "Uncalibrated"
    multi_domains = ", ".join(raw_cls.get("multi_label_domains") or []) or cls_label

    raw_sum = dict(getattr(summarization, "raw_output", None) or {}) if summarization else {}
    short_sum = (getattr(summarization, "short_summary", None) or "Summary unavailable.") if summarization else "Summary unavailable."
    detailed_sum = (getattr(summarization, "detailed_summary", None) or "Detailed summary unavailable.") if summarization else "Detailed summary unavailable."

    contributions = getattr(summarization, "key_contributions", None) or [] if summarization else []
    limitations = getattr(summarization, "limitations", None) or [] if summarization else []
    research_problem = raw_sum.get("research_problem") or []
    proposed_method = raw_sum.get("proposed_methodology") or []
    major_findings = raw_sum.get("major_findings") or []
    future_dirs = raw_sum.get("future_directions") or []

    # Group top unique entities by type
    ent_rows_html = []
    seen_ent = set()
    for e in entities:
        key = (e.entity_type, e.entity_text.lower())
        if key in seen_ent:
            continue
        seen_ent.add(key)
        ent_rows_html.append(
            f"<tr><td>{_esc(e.entity_text)}</td><td>{_esc(e.entity_type)}</td>"
            f"<td>{round(float(e.confidence) * 100)}%</td><td>p.{e.page_number or 1}</td></tr>"
        )
        if len(ent_rows_html) >= 35:
            break

    rel_rows_html = []
    seen_rel = set()
    for r in relations:
        subj = r.subject_entity.entity_text if getattr(r, "subject_entity", None) else ""
        obj = r.object_entity.entity_text if getattr(r, "object_entity", None) else ""
        if not subj or not obj:
            continue
        rkey = (subj.lower(), r.relation_type, obj.lower())
        if rkey in seen_rel:
            continue
        seen_rel.add(rkey)
        rel_rows_html.append(
            f"<tr><td>{_esc(subj)}</td><td><strong>{_esc(r.relation_type)}</strong></td>"
            f"<td>{_esc(obj)}</td><td>{round(float(r.confidence) * 100)}%</td></tr>"
        )
        if len(rel_rows_html) >= 25:
            break

    sec_rows_html = [
        f"<li><strong>{_esc(s.section_name)}</strong> <span class='meta'>({ _esc(s.section_type) } • ~{s.token_count} tokens • p.{s.start_page or 1})</span></li>"
        for s in sorted(sections, key=lambda x: x.order_index)[:15]
    ]

    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    html_doc = f"""
    <html>
    <head>
      <style>
        body {{ font-family: sans-serif; font-size: 10pt; color: #0f172a; line-height: 1.45; }}
        .header {{ border-bottom: 2px solid #0284c7; padding-bottom: 10px; margin-bottom: 14px; }}
        .brand {{ font-size: 9pt; color: #0284c7; font-weight: bold; text-transform: uppercase; letter-spacing: 0.8px; }}
        h1 {{ font-size: 16pt; color: #0f172a; margin: 4px 0 8px 0; }}
        h2 {{ font-size: 12pt; color: #0369a1; border-bottom: 1px solid #cbd5e1; padding-bottom: 3px; margin-top: 14px; margin-bottom: 6px; }}
        h3 {{ font-size: 10.5pt; color: #1e293b; margin: 10px 0 4px 0; }}
        .meta-box {{ background-color: #f8fafc; border: 1px solid #e2e8f0; padding: 8px 10px; border-radius: 6px; font-size: 9pt; }}
        .meta {{ font-size: 8.5pt; color: #475569; }}
        .muted {{ font-size: 9pt; color: #64748b; font-style: italic; }}
        ul {{ margin: 4px 0 8px 16px; padding: 0; }}
        li {{ margin-bottom: 5px; }}
        table {{ width: 100%; border-collapse: collapse; margin-top: 6px; font-size: 8.5pt; }}
        th {{ background-color: #e0f2fe; color: #0c4a6e; text-align: left; padding: 5px 6px; border: 1px solid #bae6fd; }}
        td {{ padding: 4px 6px; border: 1px solid #e2e8f0; }}
      </style>
    </head>
    <body>
      <div class="header">
        <div class="brand">Looma ResearchLens — Scientific Intelligence Report ({_esc(generated_at)})</div>
        <h1>{_esc(title)}</h1>
        <div class="meta-box">
          <b>Title Source:</b> {_esc(title_source)} &nbsp;|&nbsp;
          <b>Authors:</b> {_esc(authors)} &nbsp;|&nbsp;
          <b>Year:</b> {_esc(year)}<br/>
          <b>DOI:</b> {_esc(doi)} &nbsp;|&nbsp;
          <b>Venue:</b> {_esc(venue)} &nbsp;|&nbsp;
          <b>Keywords:</b> {_esc(keywords)}
        </div>
      </div>

      <h2>1. Research Domain Classification (Model 1 — SciBERT)</h2>
      <div class="meta-box">
        <b>Primary Domain:</b> {_esc(cls_label)} ({_esc(cls_conf)}, {_esc(cls_cal)}, T={_esc(cls_temp)})<br/>
        <b>Multi-Label / Cross-Disciplinary Domains:</b> {_esc(multi_domains)}
      </div>

      <h2>2. Executive &amp; Structured Scientific Summary (Model 3)</h2>
      <h3>Short Summary (TL;DR)</h3>
      <p>{_esc(short_sum)}</p>
      <h3>Detailed Section-Synthesized Summary</h3>
      <p>{_esc(detailed_sum)}</p>

      <h3>Research Problem &amp; Motivation</h3>
      {_render_items_list(research_problem, "No explicit research problem span extracted.")}

      <h3>Proposed Methodology</h3>
      {_render_items_list(proposed_method, "No explicit methodology summary span extracted.")}

      <h3>Major Findings</h3>
      {_render_items_list(major_findings, "No explicit major findings detected in the provided text.")}

      <h3>Key Contributions</h3>
      {_render_items_list(contributions, "No explicit contributions detected in the provided excerpt.")}

      <h3>Supported Limitations</h3>
      {_render_items_list(limitations, "No explicit limitations identified in the provided text.")}

      <h3>Future Research Directions</h3>
      {_render_items_list(future_dirs, "No explicit future work directions detected.")}

      <h2>3. Extracted Scientific Entities (Model 2 — SciBERT NER)</h2>
      {("<table><tr><th>Entity</th><th>Type</th><th>Confidence</th><th>Page</th></tr>" + "".join(ent_rows_html) + "</table>") if ent_rows_html else "<p class='muted'>No entities extracted.</p>"}

      <h2>4. Validated Scientific Relations (Knowledge Graph Triples)</h2>
      {("<table><tr><th>Subject</th><th>Relation</th><th>Object</th><th>Confidence</th></tr>" + "".join(rel_rows_html) + "</table>") if rel_rows_html else "<p class='muted'>No cross-entity relations detected.</p>"}

      <h2>5. Detected Document Sections ({len(sections)} Sections)</h2>
      {("<ul>" + "".join(sec_rows_html) + "</ul>") if sec_rows_html else "<p class='muted'>No structured sections detected.</p>"}
    </body>
    </html>
    """

    buf = io.BytesIO()
    story = fitz.Story(html=html_doc)
    writer = fitz.DocumentWriter(buf)
    mediabox = fitz.paper_rect("letter")
    where = mediabox + (36, 36, -36, -36)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device, None)
        writer.end_page()
    writer.close()
    return buf.getvalue()
