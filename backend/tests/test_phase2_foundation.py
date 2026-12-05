"""Phase 2 tests: FastAPI health, PDF/text ingestion, section detection, and persistence."""

from pathlib import Path
import tempfile

import fitz
import pytest

from app.services.document_processor import (
    DocumentExtractionError,
    process_pdf_file,
    process_plain_text,
)


def _create_sample_scientific_pdf(path: Path) -> None:
    doc = fitz.open()
    page1 = doc.new_page()
    page1.insert_textbox(
        fitz.Rect(50, 50, 540, 760),
        "SciGraph: Neural Information Extraction for Scientific Literature\n"
        "Alice Researcher, Bob Scientist\n\n"
        "Abstract\n"
        "We propose SciGraph, a transformer-based framework for scientific entity and relation extraction. "
        "Our method uses SciBERT evaluated on the SciERC benchmark and achieves 71.4% F1 score.\n\n"
        "1. Introduction\n"
        "Understanding scientific publications requires structured extraction of methods, tasks, and metrics. "
        "Previous rule-based systems struggle on complex multi-clause sentences.\n",
        fontsize=11,
    )
    page2 = doc.new_page()
    page2.insert_textbox(
        fitz.Rect(50, 50, 540, 760),
        "2. Methodology\n"
        "SciGraph encodes sentences using SciBERT and applies a relation classifier over entity pairs. "
        "We compare SciGraph with DyGIE++ on the SciERC dataset.\n\n"
        "3. Conclusion\n"
        "Our experiments demonstrate strong scientific relation extraction performance. "
        "A key limitation is reduced recall on cross-sentence coreference chains.\n",
        fontsize=11,
    )
    doc.set_metadata({"title": "SciGraph: Neural Information Extraction for Scientific Literature", "author": "Alice Researcher, Bob Scientist"})
    doc.save(str(path))
    doc.close()


def _create_blank_scanned_pdf(path: Path) -> None:
    doc = fitz.open()
    doc.new_page()
    doc.save(str(path))
    doc.close()


def test_pdf_extraction_and_section_detection():
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "sample_paper.pdf"
        _create_sample_scientific_pdf(pdf_path)

        extracted = process_pdf_file(pdf_path, "Fallback Title")
        assert extracted.page_count == 2
        assert "SciGraph" in extracted.title
        assert "Alice Researcher" in extracted.authors
        assert extracted.abstract is not None and "SciERC" in extracted.abstract
        section_types = [s.section_type for s in extracted.sections]
        assert "abstract" in section_types
        assert "introduction" in section_types
        assert "methodology" in section_types
        assert "conclusion" in section_types


def test_empty_pdf_raises_clear_error():
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "blank.pdf"
        _create_blank_scanned_pdf(pdf_path)
        with pytest.raises(DocumentExtractionError):
            process_pdf_file(pdf_path, "Blank")


def test_plain_text_processing():
    sample = (
        "Attention Is All You Need\n\n"
        "Abstract\n"
        "We propose a new simple network architecture, the Transformer, based solely on attention mechanisms. "
        "Experiments on WMT 2014 English-to-German translation achieve 28.4 BLEU.\n\n"
        "1. Conclusion\n"
        "The Transformer trains significantly faster than recurrent architectures."
    )
    doc = process_plain_text(sample, title="Attention Is All You Need")
    assert doc.title == "Attention Is All You Need"
    assert any(s.section_type == "abstract" for s in doc.sections)


@pytest.mark.asyncio
async def test_health_and_upload_lifecycle(client):
    health = await client.get("/api/v1/health")
    assert health.status_code == 200
    hdata = health.json()
    assert hdata["status"] == "ok"
    assert hdata["database_connected"] is True

    # Invalid upload extension rejected
    bad_resp = await client.post(
        "/api/v1/papers/upload",
        files={"file": ("malware.exe", b"MZ\x90\x00invalid", "application/octet-stream")},
    )
    assert bad_resp.status_code == 400

    # Fake PDF magic bytes rejected
    fake_pdf = await client.post(
        "/api/v1/papers/upload",
        files={"file": ("fake.pdf", b"not actually a pdf file content", "application/pdf")},
    )
    assert fake_pdf.status_code == 400

    # Valid PDF upload
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "valid.pdf"
        _create_sample_scientific_pdf(pdf_path)
        up_resp = await client.post(
            "/api/v1/papers/upload",
            files={"file": ("valid.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
    assert up_resp.status_code == 201
    paper_id = up_resp.json()["paper_id"]

    list_resp = await client.get("/api/v1/papers")
    assert list_resp.status_code == 200
    assert any(p["id"] == paper_id for p in list_resp.json())

    detail_resp = await client.get(f"/api/v1/papers/{paper_id}")
    assert detail_resp.status_code == 200

    del_resp = await client.delete(f"/api/v1/papers/{paper_id}")
    assert del_resp.status_code == 200

    missing_resp = await client.get(f"/api/v1/papers/{paper_id}")
    assert missing_resp.status_code == 404
