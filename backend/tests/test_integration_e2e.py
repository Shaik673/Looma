"""End-to-end integration test: PDF upload -> extraction -> 3 NLP models -> Knowledge Graph -> Library."""

import asyncio
from pathlib import Path
import tempfile

import fitz
import pytest


def _build_e2e_pdf(path: Path) -> None:
    doc = fitz.open()
    p1 = doc.new_page()
    p1.insert_textbox(
        fitz.Rect(50, 50, 540, 760),
        "SciGraph: Deep Relation Extraction in Scientific Literature\n"
        "Alice Researcher, Bob Scientist\n\n"
        "Abstract\n"
        "We propose SciGraph, a neural network method based on SciBERT for scientific entity and relation extraction. "
        "SciGraph is evaluated on the SciERC dataset and achieves 71.4 F1 score, outperforming DyGIE++.\n\n"
        "1. Introduction\n"
        "Extracting structured knowledge from scientific papers enables automated literature synthesis. "
        "Transformer encoders pretrained on scientific papers capture domain terminology accurately.\n\n"
        "2. Conclusion\n"
        "SciGraph demonstrates strong extraction accuracy. A limitation is reduced recall on cross-sentence references.\n",
        fontsize=11,
    )
    doc.set_metadata({"title": "SciGraph: Deep Relation Extraction in Scientific Literature", "author": "Alice Researcher, Bob Scientist"})
    doc.save(str(path))
    doc.close()


@pytest.mark.asyncio
async def test_full_end_to_end_workflow(client):
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "scigraph_e2e.pdf"
        _build_e2e_pdf(pdf_path)

        up = await client.post(
            "/api/v1/papers/upload",
            files={"file": ("scigraph_e2e.pdf", pdf_path.read_bytes(), "application/pdf")},
        )
    assert up.status_code == 201
    paper_id = up.json()["paper_id"]

    an = await client.post("/api/v1/papers/analyze", json={"paper_id": paper_id})
    assert an.status_code == 202

    # Poll until completed (or timeout)
    status = "queued"
    for _ in range(120):
        detail = await client.get(f"/api/v1/papers/{paper_id}")
        assert detail.status_code == 200
        data = detail.json()
        status = data["status"]
        if status in {"completed", "failed", "cancelled"}:
            break
        await asyncio.sleep(0.5)

    assert status == "completed", f"Expected completed, got {status}: {data.get('error_message')}"
    assert data["has_classification"] is True
    assert data["has_summary"] is True
    assert data["has_graph"] is True

    cls_resp = await client.get(f"/api/v1/papers/{paper_id}/classification")
    assert cls_resp.status_code == 200
    assert cls_resp.json()["predicted_label"]

    ent_resp = await client.get(f"/api/v1/papers/{paper_id}/entities")
    assert ent_resp.status_code == 200

    sum_resp = await client.get(f"/api/v1/papers/{paper_id}/summary")
    assert sum_resp.status_code == 200
    assert len(sum_resp.json()["short_summary"]) > 5

    graph_resp = await client.get(f"/api/v1/papers/{paper_id}/graph")
    assert graph_resp.status_code == 200
    assert graph_resp.json()["node_count"] >= 1

    global_resp = await client.get("/api/v1/graph/global")
    assert global_resp.status_code == 200
    assert any(p["id"] == paper_id for p in global_resp.json()["papers"])
