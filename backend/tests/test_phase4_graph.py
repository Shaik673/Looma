"""Phase 4 tests: Evidence-grounded Knowledge Graph construction, multi-paper merging, and filtering."""

import pytest

from app.database.models import PaperMetadata, ResearchPaper, ScientificEntity, ScientificRelation
from app.graph.builder import (
    build_paper_graph_payload,
    filter_graph_payload,
    persist_paper_and_global_graphs,
)
from app.database.session import AsyncSessionLocal


def test_paper_graph_construction_and_type_safe_merging():
    paper = ResearchPaper(
        id="p1",
        title="SciBERT: A Pretrained Language Model for Scientific Text",
        filename="scibert.pdf",
        page_count=8,
    )
    meta = PaperMetadata(
        paper_id="p1",
        title="SciBERT: A Pretrained Language Model for Scientific Text",
        authors=["Iz Beltagy", "Kyle Lo"],
        publication_year=2019,
        doi="10.18653/v1/D19-1371",
    )
    e1 = ScientificEntity(
        id="e1",
        paper_id="p1",
        entity_text="SciBERT",
        normalized_text="scibert",
        entity_type="Method",
        source_sentence="We introduce SciBERT evaluated on SciERC.",
        page_number=1,
        confidence=0.94,
    )
    e2 = ScientificEntity(
        id="e2",
        paper_id="p1",
        entity_text="SciERC",
        normalized_text="scierc",
        entity_type="Material",
        source_sentence="We introduce SciBERT evaluated on SciERC.",
        page_number=1,
        confidence=0.91,
    )
    # Same normalized string as e2 ("f1"), different entity_type -> must stay distinct if typed differently
    e3 = ScientificEntity(
        id="e3",
        paper_id="p1",
        entity_text="F1",
        normalized_text="f1",
        entity_type="Metric",
        source_sentence="SciBERT achieves 71.4 F1 on relation extraction.",
        page_number=2,
        confidence=0.89,
    )
    e4 = ScientificEntity(
        id="e4",
        paper_id="p1",
        entity_text="F1",
        normalized_text="f1",
        entity_type="Task",
        source_sentence="F1 task formulation.",
        page_number=2,
        confidence=0.75,
    )
    rel = ScientificRelation(
        id="r1",
        paper_id="p1",
        subject_entity_id="e1",
        object_entity_id="e2",
        relation_type="EVALUATED-WITH",
        source_sentence="We introduce SciBERT evaluated on SciERC.",
        page_number=1,
        confidence=0.88,
    )

    graph = build_paper_graph_payload(
        paper=paper,
        metadata=meta,
        entities=[e1, e2, e3, e4],
        relations=[rel],
        predicted_domain="Natural Language Processing",
    )

    node_ids = {n["id"] for n in graph["nodes"]}
    assert "paper::p1" in node_ids
    assert "method::scibert" in node_ids
    assert "dataset::scierc" in node_ids
    assert "metric::f1" in node_ids
    assert "task::f1" in node_ids  # Different type NOT merged!

    # Check source sentence provenance on relation edge
    rel_edges = [e for e in graph["edges"] if e["relation_type"] == "evaluated_with"]
    assert len(rel_edges) == 1
    assert rel_edges[0]["source_sentence"] == "We introduce SciBERT evaluated on SciERC."
    assert rel_edges[0]["confidence"] == 0.88

    # Check filtering
    filtered = filter_graph_payload(graph, search="SciBERT")
    assert any(n["id"] == "method::scibert" for n in filtered["nodes"])


@pytest.mark.asyncio
async def test_multi_paper_global_graph_merge(client):
    async with AsyncSessionLocal() as db:
        for pid, title in [("gp1", "Paper One"), ("gp2", "Paper Two")]:
            p = ResearchPaper(id=pid, title=title, filename=f"{pid}.pdf", page_count=4, status="completed")
            db.add(p)
            await db.flush()
            ent = ScientificEntity(
                id=f"ent_{pid}",
                paper_id=pid,
                entity_text="Transformer",
                normalized_text="transformer",
                entity_type="Method",
                source_sentence=f"{title} uses Transformer.",
                page_number=1,
                confidence=0.9,
            )
            db.add(ent)
            await db.flush()
            pg = build_paper_graph_payload(p, None, [ent], [], "Machine Learning")
            await persist_paper_and_global_graphs(db, pid, pg)
        await db.commit()

    resp = await client.get("/api/v1/graph/global?paper_ids=gp1,gp2")
    assert resp.status_code == 200
    gdata = resp.json()
    transformer_nodes = [n for n in gdata["nodes"] if n["id"] == "method::transformer"]
    assert len(transformer_nodes) == 1
    assert {"gp1", "gp2"}.issubset(set(transformer_nodes[0]["paper_ids"]))
    assert transformer_nodes[0]["mention_count"] >= 2
