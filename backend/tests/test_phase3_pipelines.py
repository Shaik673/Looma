"""Phase 3 tests: Real SciBERT & T5-small inference pipelines and model registry endpoints."""

import pytest

from app.pipelines.classification_pipeline import get_classification_pipeline
from app.pipelines.entity_relation_pipeline import get_entity_relation_pipeline
from app.pipelines.summarization_pipeline import get_summarization_pipeline
from app.services.document_processor import process_plain_text


SAMPLE_PAPER_TEXT = """
SciGraph: Neural Scientific Entity and Relation Extraction
Alice Researcher, Bob Scientist

Abstract
We propose SciGraph, a deep learning framework based on SciBERT for scientific named entity recognition and relation extraction.
SciGraph is evaluated on the SciERC benchmark and achieves 71.4% F1 score on relation extraction, outperforming DyGIE++.

1. Introduction
Automated extraction of scientific methods, tasks, datasets, and evaluation metrics is crucial for literature understanding.
Natural language processing models pretrained on scientific corpora provide strong contextual representations.

2. Methodology
Our architecture encodes scientific sentences using SciBERT and inserts entity markers around candidate entity spans.
A linear classification head predicts semantic relations such as USED-FOR and EVALUATED-WITH.

3. Conclusion
SciGraph demonstrates strong accuracy on scientific abstracts.
A limitation of our current approach is reduced recall on long-distance cross-sentence coreference chains.
"""


def test_model1_classification_inference():
    pipe = get_classification_pipeline()
    res = pipe.predict(
        "SciBERT: A Pretrained Language Model for Scientific Text. "
        "We train a transformer language model on scientific NLP corpora and evaluate on named entity recognition and relation extraction."
    )
    assert res["predicted_label"]
    assert 0.0 <= res["confidence"] <= 1.0
    assert len(res["top_predictions"]) == 3
    assert abs(sum(res["probability_distribution"].values()) - 1.0) < 0.02
    assert res["model_status"] in {"fine_tuned", "pretrained_dev"}


def test_model2_entity_relation_inference():
    pipe = get_entity_relation_pipeline()
    doc = process_plain_text(SAMPLE_PAPER_TEXT, title="SciGraph")

    class DummySection:
        def __init__(self, idx, sec):
            self.id = f"sec_{idx}"
            self.section_name = sec.section_name
            self.section_type = sec.section_type
            self.order_index = sec.order_index
            self.start_page = sec.start_page
            self.content = sec.content

    sections = [DummySection(i, s) for i, s in enumerate(doc.sections)]
    res = pipe.extract_from_document(doc, sections)
    assert res["model_status"] in {"fine_tuned", "pretrained_dev"}
    assert isinstance(res["entities"], list)
    assert isinstance(res["relations"], list)
    for ent in res["entities"]:
        assert ent["source_sentence"]
        assert 0.0 <= ent["confidence"] <= 1.0
    for rel in res["relations"]:
        assert rel["source_sentence"]
        assert 0.0 <= rel["confidence"] <= 1.0


def test_model3_summarization_inference():
    pipe = get_summarization_pipeline()
    doc = process_plain_text(SAMPLE_PAPER_TEXT, title="SciGraph")
    res = pipe.summarize_document(doc)
    assert res["model_status"] in {"fine_tuned", "pretrained_dev"}
    assert len(res["short_summary"]) > 10
    assert len(res["detailed_summary"]) > 10
    assert isinstance(res["key_contributions"], list)
    assert isinstance(res["limitations"], list)
    assert any(item["provenance"] in {"source_grounded", "Directly Extracted"} for item in res["limitations"])


@pytest.mark.asyncio
async def test_models_status_and_metrics_endpoints(client):
    st_resp = await client.get("/api/v1/models/status")
    assert st_resp.status_code == 200
    items = st_resp.json()
    assert len(items) == 3
    keys = {i["model_key"] for i in items}
    assert keys == {"classification", "entity_relation", "summarization"}

    m_resp = await client.get("/api/v1/models/metrics")
    assert m_resp.status_code == 200
    m_items = m_resp.json()
    assert len(m_items) == 3
