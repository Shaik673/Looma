"""Tests for upgraded Model 2 span/type filtering, Model 3 summary cleaning, section parsing, and KG pruning."""

from pathlib import Path
import tempfile

import fitz
import pytest

from app.database.models import PaperMetadata, ResearchPaper, ScientificEntity, ScientificRelation
from app.graph.builder import build_paper_graph_payload
from app.pipelines.classification_pipeline import get_classification_pipeline
from app.pipelines.entity_relation_pipeline import (
    _clean_and_validate_span,
    _is_relation_type_compatible,
)
from app.pipelines.summarization_pipeline import _clean_summary_text, _jaccard_similarity
from app.services.document_processor import process_pdf_file, process_plain_text


def test_span_postprocessing_and_type_alignment():
    sent = "We propose SciBERT evaluated on the SciERC dataset and achieve 71.4% F1 score."

    # Reject stopwords, reporting verbs, standalone numbers, and misassigned Metric verbs
    assert _clean_and_validate_span(sent, 0, 2, "Method") is None  # "We"
    assert _clean_and_validate_span(sent, 3, 10, "Metric") is None  # "propose"
    assert _clean_and_validate_span(sent, 32, 35, "Concept") is None  # "the"
    assert _clean_and_validate_span(sent, 63, 67, "Metric") is None  # "71.4" without unit or bare number

    # Snap broken subword slice ("SciB" -> "SciBERT") and strip leading determiner
    snapped = _clean_and_validate_span(sent, 11, 15, "Method")
    assert snapped is not None
    assert snapped[0] == "SciBERT"
    assert snapped[3] == "Method"

    det_stripped = _clean_and_validate_span(sent, 32, 42, "Material")  # "the SciERC"
    assert det_stripped is not None
    assert det_stripped[0] == "SciERC"

    # Valid metric with unit/keyword
    metric = _clean_and_validate_span(sent, 69, 77, "Metric")
    assert metric is not None
    assert metric[0] == "F1 score"
    assert metric[3] == "Metric"

    # Reject dangling hyphens, standalone adjectives, and trailing conjunctions/prepositions
    noisy = "We evaluate degree- aware molecular pre training for graph convolutional and learning representations over hits-at-ten and macro-F."
    for frag, etype in [
        ("degree-", "Concept"),
        ("aware", "Concept"),
        ("molecular", "Concept"),
        ("graph convolutional and", "Method"),
        ("learning representations over", "Task"),
    ]:
        s_i = noisy.index(frag)
        assert _clean_and_validate_span(noisy, s_i, s_i + len(frag), etype) is None

    h_i = noisy.index("hits-at-ten")
    hits = _clean_and_validate_span(noisy, h_i, h_i + len("hits-at-ten"), "Metric")
    assert hits is not None and hits[0] == "hits@10"

    m_i = noisy.index("macro-F")
    mf1 = _clean_and_validate_span(noisy, m_i, m_i + len("macro-F"), "Metric")
    assert mf1 is not None and mf1[0] == "macro-F1"


def test_multiparagraph_document_section_splitting():
    multi_para = (
        "Neural Scientific Knowledge Extraction\n\n"
        "This paper investigates automated extraction of scientific concepts from biomedical and NLP publications using transformer encoders.\n\n"
        "Our proposed pipeline combines SciBERT entity recognition with entity-marker relation classification over intra-sentence spans.\n\n"
        "Experiments demonstrate consistent improvements over rule-based baselines across multiple scientific benchmarks."
    )
    doc = process_plain_text(multi_para)
    sec_types = [s.section_type for s in doc.sections]
    assert "abstract" in sec_types
    assert "body" in sec_types
    assert len(doc.sections) >= 3


def test_summary_cleaning_and_deduplication():
    raw = "scibert achieves strong f1 on scierc , and outperforms baselines on nlp tasks however"
    cleaned = _clean_summary_text(raw)
    assert cleaned.startswith("SciBERT")
    assert "F1" in cleaned
    assert "NLP" in cleaned
    assert "SciERC," in cleaned
    assert cleaned.endswith(".")

    sim = _jaccard_similarity(
        "SciBERT achieves strong F1 on SciERC.",
        "SciBERT achieves strong F1 score on SciERC.",
    )
    assert sim > 0.7


def test_graph_deduplication_and_quality_filtering():
    paper = ResearchPaper(id="up1", title="Upgrade Test Paper", filename="up.pdf", page_count=3)
    entities = [
        ScientificEntity(
            id="e1", paper_id="up1", entity_text="neural networks", normalized_text="neural networks",
            entity_type="Method", source_sentence="We use neural networks.", page_number=1, confidence=0.9,
        ),
        ScientificEntity(
            id="e2", paper_id="up1", entity_text="Neural Network", normalized_text="neural network",
            entity_type="Method", source_sentence="Neural Network improves accuracy.", page_number=2, confidence=0.88,
        ),
        ScientificEntity(
            id="e3", paper_id="up1", entity_text="noise", normalized_text="noise",
            entity_type="OtherScientificTerm", source_sentence="Low confidence noise.", page_number=2, confidence=0.2,
        ),
        ScientificEntity(
            id="e4", paper_id="up1", entity_text="link prediction", normalized_text="link prediction",
            entity_type="Task", source_sentence="Link prediction task.", page_number=1, confidence=0.85,
        ),
        ScientificEntity(
            id="e5", paper_id="up1", entity_text="link prediction", normalized_text="link prediction",
            entity_type="OtherScientificTerm", source_sentence="Link prediction concept.", page_number=2, confidence=0.80,
        ),
    ]
    graph = build_paper_graph_payload(paper, None, entities, [], "Machine Learning")
    labels = [n["normalized_label"] for n in graph["nodes"]]
    assert labels.count("neural network") == 1  # Plural & singular merged
    assert labels.count("link prediction") == 1  # Concept merged into Task
    assert "noise" not in labels  # Low confidence filtered
    assert graph["node_count"] == len(graph["nodes"])
    assert graph["edge_count"] == len(graph["edges"])


def test_contextual_modifier_expansion_and_relation_compatibility():
    # Single lowercase word expands to include preceding modifier ("algal mats", "coral cover")
    sent = "Warming oceans increase algal mats and reduce coral cover, while temperatures continue to rise."
    mats_i = sent.index("mats")
    expanded = _clean_and_validate_span(sent, mats_i, mats_i + 4, "OtherScientificTerm")
    assert expanded is not None
    assert expanded[0] == "algal mats"

    # Infinitive verb "to rise" is rejected
    rise_i = sent.index("rise")
    assert _clean_and_validate_span(sent, rise_i, rise_i + 4, "OtherScientificTerm") is None

    # Relation type compatibility
    assert _is_relation_type_compatible("EVALUATED-WITH", "Method", "Material") is True
    assert _is_relation_type_compatible("EVALUATED-WITH", "Method", "Task") is False
    assert _is_relation_type_compatible("COMPARE", "Method", "Method") is True
    assert _is_relation_type_compatible("COMPARE", "Method", "Metric") is False

    # Unlinked single-word lowercase Concept fragments ("velocities", "cover") are pruned contextually in KG
    paper = ResearchPaper(
        id="env1",
        title="Long-Term Impacts of Sea-Level Rise on Coastal Benthic Ecosystems and Algal Mats",
        filename="coastal.pdf",
        page_count=5,
    )
    meta = PaperMetadata(paper_id="env1", title=paper.title, authors=[], publication_year=None, doi=None)
    ents = [
        ScientificEntity(
            id="ce1", paper_id="env1", entity_text="velocities", normalized_text="velocities",
            entity_type="OtherScientificTerm", source_sentence="Flow velocities vary.", page_number=1, confidence=0.82,
        ),
        ScientificEntity(
            id="ce2", paper_id="env1", entity_text="algal mats", normalized_text="algal mats",
            entity_type="OtherScientificTerm", source_sentence="Algal mats expand.", page_number=1, confidence=0.88,
        ),
    ]
    g = build_paper_graph_payload(paper, meta, ents, [], predicted_domain="Environmental & Earth Sciences")
    node_labels = {n["label"] for n in g["nodes"]}
    assert "velocities" not in node_labels
    assert "algal mats" in node_labels
    paper_node = next(n for n in g["nodes"] if n["node_type"] == "Paper")
    assert paper_node["label"] == paper.title
    assert paper_node["metadata"]["domain"] == "Environmental & Earth Sciences"


def test_pdf_metadata_preservation_and_multiblock_sections():
    with tempfile.TemporaryDirectory() as tmp:
        pdf_path = Path(tmp) / "ecology_paper.pdf"
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_textbox(
            fitz.Rect(50, 50, 540, 120),
            "Long-Term Dynamics of Coastal Coral Reefs Under Rising Ocean Temperatures",
            fontsize=15,
        )
        p1.insert_textbox(
            fitz.Rect(50, 140, 540, 260),
            "Since 1998, coral reef ecosystems have experienced unprecedented thermal stress across tropical basins. "
            "Field surveys quantify benthic algal cover and hydrodynamic flow velocities across 120 stations.",
            fontsize=10.5,
        )
        p1.insert_textbox(
            fitz.Rect(50, 280, 540, 420),
            "Satellite remote sensing and acoustic Doppler measurements reveal strong spatial coupling between sea-level rise and habitat degradation.",
            fontsize=10.5,
        )
        doc.save(str(pdf_path))
        doc.close()

        extracted = process_pdf_file(pdf_path, "ecology_paper")
        assert extracted.title == "Long-Term Dynamics of Coastal Coral Reefs Under Rising Ocean Temperatures"
        assert extracted.authors == []  # Body prose must not pollute authors
        assert extracted.publication_year is None  # Body year "1998" must not be mistaken for pub year
        assert len(extracted.sections) >= 2


def test_environmental_domain_classification():
    pipe = get_classification_pipeline()
    res = pipe.predict(
        "Long-Term Dynamics of Coastal Coral Reefs and Algal Mats Under Sea-Level Rise. "
        "We study marine benthic ecosystems, oceanography, coastal hydrology, coral bleaching, "
        "and biodiversity shifts across tropical reefs using field ecological surveys."
    )
    assert res["predicted_label"] == "Environmental & Earth Sciences"
    assert res["confidence"] >= 0.40


def test_heading_not_extracted_as_authors_and_verb_phrase_rejection():
    sample_doc = (
        "Urban Microclimate Cooling Through Canopy Shading\n"
        "Canopy Shading, Decentralized Rainwater Capture\n\n"
        "Abstract\n"
        "Replacing impermeable asphalt roads and concrete walkways with bioswales and subsurface recharge trenches "
        "lowers surface temperatures and supports urban livability and ecological balance."
    )
    doc = process_plain_text(sample_doc)
    assert doc.authors == []  # Section subheading must NOT become Authors

    # Reject verb phrases, participles, and standalone adjectives; keep complete domain noun phrases
    s1 = (
        "Urban infrastructure replaces permeable ground with asphalt roads, elevating afternoon heat, "
        "lowering radiant cooling, watering native plants, and carry oils into bioswales."
    )
    for bad in ("replaces permeable", "elevating afternoon", "lowering radiant", "watering", "native", "carry oils"):
        idx = s1.index(bad)
        assert _clean_and_validate_span(s1, idx, idx + len(bad), "OtherScientificTerm") is None

    for good in ("asphalt roads", "bioswales"):
        idx = s1.index(good)
        res = _clean_and_validate_span(s1, idx, idx + len(good), "OtherScientificTerm")
        assert res is not None and res[0] == good


def test_single_newline_materials_science_paper_end_to_end():
    from app.pipelines.entity_relation_pipeline import get_entity_relation_pipeline
    from app.pipelines.summarization_pipeline import get_summarization_pipeline

    raw_text = (
        "Refractory high-entropy alloys exhibit sluggish atomic diffusion and high thermal stability under extreme mechanical loads.\n"
        "Creep deformation in body-centered cubic refractory alloys is governed by dislocation climb and grain boundary sliding at elevated temperatures.\n"
        "However, interstitial oxygen impurities may stabilize brittle intermetallic phases that degrade fracture toughness."
    )
    doc = process_plain_text(raw_text)
    assert len(doc.sections) >= 2
    assert not doc.title.endswith("diffu")
    assert doc.authors == []

    cls_res = get_classification_pipeline().predict(f"{doc.title}\n\n{doc.full_text}")
    assert cls_res["predicted_label"] == "Materials Science & Engineering"

    class _Sec:
        def __init__(self, i, s):
            self.id = f"s{i}"
            self.section_name = s.section_name
            self.section_type = s.section_type
            self.order_index = s.order_index
            self.start_page = s.start_page
            self.content = s.content

    er_res = get_entity_relation_pipeline().extract_from_document(
        doc, [_Sec(i, s) for i, s in enumerate(doc.sections)]
    )
    assert er_res["model_status"] == "fine_tuned"
    assert len(er_res["entities"]) > 0

    sum_res = get_summarization_pipeline().summarize_document(doc)
    assert sum_res["model_status"] == "fine_tuned"
    for contrib in sum_res["key_contributions"]:
        assert _jaccard_similarity(contrib["text"], sum_res["short_summary"]) < 0.75


def test_colon_subheadings_and_title_preservation():
    text = (
        "Seasonal Hydrology and Denitrification Dynamics in Agricultural Riparian Buffers\n"
        "Soil Saturation, Carbon Supply, Buffer Design\n\n"
        "Soil Saturation, Carbon Supply, and Microbial Activity:\n"
        "Nitrate removal in riparian buffers depends on anaerobic soil zones and dissolved organic carbon availability during spring runoff.\n\n"
        "Buffer Design, Land Management, and Water Quality Trade-Offs:\n"
        "Restoring multi-species vegetated buffers reduces nitrogen loading into adjacent streams without sacrificing crop yield."
    )
    doc = process_plain_text(text)
    assert doc.title == "Seasonal Hydrology and Denitrification Dynamics in Agricultural Riparian Buffers"
    assert doc.authors == []
    sec_names = [s.section_name for s in doc.sections]
    assert "Soil Saturation, Carbon Supply, and Microbial Activity" in sec_names
    assert "Buffer Design, Land Management, and Water Quality Trade-Offs" in sec_names
    # Heading lines must not appear as standalone content blocks
    for sec in doc.sections:
        assert sec.content.strip() != "Soil Saturation, Carbon Supply, and Microbial Activity:"


def test_explicit_metadata_intelligent_title_and_guardrails():
    # 1. Explicit labelled metadata + <150 word guardrail
    labelled = (
        "Title: Graph-Grounded Scientific Literature Synthesis\n"
        "Authors: Jane Doe, John Smith\n"
        "Year: 2025\n"
        "DOI: 10.1145/1234567.8901234\n"
        "Venue: Proceedings of ACL 2025\n"
        "Keywords: Knowledge Graph, SciBERT, Summarization\n"
        "Abstract: We propose a graph-grounded framework for scientific literature analysis."
    )
    doc = process_plain_text(labelled)
    assert doc.title == "Graph-Grounded Scientific Literature Synthesis"
    assert doc.title_source == "extracted"
    assert doc.authors == ["Jane Doe", "John Smith"]
    assert doc.publication_year == 2025
    assert doc.doi == "10.1145/1234567.8901234"
    assert doc.venue == "Proceedings of ACL 2025"
    assert "Knowledge Graph" in doc.keywords
    assert doc.quality_level == "too_short"
    assert any("too short" in w.lower() for w in doc.warnings)

    # 2. Unlabelled prose without explicit title -> AI-generated concise academic title
    unlabelled = (
        "Automated literature intelligence systems often struggle to balance fine-grained entity extraction "
        "with readable high-level synthesis. In this study we present a neural pipeline combining SciBERT "
        "representation learning, entity-marker relation extraction, and abstractive summarization to "
        "construct evidence-grounded research knowledge graphs from scientific manuscripts."
    )
    doc_ai = process_plain_text(unlabelled)
    assert doc_ai.title_source == "ai_generated"
    assert 5 <= len(doc_ai.title.split()) <= 18
    assert "untitled" not in doc_ai.title.lower()


def test_degenerate_summary_detection_and_motivation_vs_limitation():
    from app.pipelines.summarization_pipeline import _is_degenerate_summary, get_summarization_pipeline
    assert _is_degenerate_summary("The input document is a synthesis of the input documents.", "SciBERT improves NER.")
    assert _is_degenerate_summary("short", "Some longer scientific abstract about neural networks.")

    text = (
        "Introduction\n"
        "Automated literature intelligence systems often struggle to balance fine-grained entity extraction "
        "with readable high-level synthesis.\n\n"
        "Methodology\n"
        "We propose a SciBERT-based pipeline and evaluate it on the SciERC benchmark dataset using F1.\n\n"
        "Discussion\n"
        "A limitation of our approach is that relation extraction degrades on multi-sentence coreference chains."
    )
    doc = process_plain_text(text, title="SciBERT Pipeline")
    res = get_summarization_pipeline().summarize_document(doc)
    lim_texts = " ".join(l["text"] for l in res["limitations"]).lower()
    assert "often struggle" not in lim_texts
    assert "multi-sentence coreference" in lim_texts
    assert len(res["research_problem"]) >= 1


def test_structural_noise_filtering_and_graph_confidence_filters():
    from app.pipelines.entity_relation_pipeline import _clean_and_validate_span
    from app.graph.builder import filter_graph_payload

    sent = "The title and body sections of the input documents describe the methodology and relations."
    assert _clean_and_validate_span(sent, 4, 9, "OtherScientificTerm") is None  # "title"
    assert _clean_and_validate_span(sent, 14, 27, "OtherScientificTerm") is None  # "body sections"
    assert _clean_and_validate_span(sent, 35, 50, "OtherScientificTerm") is None  # "input documents"

    sample_graph = {
        "scope": "global",
        "nodes": [
            {"id": "paper::1", "label": "P1", "normalized_label": "p1", "node_type": "Paper", "paper_ids": ["1"], "metadata": {"paper_id": "1", "domain": "NLP"}},
            {"id": "method::scibert", "label": "SciBERT", "normalized_label": "scibert", "node_type": "Method", "confidence": 0.9, "paper_ids": ["1"]},
            {"id": "concept::noise", "label": "graph", "normalized_label": "graph", "node_type": "Concept", "confidence": 0.5, "paper_ids": ["1"]},
        ],
        "edges": [
            {"id": "e1", "source": "method::scibert", "target": "concept::noise", "relation_type": "used_for", "confidence": 0.75},
        ],
    }
    filtered = filter_graph_payload(sample_graph, hide_concepts=True, min_entity_confidence=0.8)
    assert all(n["node_type"] != "Concept" for n in filtered["nodes"])
    assert filtered["edge_count"] == 0


@pytest.mark.asyncio
async def test_per_user_isolation_dashboard_timelines_and_pdf_report(client):
    # Sign up User 1 and upload a paper
    u1_res = await client.post(
        "/api/v1/auth/signup",
        json={"email": "u1@example.com", "full_name": "Researcher One", "password": "Password123!"},
    )
    assert u1_res.status_code == 201
    u1_tok = u1_res.json()["access_token"]
    u1_headers = {"Authorization": f"Bearer {u1_tok}"}

    up_res = await client.post(
        "/api/v1/papers/upload-text",
        json={
            "title": "User One Paper",
            "text": "Title: User One Paper\n\nAbstract\nWe propose a calibrated SciBERT classifier for scientific documents and knowledge graphs.",
        },
        headers=u1_headers,
    )
    assert up_res.status_code == 201
    paper_id = up_res.json()["paper_id"]

    # Download structured PDF report for User 1's paper
    rep_res = await client.get(f"/api/v1/papers/{paper_id}/report", headers=u1_headers)
    assert rep_res.status_code == 200
    assert rep_res.headers["content-type"].startswith("application/pdf")
    assert rep_res.content[:4] == b"%PDF"

    # Sign up User 2 and confirm complete dashboard & library isolation (0 papers, 0 activity)
    u2_res = await client.post(
        "/api/v1/auth/signup",
        json={"email": "u2@example.com", "full_name": "Researcher Two", "password": "Password123!"},
    )
    assert u2_res.status_code == 201
    u2_tok = u2_res.json()["access_token"]
    u2_headers = {"Authorization": f"Bearer {u2_tok}"}

    lib2 = await client.get("/api/v1/papers", headers=u2_headers)
    assert lib2.status_code == 200
    assert lib2.json() == []

    dash2 = await client.get("/api/v1/dashboard/analytics", headers=u2_headers)
    assert dash2.status_code == 200
    d2 = dash2.json()
    assert d2["kpis"]["total_papers"] == 0
    assert d2["recent_activity"] == []
    assert "daily" in d2["timelines"]
    assert "weekly" in d2["timelines"]
    assert "monthly" in d2["timelines"]


def test_pdf_authors_superscripts_and_multipage_doi_extraction():
    from app.services.document_processor import process_pdf_file

    with tempfile.TemporaryDirectory() as tmpdir:
        pdf_path = Path(tmpdir) / "sample_arxiv.pdf"
        doc = fitz.open()
        p1 = doc.new_page()
        p1.insert_text(
            (72, 72),
            "Neural Graph Representations for Scientific Literature\n"
            "Michael Bansal1,2*, A. K. Sharma2, and José García1\n"
            "1Department of Computer Science, Stanford University\n"
            "Abstract\n"
            "We introduce a neural graph framework for scientific knowledge extraction across academic papers.",
        )
        p2 = doc.new_page()
        p2.insert_text(
            (72, 72),
            "2. Conclusion\n"
            "Published in Proceedings of ACL 2025.\n"
            "Available at https://doi.org/10.1145/3539618.3591642",
        )
        doc.save(str(pdf_path))
        doc.close()

        extracted = process_pdf_file(pdf_path, "sample_arxiv")
        assert extracted.title == "Neural Graph Representations for Scientific Literature"
        assert "Michael Bansal" in extracted.authors
        assert "A. K. Sharma" in extracted.authors
        assert "José García" in extracted.authors
        assert extracted.doi == "10.1145/3539618.3591642"


@pytest.mark.asyncio
async def test_dashboard_persists_history_after_session_expiry_and_relogin(client):
    from datetime import datetime, timedelta, timezone
    from sqlalchemy import select
    from app.database.models import UserSession
    from app.database.session import AsyncSessionLocal

    # 1. Signup & upload paper
    signup_res = await client.post(
        "/api/v1/auth/signup",
        json={"email": "persist@example.com", "full_name": "Persist User", "password": "Password123!"},
    )
    assert signup_res.status_code == 201
    tok1 = signup_res.json()["access_token"]

    up_res = await client.post(
        "/api/v1/papers/upload-text",
        json={
            "title": "Persistent Research Paper",
            "text": "Title: Persistent Research Paper\n\nAbstract\nWe evaluate persistent dashboard analytics across 24h session expirations.",
        },
        headers={"Authorization": f"Bearer {tok1}"},
    )
    assert up_res.status_code == 201

    # 2. Expire all sessions for this user in DB (simulating >24h elapsed)
    async with AsyncSessionLocal() as db:
        sessions = (await db.execute(select(UserSession))).scalars().all()
        for s in sessions:
            s.expires_at = datetime.now(timezone.utc) - timedelta(hours=2)
        await db.commit()

    expired_dash = await client.get(
        "/api/v1/dashboard/analytics",
        headers={"Authorization": f"Bearer {tok1}"},
    )
    assert expired_dash.status_code == 401

    # 3. Log in again and verify previous progress & paper history are preserved
    login_res = await client.post(
        "/api/v1/auth/login",
        json={"email": "persist@example.com", "password": "Password123!"},
    )
    assert login_res.status_code == 200
    tok2 = login_res.json()["access_token"]

    dash_after = await client.get(
        "/api/v1/dashboard/analytics",
        headers={"Authorization": f"Bearer {tok2}"},
    )
    assert dash_after.status_code == 200
    payload = dash_after.json()
    assert payload["kpis"]["total_papers"] == 1
    assert len(payload["recent_activity"]) == 1
    assert payload["recent_activity"][0]["title"] == "Persistent Research Paper"
