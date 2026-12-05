"""Evidence-grounded Research Knowledge Graph builder and multi-paper aggregator."""

from collections import defaultdict
import re
from typing import Any, Dict, List, Optional

import networkx as nx
from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.database.models import (
    PaperMetadata,
    ResearchGraph,
    ResearchPaper,
    ScientificEntity,
    ScientificRelation,
)
from app.utils.text_utils import normalize_entity_name

ENTITY_TYPE_TO_NODE_TYPE = {
    "Method": "Method",
    "Task": "Task",
    "Metric": "Metric",
    "Material": "Dataset",
    "OtherScientificTerm": "Concept",
    "Generic": "Concept",
}

RELATION_TYPE_LABELS = {
    "USED-FOR": "used_for",
    "FEATURE-OF": "feature_of",
    "HYPONYM-OF": "hyponym_of",
    "PART-OF": "part_of",
    "COMPARE": "compared_with",
    "CONJUNCTION": "related_to",
    "EVALUATED-WITH": "evaluated_with",
}

MAX_NODES_PER_PAPER = 28
MIN_ENTITY_CONFIDENCE = 0.42


def _canonicalize_label(raw_text: str, normalized: str) -> str:
    """Merge trivial plural/singular variants while preserving acronyms."""
    norm = (normalized or normalize_entity_name(raw_text)).strip()
    words = norm.split()
    if len(words) >= 1 and len(words[-1]) > 4 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        if not raw_text.isupper():
            words[-1] = words[-1][:-1]
    return " ".join(words)


def _node_key(node_type: str, normalized_label: str) -> str:
    """Typed canonical key prevents accidentally merging unrelated entity categories."""
    return f"{node_type.lower()}::{normalized_label}"


def build_paper_graph_payload(
    paper: ResearchPaper,
    metadata: Optional[PaperMetadata],
    entities: List[ScientificEntity],
    relations: List[ScientificRelation],
    predicted_domain: Optional[str] = None,
) -> Dict[str, Any]:
    """Build a clean, deduplicated, evidence-grounded paper Knowledge Graph."""
    G = nx.DiGraph()
    paper_node_id = f"paper::{paper.id}"
    paper_title = (metadata.title if metadata and metadata.title else paper.title) or paper.filename

    G.add_node(
        paper_node_id,
        id=paper_node_id,
        label=paper_title,
        normalized_label=paper_title.lower(),
        node_type="Paper",
        confidence=1.0,
        paper_ids=[paper.id],
        paper_titles=[paper_title],
        mention_count=1,
        source_sentences=[],
        page_numbers=[1] if paper.page_count else [],
        metadata={
            "paper_id": paper.id,
            "year": metadata.publication_year if metadata else None,
            "doi": metadata.doi if metadata else None,
            "domain": predicted_domain,
        },
    )

    if metadata and metadata.authors:
        for author in metadata.authors[:6]:
            norm_auth = normalize_entity_name(author)
            if not norm_auth or len(norm_auth) < 3 or any(ch.isdigit() for ch in norm_auth):
                continue
            auth_id = _node_key("Author", norm_auth)
            if auth_id not in G:
                G.add_node(
                    auth_id,
                    id=auth_id,
                    label=author,
                    normalized_label=norm_auth,
                    node_type="Author",
                    confidence=0.95,
                    paper_ids=[paper.id],
                    paper_titles=[paper_title],
                    mention_count=1,
                    source_sentences=[f"Extracted from document metadata/header of '{paper_title}'."],
                    page_numbers=[1],
                    metadata={"source": "document_metadata"},
                )
            G.add_edge(
                auth_id,
                paper_node_id,
                id=f"edge::{auth_id}->authored->{paper_node_id}",
                source=auth_id,
                target=paper_node_id,
                relation_type="authored",
                confidence=0.95,
                source_sentence=f"Document metadata lists '{author}' as an author of '{paper_title}'.",
                paper_id=paper.id,
                paper_title=paper_title,
                page_number=1,
            )

    entity_id_to_node_id: Dict[str, str] = {}
    node_buckets: Dict[str, Dict[str, Any]] = {}

    # Pre-resolve Concept duplicates when a more specific type (Method/Task/Dataset/Metric) exists for the same normalized label
    specific_type_by_norm: Dict[str, str] = {}
    type_priority = {"Method": 4, "Task": 3, "Dataset": 2, "Metric": 1, "Concept": 0}
    for ent in entities:
        if ent.confidence < MIN_ENTITY_CONFIDENCE:
            continue
        ntype = ENTITY_TYPE_TO_NODE_TYPE.get(ent.entity_type, "Concept")
        norm = _canonicalize_label(ent.entity_text, ent.normalized_text)
        if not norm or len(norm) < 2:
            continue
        if ntype != "Concept":
            prev_t = specific_type_by_norm.get(norm)
            if prev_t is None or type_priority.get(ntype, 0) > type_priority.get(prev_t, 0):
                specific_type_by_norm[norm] = ntype

    for ent in entities:
        if ent.confidence < MIN_ENTITY_CONFIDENCE:
            continue
        node_type = ENTITY_TYPE_TO_NODE_TYPE.get(ent.entity_type, "Concept")
        norm = _canonicalize_label(ent.entity_text, ent.normalized_text)
        if not norm or len(norm) < 2 or re.fullmatch(r"[\d.,%+\-]+", norm):
            continue
        if node_type == "Concept" and norm in specific_type_by_norm:
            node_type = specific_type_by_norm[norm]
        nid = _node_key(node_type, norm)
        entity_id_to_node_id[ent.id] = nid

        if nid not in node_buckets:
            node_buckets[nid] = {
                "id": nid,
                "label": ent.entity_text,
                "normalized_label": norm,
                "node_type": node_type,
                "confidences": [ent.confidence],
                "mention_count": 1,
                "source_sentences": [ent.source_sentence],
                "page_numbers": [ent.page_number] if ent.page_number else [],
                "raw_types": {ent.entity_type},
                "first_sentence": ent.source_sentence,
                "first_page": ent.page_number,
                "relation_degree": 0,
            }
        else:
            b = node_buckets[nid]
            # Prefer clean title-cased / acronym form if longer or capitalized
            if len(ent.entity_text) > len(b["label"]) and len(ent.entity_text) <= 45:
                b["label"] = ent.entity_text
            b["confidences"].append(ent.confidence)
            b["mention_count"] += 1
            if ent.source_sentence not in b["source_sentences"] and len(b["source_sentences"]) < 6:
                b["source_sentences"].append(ent.source_sentence)
            if ent.page_number and ent.page_number not in b["page_numbers"]:
                b["page_numbers"].append(ent.page_number)
            b["raw_types"].add(ent.entity_type)

    # Track relation degrees so connected entities are always prioritized
    valid_rel_edges: List[Dict[str, Any]] = []
    seen_edges = set()
    for rel in relations:
        src_nid = entity_id_to_node_id.get(rel.subject_entity_id)
        tgt_nid = entity_id_to_node_id.get(rel.object_entity_id)
        if not src_nid or not tgt_nid or src_nid == tgt_nid:
            continue
        rel_label = RELATION_TYPE_LABELS.get(rel.relation_type, rel.relation_type.lower())
        dedup_key = (src_nid, rel_label, tgt_nid)
        if dedup_key in seen_edges:
            continue
        seen_edges.add(dedup_key)
        node_buckets[src_nid]["relation_degree"] += 1
        node_buckets[tgt_nid]["relation_degree"] += 1
        valid_rel_edges.append(
            {
                "id": f"edge::{rel.id}",
                "source": src_nid,
                "target": tgt_nid,
                "relation_type": rel_label,
                "confidence": round(float(rel.confidence), 4),
                "source_sentence": rel.source_sentence,
                "paper_id": paper.id,
                "paper_title": paper_title,
                "page_number": rel.page_number,
            }
        )

    # Contextual pruning: remove unlinked single-word lowercase Concept fragments that lack compound/acronym specificity
    filtered_buckets = [
        b
        for b in node_buckets.values()
        if not (
            b["node_type"] == "Concept"
            and b["relation_degree"] == 0
            and len(b["label"].split()) == 1
            and b["label"].islower()
            and "-" not in b["label"]
        )
    ]

    # Rank nodes by relation degree + mention frequency + confidence to prevent hub flooding
    ranked_buckets = sorted(
        filtered_buckets,
        key=lambda b: (
            b["relation_degree"] * 4.0
            + b["mention_count"] * (sum(b["confidences"]) / len(b["confidences"]))
            + (1.5 if b["node_type"] in {"Method", "Task", "Dataset", "Metric"} else 0.0)
        ),
        reverse=True,
    )
    selected_buckets = ranked_buckets[:MAX_NODES_PER_PAPER]
    selected_nids = {b["id"] for b in selected_buckets}

    for b in selected_buckets:
        nid = b["id"]
        avg_conf = round(sum(b["confidences"]) / len(b["confidences"]), 4)
        G.add_node(
            nid,
            id=nid,
            label=b["label"],
            normalized_label=b["normalized_label"],
            node_type=b["node_type"],
            confidence=avg_conf,
            paper_ids=[paper.id],
            paper_titles=[paper_title],
            mention_count=b["mention_count"],
            source_sentences=b["source_sentences"],
            page_numbers=sorted(b["page_numbers"]),
            metadata={"scierc_types": sorted(b["raw_types"])},
        )
        paper_rel = "proposes" if b["node_type"] == "Method" else "discusses"
        G.add_edge(
            paper_node_id,
            nid,
            id=f"edge::{paper_node_id}->{paper_rel}->{nid}",
            source=paper_node_id,
            target=nid,
            relation_type=paper_rel,
            confidence=avg_conf,
            source_sentence=b["first_sentence"],
            paper_id=paper.id,
            paper_title=paper_title,
            page_number=b["first_page"],
        )

    for edge in valid_rel_edges:
        if edge["source"] in selected_nids and edge["target"] in selected_nids:
            G.add_edge(edge["source"], edge["target"], **edge)

    nodes = [dict(data) for _, data in G.nodes(data=True)]
    edges = [dict(data) for _, _, data in G.edges(data=True)]
    entity_types = sorted({n["node_type"] for n in nodes})
    relation_types = sorted({e["relation_type"] for e in edges})

    return {
        "scope": "paper",
        "paper_id": paper.id,
        "node_count": len(nodes),
        "edge_count": len(edges),
        "entity_types": entity_types,
        "relation_types": relation_types,
        "papers": [{"id": paper.id, "title": paper_title}],
        "nodes": nodes,
        "edges": edges,
    }


async def build_global_graph_from_db(
    db: AsyncSession, paper_ids: Optional[List[str]] = None
) -> Dict[str, Any]:
    """Merge paper-level graphs safely across multiple papers preserving provenance."""
    stmt = select(ResearchGraph).where(ResearchGraph.scope == "paper")
    if paper_ids:
        stmt = stmt.where(ResearchGraph.paper_id.in_(paper_ids))
    paper_graphs = (await db.execute(stmt)).scalars().all()

    merged_nodes: Dict[str, Dict[str, Any]] = {}
    merged_edges: List[Dict[str, Any]] = []
    seen_edge_keys = set()
    papers_map: Dict[str, str] = {}

    for pg in paper_graphs:
        payload = pg.graph_json or {}
        for p_info in payload.get("papers", []):
            papers_map[p_info["id"]] = p_info["title"]

        for node in payload.get("nodes", []):
            nid = node["id"]
            if nid not in merged_nodes:
                merged_nodes[nid] = {
                    **node,
                    "paper_ids": list(node.get("paper_ids", [])),
                    "paper_titles": list(node.get("paper_titles", [])),
                    "source_sentences": list(node.get("source_sentences", [])),
                    "page_numbers": list(node.get("page_numbers", [])),
                }
            else:
                existing = merged_nodes[nid]
                existing["mention_count"] += node.get("mention_count", 1)
                for pid in node.get("paper_ids", []):
                    if pid not in existing["paper_ids"]:
                        existing["paper_ids"].append(pid)
                for ptitle in node.get("paper_titles", []):
                    if ptitle not in existing["paper_titles"]:
                        existing["paper_titles"].append(ptitle)
                for sent in node.get("source_sentences", []):
                    if sent not in existing["source_sentences"] and len(existing["source_sentences"]) < 10:
                        existing["source_sentences"].append(sent)
                for pg_num in node.get("page_numbers", []):
                    if pg_num not in existing["page_numbers"]:
                        existing["page_numbers"].append(pg_num)
                if node.get("confidence") is not None and existing.get("confidence") is not None:
                    existing["confidence"] = round(
                        (existing["confidence"] + node["confidence"]) / 2.0, 4
                    )

        for edge in payload.get("edges", []):
            ekey = (edge["source"], edge["relation_type"], edge["target"], edge["paper_id"])
            if ekey not in seen_edge_keys:
                seen_edge_keys.add(ekey)
                merged_edges.append(edge)

    nodes_list = list(merged_nodes.values())
    domains_list = sorted(
        {
            str(n.get("metadata", {}).get("domain"))
            for n in nodes_list
            if n.get("node_type") == "Paper" and n.get("metadata", {}).get("domain")
        }
    )
    return {
        "scope": "global",
        "paper_id": None,
        "node_count": len(nodes_list),
        "edge_count": len(merged_edges),
        "entity_types": sorted({n["node_type"] for n in nodes_list}),
        "relation_types": sorted({e["relation_type"] for e in merged_edges}),
        "domains": domains_list,
        "papers": [{"id": pid, "title": t} for pid, t in papers_map.items()],
        "nodes": nodes_list,
        "edges": merged_edges,
    }


def filter_graph_payload(
    payload: Dict[str, Any],
    entity_type: Optional[str] = None,
    relation_type: Optional[str] = None,
    search: Optional[str] = None,
    min_entity_confidence: Optional[float] = None,
    min_relation_confidence: Optional[float] = None,
    hide_concepts: bool = False,
    domain: Optional[str] = None,
) -> Dict[str, Any]:
    """Filter nodes and edges cleanly while preserving graph consistency."""
    nodes = list(payload.get("nodes", []))
    edges = list(payload.get("edges", []))

    if domain:
        dom_l = domain.strip().lower()
        matching_paper_ids = {
            n.get("metadata", {}).get("paper_id")
            for n in nodes
            if n.get("node_type") == "Paper"
            and str(n.get("metadata", {}).get("domain", "")).lower() == dom_l
        }
        nodes = [
            n for n in nodes
            if any(pid in matching_paper_ids for pid in n.get("paper_ids", []))
        ]

    if hide_concepts:
        nodes = [n for n in nodes if n.get("node_type") != "Concept"]

    if min_entity_confidence is not None:
        nodes = [
            n for n in nodes
            if n.get("node_type") in {"Paper", "Author"}
            or (n.get("confidence") is not None and float(n["confidence"]) >= min_entity_confidence)
        ]

    if entity_type:
        etype_l = entity_type.strip().lower()
        nodes = [n for n in nodes if n["node_type"].lower() == etype_l]

    if search:
        q = search.strip().lower()
        matched_ids = {
            n["id"]
            for n in nodes
            if q in n["label"].lower() or q in n.get("normalized_label", "").lower()
        }
        neighbor_ids = set(matched_ids)
        for e in edges:
            if e["source"] in matched_ids:
                neighbor_ids.add(e["target"])
            if e["target"] in matched_ids:
                neighbor_ids.add(e["source"])
        nodes = [n for n in nodes if n["id"] in neighbor_ids]

    valid_node_ids = {n["id"] for n in nodes}
    edges = [
        e for e in edges if e["source"] in valid_node_ids and e["target"] in valid_node_ids
    ]

    if min_relation_confidence is not None:
        edges = [
            e for e in edges
            if float(e.get("confidence", 0.0)) >= min_relation_confidence
        ]

    if relation_type:
        rtype_l = relation_type.strip().lower()
        edges = [e for e in edges if e["relation_type"].lower() == rtype_l]
        connected_ids = {e["source"] for e in edges} | {e["target"] for e in edges}
        nodes = [n for n in nodes if n["id"] in connected_ids]

    domains_list = payload.get("domains") or sorted(
        {
            str(n.get("metadata", {}).get("domain"))
            for n in payload.get("nodes", [])
            if n.get("node_type") == "Paper" and n.get("metadata", {}).get("domain")
        }
    )

    return {
        "scope": payload.get("scope", "paper"),
        "paper_id": payload.get("paper_id"),
        "node_count": len(nodes),
        "edge_count": len(edges),
        "entity_types": payload.get("entity_types", []),
        "relation_types": payload.get("relation_types", []),
        "domains": domains_list,
        "papers": payload.get("papers", []),
        "nodes": nodes,
        "edges": edges,
    }


async def persist_paper_and_global_graphs(
    db: AsyncSession, paper_id: str, paper_graph_payload: Dict[str, Any]
) -> None:
    """Save paper graph and refresh cached global graph in DB."""
    await db.execute(
        delete(ResearchGraph).where(
            ResearchGraph.paper_id == paper_id, ResearchGraph.scope == "paper"
        )
    )
    db.add(
        ResearchGraph(
            paper_id=paper_id,
            scope="paper",
            node_count=paper_graph_payload["node_count"],
            edge_count=paper_graph_payload["edge_count"],
            graph_json=paper_graph_payload,
        )
    )
    await db.flush()

    global_payload = await build_global_graph_from_db(db)
    await db.execute(delete(ResearchGraph).where(ResearchGraph.scope == "global"))
    db.add(
        ResearchGraph(
            paper_id=None,
            scope="global",
            node_count=global_payload["node_count"],
            edge_count=global_payload["edge_count"],
            graph_json=global_payload,
        )
    )
