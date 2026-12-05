"""Canonical label definitions and dataset mappings for Looma's three NLP models."""

from typing import Dict, List, Optional

# ==============================================================================
# MODEL 1: Scientific Research Domain Classification (arXiv Taxonomy Mapping)
# ==============================================================================

DOMAIN_LABELS: List[str] = [
    "Artificial Intelligence",
    "Natural Language Processing",
    "Computer Vision",
    "Machine Learning",
    "Robotics",
    "Software Engineering",
    "Data Mining & IR",
    "Mathematics",
    "Physics",
    "Biomedical Research",
]

DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    "Artificial Intelligence": "Artificial intelligence, reasoning, planning, knowledge representation, multi-agent systems, search heuristics, and autonomous decision making.",
    "Natural Language Processing": "Natural language processing, computational linguistics, machine translation, information extraction, language modeling, question answering, and text summarization.",
    "Computer Vision": "Computer vision, image classification, object detection, semantic segmentation, 3D reconstruction, visual representation learning, and video understanding.",
    "Machine Learning": "Machine learning, deep neural networks, optimization theory, reinforcement learning, representation learning, statistical learning, and generalization bounds.",
    "Robotics": "Robotics, autonomous navigation, manipulation, SLAM, motion planning, control theory, and embodied robotic perception.",
    "Software Engineering": "Software engineering, program analysis, automated testing, bug localization, software architecture, code generation, and developer productivity.",
    "Data Mining & IR": "Data mining, database systems, information retrieval, recommender systems, graph mining, web search, and knowledge discovery in databases.",
    "Mathematics": "Pure and applied mathematics, probability theory, algebra, topology, differential equations, combinatorics, and numerical analysis.",
    "Physics": "Physics, astrophysics, condensed matter, quantum mechanics, high energy physics, statistical mechanics, particle physics, and optics.",
    "Biomedical Research": "Biomedical research, bioinformatics, genomics, computational biology, neuroscience, clinical medicine, pharmacology, and molecular modeling.",
}

EXTENDED_DOMAIN_LABELS: List[str] = DOMAIN_LABELS + [
    "Environmental & Earth Sciences",
    "Materials Science & Engineering",
]

EXTENDED_DOMAIN_DESCRIPTIONS: Dict[str, str] = {
    **DOMAIN_DESCRIPTIONS,
    "Environmental & Earth Sciences": (
        "Environmental science, ecology, marine biology, oceanography, coastal ecosystems, "
        "coral reefs, algal mats, benthic habitats, hydrology, climate change, sea-level rise, "
        "geosciences, soil science, biodiversity, forestry, and atmospheric science."
    ),
    "Materials Science & Engineering": (
        "Materials science, metallurgy, high-entropy alloys, refractory alloys, creep deformation, "
        "dislocation climb, atomic diffusion, grain boundaries, crystal structure, phase stability, "
        "fracture toughness, intermetallic phases, ceramics, polymers, composites, and nanomaterials."
    ),
}


def map_arxiv_category_path_to_domain(category_paths: List[str]) -> Optional[str]:
    """Deterministically map TimSchopf/arxiv_categories hierarchical paths to 10 canonical domains."""
    for raw_path in category_paths:
        p = raw_path.lower()
        if "cs.cl" in p:
            return "Natural Language Processing"
        if "cs.cv" in p:
            return "Computer Vision"
        if "cs.lg" in p or "stat.ml" in p:
            return "Machine Learning"
        if "cs.ai" in p:
            return "Artificial Intelligence"
        if "cs.ro" in p:
            return "Robotics"
        if "cs.se" in p:
            return "Software Engineering"
        if "cs.db" in p or "cs.ir" in p or "cs.si" in p:
            return "Data Mining & IR"
        if "q-bio" in p:
            return "Biomedical Research"
        if "mathematics archive" in p or "->math" in p or p.startswith("math"):
            return "Mathematics"
        if (
            "physics archive" in p
            or "astro-ph" in p
            or "cond-mat" in p
            or "quant-ph" in p
            or "hep-" in p
            or "gr-qc" in p
            or "nucl-" in p
        ):
            return "Physics"
    return None


# ==============================================================================
# MODEL 2: Scientific Entity & Relation Extraction (Exact SciERC Schema)
# ==============================================================================

SCIERC_ENTITY_TYPES: List[str] = [
    "Task",
    "Method",
    "Metric",
    "Material",
    "OtherScientificTerm",
    "Generic",
]

NER_LABELS: List[str] = ["O"] + [
    f"{prefix}-{etype}" for etype in SCIERC_ENTITY_TYPES for prefix in ("B", "I")
]
NER_LABEL2ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(NER_LABELS)}
NER_ID2LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(NER_LABELS)}

SCIERC_RELATION_LABELS: List[str] = [
    "NO-RELATION",
    "USED-FOR",
    "FEATURE-OF",
    "HYPONYM-OF",
    "PART-OF",
    "COMPARE",
    "CONJUNCTION",
    "EVALUATED-WITH",
]
REL_LABEL2ID: Dict[str, int] = {lbl: idx for idx, lbl in enumerate(SCIERC_RELATION_LABELS)}
REL_ID2LABEL: Dict[int, str] = {idx: lbl for idx, lbl in enumerate(SCIERC_RELATION_LABELS)}

ENTITY_MARKER_TOKENS: List[str] = ["[E1]", "[/E1]", "[E2]", "[/E2]"]
