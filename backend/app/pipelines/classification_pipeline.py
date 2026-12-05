"""Model 1: Scientific Research Domain Classification Pipeline (SciBERT)."""

import gc
import json
import time
from typing import Any, Dict, List, Optional

import torch
import torch.nn.functional as F
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

from app.core.config import get_settings
from app.core.logging import get_logger
from app.pipelines.labels import (
    DOMAIN_DESCRIPTIONS,
    DOMAIN_LABELS,
    EXTENDED_DOMAIN_DESCRIPTIONS,
    EXTENDED_DOMAIN_LABELS,
)
from app.services.model_registry import get_model_registry

logger = get_logger(__name__)


def build_weighted_classification_input(extracted: Any) -> str:
    """Construct weighted input: Title (high), Abstract (high), Headings (medium), Body (context)."""
    title = (getattr(extracted, "title", "") or "").strip()
    abstract = (getattr(extracted, "abstract", None) or "").strip()
    sections = getattr(extracted, "sections", None) or []
    full_text = (getattr(extracted, "full_text", "") or "").strip()

    headings = [
        s.section_name
        for s in sections
        if getattr(s, "section_type", "") not in {"references", "front_matter"}
        and getattr(s, "section_name", "")
    ]
    body_parts: List[str] = []
    for s in sections:
        st = getattr(s, "section_type", "")
        if st in {"introduction", "problem_statement", "proposed_approach", "methodology", "conclusion"}:
            body_parts.append(getattr(s, "content", "")[:500])
        if sum(len(b) for b in body_parts) >= 1400:
            break
    if not body_parts and full_text:
        body_parts.append(full_text[:1500])

    parts: List[str] = []
    if title:
        # Repeat title to give it high weight in SciBERT token attention
        parts.append(f"Title: {title}. {title}.")
    if abstract:
        parts.append(f"Abstract: {abstract}")
    if headings:
        parts.append(f"Sections: {', '.join(headings[:10])}.")
    if body_parts:
        parts.append("Context: " + " ".join(body_parts))
    return "\n\n".join(parts) if parts else full_text[:2500]


class ClassificationPipeline:
    def __init__(self) -> None:
        self.settings = get_settings()
        self.registry = get_model_registry()
        self.device = self.registry.device
        self._tokenizer = None
        self._model = None
        self._mode: Optional[str] = None
        self._domain_embeddings: Optional[torch.Tensor] = None
        self._temperature: float = 1.0
        self._calibration_info: Dict[str, Any] = {"calibrated": False, "temperature": 1.0}

    def _load(self) -> str:
        status = self.registry.resolve_model_status("classification")
        if status == "unavailable":
            raise RuntimeError(
                "Classification model is unavailable and ALLOW_PRETRAINED_DEV_FALLBACK is false."
            )

        if self._model is not None and self._mode == status:
            return status

        self.unload()
        if status == "fine_tuned":
            ckpt_dir = self.registry.fine_tuned_dir("classification")
            logger.info("Loading fine-tuned SciBERT classifier from %s", ckpt_dir)
            self._tokenizer = AutoTokenizer.from_pretrained(str(ckpt_dir))
            self._model = AutoModelForSequenceClassification.from_pretrained(str(ckpt_dir))
            self._model.to(self.device)
            self._model.eval()
            self._domain_embeddings = self._compute_domain_prototypes(use_base_encoder=True)
            cal_path = self.registry.task_dir("classification") / "calibration.json"
            if cal_path.exists():
                try:
                    cal_data = json.loads(cal_path.read_text(encoding="utf-8"))
                    self._temperature = float(cal_data.get("temperature", 1.0))
                    self._calibration_info = {
                        "calibrated": True,
                        "temperature": self._temperature,
                        "ece": cal_data.get("calibrated_ece"),
                        "brier_score": cal_data.get("calibrated_brier_score"),
                    }
                except Exception:
                    self._temperature = 1.0
                    self._calibration_info = {"calibrated": False, "temperature": 1.0}
        else:
            base = self.settings.CLASSIFIER_BASE_MODEL
            logger.info("Loading base pretrained SciBERT (%s) in pretrained_dev mode", base)
            self._tokenizer = AutoTokenizer.from_pretrained(base)
            self._model = AutoModel.from_pretrained(base, use_safetensors=False)
            self._model.to(self.device)
            self._model.eval()
            self._domain_embeddings = self._compute_domain_prototypes(use_base_encoder=False)

        self._mode = status
        self.registry.set_loaded("classification", True)
        return status

    def _mean_pool(self, last_hidden: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden.size()).float()
        summed = torch.sum(last_hidden * mask, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)
        return F.normalize(summed / counts, p=2, dim=-1)

    def _encode_mean_pooled(self, encoded: Dict[str, torch.Tensor], use_base_encoder: bool) -> torch.Tensor:
        encoder = getattr(self._model, "bert", self._model) if use_base_encoder else self._model
        out = encoder(**encoded)
        return self._mean_pool(out.last_hidden_state, encoded["attention_mask"])

    def _compute_domain_prototypes(self, use_base_encoder: bool = False) -> torch.Tensor:
        assert self._tokenizer is not None and self._model is not None
        texts = [f"{lbl}. {EXTENDED_DOMAIN_DESCRIPTIONS[lbl]}" for lbl in EXTENDED_DOMAIN_LABELS]
        encoded = self._tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        ).to(self.device)
        with torch.no_grad():
            embs = self._encode_mean_pooled(encoded, use_base_encoder=use_base_encoder)
        return embs

    def unload(self) -> None:
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        self._domain_embeddings = None
        self._mode = None
        self.registry.set_loaded("classification", False)
        gc.collect()

    def predict(self, text: str) -> Dict[str, Any]:
        t0 = time.perf_counter()
        status = self._load()
        assert self._tokenizer is not None and self._model is not None

        encoded = self._tokenizer(
            text[:8000],
            padding=True,
            truncation=True,
            max_length=384,
            return_tensors="pt",
        ).to(self.device)

        with torch.no_grad():
            if status == "fine_tuned":
                logits = self._model(**encoded).logits[0]
                scaled_logits = logits / max(0.25, self._temperature)
                ft_probs = F.softmax(scaled_logits, dim=-1).cpu().tolist()
                id2label = self._model.config.id2label
                dist = {
                    id2label[i]: float(p) for i, p in enumerate(ft_probs)
                }
                # Out-of-arXiv interdisciplinary calibration via SciBERT semantic prototypes
                if self._domain_embeddings is not None:
                    doc_emb = self._encode_mean_pooled(encoded, use_base_encoder=True)
                    sims = torch.matmul(doc_emb, self._domain_embeddings.T)[0]
                    proto_probs = F.softmax(sims * 14.0, dim=-1).cpu().tolist()
                    proto_map = {lbl: float(p) for lbl, p in zip(EXTENDED_DOMAIN_LABELS, proto_probs)}
                    extra_domains = [d for d in EXTENDED_DOMAIN_LABELS if d not in DOMAIN_LABELS]
                    best_extra = max(extra_domains, key=lambda d: proto_map.get(d, 0.0))
                    best_extra_prob = proto_map.get(best_extra, 0.0)
                    max_arxiv_proto = max(
                        (proto_map.get(k, 0.0) for k in DOMAIN_LABELS),
                        default=0.0,
                    )
                    if best_extra_prob > max_arxiv_proto * 1.12:
                        blend = min(0.78, max(0.48, best_extra_prob * 1.8))
                        scaled_dist = {k: v * (1.0 - blend) for k, v in dist.items()}
                        for ed in extra_domains:
                            scaled_dist[ed] = blend if ed == best_extra else round(proto_map.get(ed, 0.0) * 0.1, 4)
                        dist = scaled_dist
                    else:
                        for ed in extra_domains:
                            dist[ed] = round(proto_map.get(ed, 0.0) * 0.15, 4)

                total_p = sum(dist.values()) or 1.0
                dist = {k: round(v / total_p, 4) for k, v in dist.items()}
            else:
                out = self._model(**encoded)
                doc_emb = self._mean_pool(out.last_hidden_state, encoded["attention_mask"])
                assert self._domain_embeddings is not None
                sims = torch.matmul(doc_emb, self._domain_embeddings.T)[0]
                probs = F.softmax(sims * 14.0, dim=-1).cpu().tolist()
                dist = {
                    lbl: round(float(p), 4) for lbl, p in zip(EXTENDED_DOMAIN_LABELS, probs)
                }

        sorted_items = sorted(dist.items(), key=lambda x: x[1], reverse=True)
        top_label, top_conf = sorted_items[0]
        top3 = [{"label": k, "confidence": v} for k, v in sorted_items[:3]]

        # Multi-label / hierarchical domain tags
        multi_labels = [
            k for k, v in sorted_items
            if v >= 0.18 or (top_conf - v <= 0.12 and v >= 0.12)
        ][:4]
        if top_label not in multi_labels:
            multi_labels.insert(0, top_label)
        low_txt = text.lower()
        if ("knowledge graph" in low_txt or "ontology" in low_txt or "knowledge representation" in low_txt) and "Knowledge Representation" not in multi_labels:
            multi_labels.append("Knowledge Representation")
        if ("data science" in low_txt or "data analytics" in low_txt) and "Data Science" not in multi_labels:
            multi_labels.append("Data Science")

        low_confidence = top_conf < 0.40
        uncertainty_message = (
            "Low Classification Confidence — Multiple research domains may be relevant."
            if low_confidence
            else None
        )
        elapsed_ms = round((time.perf_counter() - t0) * 1000, 2)

        result = {
            "model_name": (
                "scibert-arxiv-classifier-ft"
                if status == "fine_tuned"
                else self.settings.CLASSIFIER_BASE_MODEL
            ),
            "model_version": "1.0.0" if status == "fine_tuned" else "0.1.0-pretrained-dev",
            "model_status": status,
            "predicted_label": top_label,
            "confidence": top_conf,
            "top_predictions": top3,
            "probability_distribution": dist,
            "multi_label_domains": multi_labels,
            "calibrated": self._calibration_info.get("calibrated", False),
            "temperature": self._calibration_info.get("temperature", 1.0),
            "calibration_ece": self._calibration_info.get("ece"),
            "calibration_brier": self._calibration_info.get("brier_score"),
            "low_confidence": low_confidence,
            "uncertainty_message": uncertainty_message,
            "inference_time_ms": elapsed_ms,
        }

        if self.settings.LOW_MEMORY_MODE:
            self.unload()
        return result


_cls_pipeline: Optional[ClassificationPipeline] = None


def get_classification_pipeline() -> ClassificationPipeline:
    global _cls_pipeline
    if _cls_pipeline is None:
        _cls_pipeline = ClassificationPipeline()
    return _cls_pipeline
