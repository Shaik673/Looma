"""Model registry, device detection, checkpoint inspection, and honest status reporting."""

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import torch

from app.core.config import get_settings
from app.core.logging import get_logger

logger = get_logger(__name__)


def resolve_torch_device(preferred: str = "auto") -> str:
    pref = (preferred or "auto").lower()
    if pref == "cuda" and torch.cuda.is_available():
        return "cuda"
    if pref == "cpu":
        return "cpu"
    return "cuda" if torch.cuda.is_available() else "cpu"


@dataclass
class ModelSpec:
    model_key: str
    display_name: str
    task: str
    base_checkpoint: str
    dataset_name: str
    dataset_version: str
    version: str = "1.0.0"


MODEL_SPECS: Dict[str, ModelSpec] = {
    "classification": ModelSpec(
        model_key="classification",
        display_name="SciBERT Research Domain Classifier",
        task="classification",
        base_checkpoint="allenai/scibert_scivocab_uncased",
        dataset_name="TimSchopf/arxiv_categories (arXiv Taxonomy)",
        dataset_version="1.0",
    ),
    "entity_relation": ModelSpec(
        model_key="entity_relation",
        display_name="SciBERT Scientific Entity & Relation Extractor",
        task="entity_relation",
        base_checkpoint="allenai/scibert_scivocab_uncased",
        dataset_name="SciERC (UW / AllenAI Scientific IE)",
        dataset_version="1.0",
    ),
    "summarization": ModelSpec(
        model_key="summarization",
        display_name="T5-Small Scientific Paper Summarizer",
        task="summarization",
        base_checkpoint="google-t5/t5-small",
        dataset_name="allenai/scitldr (Apache-2.0)",
        dataset_version="1.0",
    ),
}


class ModelRegistryService:
    """Manages checkpoint discovery, metadata, and loaded pipeline status."""

    def __init__(self) -> None:
        self.settings = get_settings()
        self.device = resolve_torch_device(self.settings.TORCH_DEVICE)
        self._loaded_flags: Dict[str, bool] = {
            "classification": False,
            "entity_relation": False,
            "summarization": False,
        }

    def set_loaded(self, model_key: str, loaded: bool) -> None:
        self._loaded_flags[model_key] = loaded

    def is_loaded(self, model_key: str) -> bool:
        return self._loaded_flags.get(model_key, False)

    def task_dir(self, model_key: str) -> Path:
        folder = "entity_relation" if model_key == "entity_relation" else model_key
        return self.settings.checkpoints_path / folder

    def fine_tuned_dir(self, model_key: str) -> Path:
        return self.task_dir(model_key) / "fine_tuned"

    def has_fine_tuned_checkpoint(self, model_key: str) -> bool:
        ft = self.fine_tuned_dir(model_key)
        if not ft.exists():
            return False
        if model_key == "entity_relation":
            ner_ok = (ft / "ner" / "config.json").exists() and (
                (ft / "ner" / "model.safetensors").exists()
                or (ft / "ner" / "pytorch_model.bin").exists()
            )
            rel_ok = (ft / "relation" / "config.json").exists() and (
                (ft / "relation" / "relation_model.pt").exists()
                or (ft / "relation" / "model.safetensors").exists()
            )
            return ner_ok and rel_ok
        return (ft / "config.json").exists() and (
            (ft / "model.safetensors").exists() or (ft / "pytorch_model.bin").exists()
        )

    def resolve_model_status(self, model_key: str) -> str:
        if self.has_fine_tuned_checkpoint(model_key):
            return "fine_tuned"
        if self.settings.ALLOW_PRETRAINED_DEV_FALLBACK:
            return "pretrained_dev"
        return "unavailable"

    def load_training_config(self, model_key: str) -> Optional[Dict[str, Any]]:
        cfg_path = self.task_dir(model_key) / "training_config.json"
        if cfg_path.exists():
            try:
                return json.loads(cfg_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read training_config.json for %s: %s", model_key, exc)
        return None

    def load_metrics_file(self, model_key: str) -> Optional[Dict[str, Any]]:
        m_path = self.task_dir(model_key) / "metrics.json"
        if m_path.exists():
            try:
                return json.loads(m_path.read_text(encoding="utf-8"))
            except Exception as exc:
                logger.warning("Failed to read metrics.json for %s: %s", model_key, exc)
        return None

    def get_all_statuses(self) -> List[Dict[str, Any]]:
        items: List[Dict[str, Any]] = []
        for key, spec in MODEL_SPECS.items():
            status = self.resolve_model_status(key)
            ft_dir = self.fine_tuned_dir(key)
            if status == "fine_tuned":
                note = "Fine-tuned checkpoint verified and ready for inference."
            elif status == "pretrained_dev":
                note = (
                    "Fine-tuned checkpoint not found yet. Running in development fallback mode "
                    "using base pretrained weights; run training scripts to produce fine-tuned weights."
                )
            else:
                note = "Fine-tuned checkpoint missing and pretrained fallback disabled."
            items.append(
                {
                    "model_key": spec.model_key,
                    "display_name": spec.display_name,
                    "task": spec.task,
                    "base_checkpoint": spec.base_checkpoint,
                    "fine_tuned_path": str(ft_dir) if self.has_fine_tuned_checkpoint(key) else None,
                    "dataset_name": spec.dataset_name,
                    "dataset_version": spec.dataset_version,
                    "version": spec.version,
                    "status": status,
                    "active_device": self.device,
                    "loaded_in_memory": self.is_loaded(key),
                    "training_config": self.load_training_config(key),
                    "status_note": note,
                }
            )
        return items

    def get_all_metrics(self) -> List[Dict[str, Any]]:
        results: List[Dict[str, Any]] = []
        for key, spec in MODEL_SPECS.items():
            status = self.resolve_model_status(key)
            saved = self.load_metrics_file(key)
            if saved:
                results.append(
                    {
                        "model_key": key,
                        "display_name": spec.display_name,
                        "task": spec.task,
                        "status": status,
                        "dataset_name": saved.get("dataset_name", spec.dataset_name),
                        "split_name": saved.get("split_name", "test"),
                        "num_samples": saved.get("num_samples", 0),
                        "metrics": saved.get("metrics", {}),
                        "confusion_matrix": saved.get("confusion_matrix"),
                        "training_history": saved.get("training_history"),
                        "evaluated_at": saved.get("evaluated_at"),
                        "note": saved.get(
                            "note",
                            "Real evaluation metrics computed from held-out split.",
                        ),
                    }
                )
            else:
                results.append(
                    {
                        "model_key": key,
                        "display_name": spec.display_name,
                        "task": spec.task,
                        "status": status,
                        "dataset_name": spec.dataset_name,
                        "split_name": "not_evaluated",
                        "num_samples": 0,
                        "metrics": {},
                        "confusion_matrix": None,
                        "training_history": None,
                        "evaluated_at": None,
                        "note": (
                            "No evaluation results recorded yet. Run the training and evaluation "
                            "scripts in training/ to generate real metrics."
                        ),
                    }
                )
        return results

    def summary_map(self) -> Dict[str, str]:
        return {k: self.resolve_model_status(k) for k in MODEL_SPECS}


_registry_instance: Optional[ModelRegistryService] = None


def get_model_registry() -> ModelRegistryService:
    global _registry_instance
    if _registry_instance is None:
        _registry_instance = ModelRegistryService()
    return _registry_instance
