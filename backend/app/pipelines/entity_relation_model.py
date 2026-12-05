"""SciBERT-based Entity-Marker Relation Classification model shared across training and inference."""

from pathlib import Path
from typing import Dict, Optional

import torch
import torch.nn as nn
from transformers import AutoConfig, AutoModel


class SciBertRelationClassifier(nn.Module):
    """
    Entity-marker relation classifier built on top of SciBERT.
    Input sentences wrap subject with [E1] ... [/E1] and object with [E2] ... [/E2].
    Concatenates [CLS], [E1] marker embedding, and [E2] marker embedding -> MLP classifier.
    """

    def __init__(
        self,
        pretrained_model_name_or_path: str,
        num_labels: int,
        vocab_size: Optional[int] = None,
        e1_token_id: int = 0,
        e2_token_id: int = 0,
        dropout_rate: float = 0.2,
        load_encoder_weights: bool = True,
    ) -> None:
        super().__init__()
        self.config = AutoConfig.from_pretrained(pretrained_model_name_or_path)
        if load_encoder_weights:
            use_sf = None if Path(pretrained_model_name_or_path).exists() else False
            self.encoder = AutoModel.from_pretrained(
                pretrained_model_name_or_path, config=self.config, use_safetensors=use_sf
            )
        else:
            self.encoder = AutoModel.from_config(self.config)
        if vocab_size is not None and self.encoder.get_input_embeddings().num_embeddings != vocab_size:
            self.encoder.resize_token_embeddings(vocab_size)

        hidden = self.config.hidden_size
        self.e1_token_id = e1_token_id
        self.e2_token_id = e2_token_id
        self.num_labels = num_labels
        self.dropout = nn.Dropout(dropout_rate)
        self.classifier = nn.Sequential(
            nn.Linear(hidden * 3, hidden),
            nn.GELU(),
            nn.Dropout(dropout_rate),
            nn.Linear(hidden, num_labels),
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        e1_positions: Optional[torch.Tensor] = None,
        e2_positions: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        class_weights: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        outputs = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        seq_output = outputs.last_hidden_state  # [B, L, H]
        batch_size = seq_output.size(0)
        batch_idx = torch.arange(batch_size, device=seq_output.device)

        cls_repr = seq_output[:, 0, :]

        if e1_positions is None:
            e1_mask = (input_ids == self.e1_token_id).long()
            e1_positions = e1_mask.argmax(dim=1)
        if e2_positions is None:
            e2_mask = (input_ids == self.e2_token_id).long()
            e2_positions = e2_mask.argmax(dim=1)

        e1_repr = seq_output[batch_idx, e1_positions, :]
        e2_repr = seq_output[batch_idx, e2_positions, :]

        combined = self.dropout(torch.cat([cls_repr, e1_repr, e2_repr], dim=-1))
        logits = self.classifier(combined)

        result: Dict[str, torch.Tensor] = {"logits": logits}
        if labels is not None:
            loss_fn = nn.CrossEntropyLoss(weight=class_weights)
            result["loss"] = loss_fn(logits, labels)
        return result

    def save_pretrained_bundle(self, save_dir: Path, meta: Dict) -> None:
        import json

        save_dir.mkdir(parents=True, exist_ok=True)
        self.config.save_pretrained(save_dir)
        torch.save(
            {
                "state_dict": self.state_dict(),
                "num_labels": self.num_labels,
                "e1_token_id": self.e1_token_id,
                "e2_token_id": self.e2_token_id,
                "vocab_size": self.encoder.get_input_embeddings().num_embeddings,
                "meta": meta,
            },
            save_dir / "relation_model.pt",
        )
        (save_dir / "relation_meta.json").write_text(
            json.dumps(meta, indent=2), encoding="utf-8"
        )
