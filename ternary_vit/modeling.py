from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn

from .hf_loader import TernaryCLIPVisionBundle


class TernaryCLIPImageClassifier(nn.Module):
    """
    ImageNet-style classifier head on top of a CLIP vision tower.

    Inputs:
    - images: torch.Tensor of shape (B, 3, H, W), normalized as configured by your dataset transforms.
    """

    def __init__(
        self,
        bundle: TernaryCLIPVisionBundle,
        *,
        num_classes: int,
        use_projection: bool = False,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.vision_model = bundle.vision_model
        self.visual_projection = bundle.visual_projection if use_projection else None

        if use_projection and self.visual_projection is None:
            raise ValueError(
                "use_projection=True requires loading `visual_projection`. "
                "Call `load_ternaryclip_vit_b16_image_encoder(..., load_projection=True)`."
            )

        in_features = bundle.hidden_size
        if self.visual_projection is not None:
            # If available, prefer config projection_dim; otherwise infer at runtime from first forward.
            in_features = self.visual_projection.weight.shape[0]

        self.dropout = nn.Dropout(p=dropout) if dropout and dropout > 0 else nn.Identity()
        self.head = nn.Linear(in_features, num_classes)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        # transformers CLIPVisionModel expects pixel_values=...
        vision_out = self.vision_model(pixel_values=images, return_dict=True)

        # Preferred: pooled output (post-LN CLS embedding).
        pooled: Optional[torch.Tensor] = getattr(vision_out, "pooler_output", None)
        if pooled is None:
            # Fallback: CLS token
            last_hidden = vision_out.last_hidden_state
            pooled = last_hidden[:, 0]

        feats = pooled
        if self.visual_projection is not None:
            feats = self.visual_projection(feats)

        feats = self.dropout(feats)
        return self.head(feats)

