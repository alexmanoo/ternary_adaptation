"""
Layer-wise learning rate decay for HuggingFace CLIP ViT vision towers.

This mirrors the intent of `mae/util/lr_decay.py` but adapts the layer-id mapping
to `transformers` parameter naming for CLIPVisionModel.
"""

from __future__ import annotations

from typing import List


def param_groups_lrd_clip_vision(
    model,
    weight_decay: float = 0.05,
    layer_decay: float = 0.75,
) -> List[dict]:
    """
    Parameter groups for layer-wise LR decay.

    - Applies no weight decay to all 1D params (biases + LayerNorm weights).
    - Assigns layer ids based on CLIPVisionModel naming:
      - embeddings / pre-layernorm -> layer 0
      - encoder.layers.{i}         -> layer i+1
      - post-layernorm / head      -> last layer
    """

    # Determine depth from the underlying CLIP vision tower.
    vision = getattr(model, "vision_model", None)
    if vision is None:
        raise ValueError("Expected `model` to have attribute `vision_model` (CLIPVisionModel).")

    num_hidden_layers = int(getattr(getattr(vision, "config", None), "num_hidden_layers", 0) or 0)
    if num_hidden_layers <= 0:
        # Fallback to structural inspection.
        encoder = getattr(vision, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if layers is None:
            raise ValueError("Could not infer CLIP vision depth (num_hidden_layers).")
        num_hidden_layers = len(layers)

    # Keep the same convention as MAE: blocks + 1
    num_layers = num_hidden_layers + 1
    layer_scales = [layer_decay ** (num_layers - i) for i in range(num_layers + 1)]

    param_groups = {}

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        # Adapter / LoRA params: avoid pushing them toward 0 with weight decay.
        if (
            name.endswith(".A_fp")
            or name.endswith(".B_fp")
            or name.endswith(".lora_A")
            or name.endswith(".lora_B")
        ):
            decay_tag = "no_decay"
            this_wd = 0.0
        elif (
            p.ndim == 1
            or name.endswith("vision_model.embeddings.position_embedding.weight")
            or name.endswith("vision_model.embeddings.class_embedding")
        ):
            decay_tag = "no_decay"
            this_wd = 0.0
        else:
            decay_tag = "decay"
            this_wd = weight_decay

        layer_id = get_layer_id_for_clip_vision_param(name, num_layers=num_layers)
        group_name = f"layer_{layer_id}_{decay_tag}"

        if group_name not in param_groups:
            param_groups[group_name] = {
                "lr_scale": layer_scales[layer_id],
                "weight_decay": this_wd,
                "params": [],
            }
        param_groups[group_name]["params"].append(p)

    return list(param_groups.values())


def get_layer_id_for_clip_vision_param(name: str, *, num_layers: int) -> int:
    """
    Map a parameter name to a layer id in [0, num_layers].

    The wrapper module is expected to expose parameters under:
    - `vision_model.*`
    - `head.*`
    - (optionally) `visual_projection.*`
    """

    # Classification head / projection: treat as last layer.
    if name.startswith("head.") or name.startswith("visual_projection."):
        return num_layers

    # Anything outside the CLIP vision tower: conservative default.
    if not name.startswith("vision_model."):
        return num_layers

    # Embeddings + pre-layernorm: earliest layer.
    if name.startswith("vision_model.embeddings."):
        return 0
    if name.startswith("vision_model.pre_layrnorm.") or name.startswith("vision_model.pre_layernorm."):
        return 0

    # Transformer blocks.
    prefix = "vision_model.encoder.layers."
    if name.startswith(prefix):
        # name: vision_model.encoder.layers.{i}.<...>
        parts = name.split(".")
        # ["vision_model","encoder","layers","{i}",...]
        if len(parts) > 3 and parts[3].isdigit():
            return int(parts[3]) + 1
        return 1

    # Post-layernorm and anything else inside vision_model -> last layer.
    return num_layers

