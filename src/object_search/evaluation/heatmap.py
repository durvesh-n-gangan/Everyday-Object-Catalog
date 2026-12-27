"""Grad-CAM: which parts of a photo made a model choose its class (Selvaraju et al., 2017)."""

from __future__ import annotations

from typing import Any

import numpy as np


def class_heatmaps(model: Any, photos: Any) -> np.ndarray:
    """One small map per photo for the class the model guesses, from 0 to 1.

    A convolutional model is read at its last feature map. A plain transformer (DeiT) is read just
    before its last block: after it, only the class token still matters for the answer.
    """
    import torch

    model.eval()
    is_transformer = hasattr(model, "patch_embed") and hasattr(model, "blocks")
    kept: dict[str, Any] = {}
    hook = None
    if is_transformer:
        hook = model.blocks[-1].norm1.register_forward_hook(
            lambda module, inputs, output: kept.update(layer=output)
        )
    try:
        with torch.enable_grad():
            # The photos need a gradient so that one reaches the layer even in a frozen model.
            features = model.forward_features(photos.detach().clone().requires_grad_())
            layer = kept.get("layer", features)
            chosen = model.forward_head(features).amax(1).sum()
            gradient = torch.autograd.grad(chosen, layer)[0]
    finally:
        if hook is not None:
            hook.remove()
    layer, gradient = layer.detach().float(), gradient.float()
    if is_transformer:  # (photos, tokens, channels) -> (photos, channels, rows, columns)
        size = model.patch_embed.grid_size
        first = model.num_prefix_tokens  # the class token has no place in the photo
        layer, gradient = (
            x[:, first:].transpose(1, 2).reshape(len(x), -1, *size) for x in (layer, gradient)
        )
    maps = (gradient.mean((2, 3), keepdim=True) * layer).sum(1).clamp(min=0)
    highest = maps.amax((1, 2), keepdim=True)
    return (maps / highest.clamp(min=1e-12)).cpu().numpy()
