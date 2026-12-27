"""Tests for the Grad-CAM maps with tiny models (skipped without torch)."""

# ruff: noqa: E402  (the skips below must run before the torch-only imports)
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
timm = pytest.importorskip("timm")

from object_search.evaluation.heatmap import class_heatmaps


@pytest.mark.parametrize("name", ["test_resnet", "test_vit"])
def test_every_photo_gets_a_map_and_the_model_is_left_alone(name: str) -> None:
    torch.manual_seed(0)
    model = timm.create_model(name, num_classes=3).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    size = model.pretrained_cfg["input_size"][-1]

    with torch.inference_mode():
        photos = torch.randn(2, 3, size, size)
    maps = class_heatmaps(model, photos)

    assert maps.shape[0] == 2 and maps.shape[1] == maps.shape[2] > 1
    assert maps.min() >= 0 and maps.max() <= 1
    assert not any(module._forward_hooks for module in model.modules())


def test_the_map_points_at_the_part_that_decided() -> None:
    """A model that only counts bright pixels must be explained by the bright corner."""

    class Bright(torch.nn.Module):
        def forward_features(self, photos: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.avg_pool2d(photos, 8)

        def forward_head(self, features: torch.Tensor) -> torch.Tensor:
            return torch.stack([features.mean((1, 2, 3)), features.mean((1, 2, 3)) - 9], dim=1)

    photo = torch.zeros(1, 3, 32, 32)
    photo[:, :, :8, 24:] = 1

    heat = class_heatmaps(Bright(), photo)[0]

    assert heat[0, 3] == 1 and heat.sum() == 1
