"""Photo preprocessing. Both models use 224 px input and their own pretrained mean and std."""

from __future__ import annotations

from typing import Any

INPUT_SIZE = 224
CROP_SCALE = (0.8, 1.0)


def build_transform(model_name: str, train: bool, input_size: int = INPUT_SIZE) -> Any:
    import timm
    from torchvision import transforms as T

    pretrained = timm.get_pretrained_cfg(model_name)  # registry lookup, no download
    if pretrained is None:
        raise ValueError(f"timm has no pretrained settings for {model_name!r}")
    bicubic = T.InterpolationMode.BICUBIC
    if train:
        resize = [
            T.RandomResizedCrop(input_size, scale=CROP_SCALE, interpolation=bicubic),
            T.RandomHorizontalFlip(),
        ]
    else:  # resize only: a center crop would cut the borders of an enlarged 96 px photo
        resize = [T.Resize((input_size, input_size), interpolation=bicubic)]
    return T.Compose([*resize, T.ToTensor(), T.Normalize(pretrained.mean, pretrained.std)])
