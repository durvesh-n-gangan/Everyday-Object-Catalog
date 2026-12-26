"""Photo preprocessing. Both models use 224 px input and their own pretrained mean and std."""

from __future__ import annotations

from typing import Any

INPUT_SIZE = 224
CROP_SCALE = (0.8, 1.0)
AUGMENTATIONS = ("light", "strong")


def build_transform(
    model_name: str, train: bool, input_size: int = INPUT_SIZE, augment: str = "light"
) -> Any:
    import timm
    from torchvision import transforms as T

    pretrained = timm.get_pretrained_cfg(model_name)  # registry lookup, no download
    if pretrained is None:
        raise ValueError(f"timm has no pretrained settings for {model_name!r}")
    if augment not in AUGMENTATIONS:
        raise ValueError(f"augment must be one of {AUGMENTATIONS}, got {augment!r}")
    bicubic = T.InterpolationMode.BICUBIC
    normalize = [T.ToTensor(), T.Normalize(pretrained.mean, pretrained.std)]
    if train and augment == "strong":
        # Hue, saturation, grayscale and solarize are left out: color is one of the labels.
        # Every step draws from torch's random numbers, the ones a resumed run restores
        # (torchvision's RandomChoice does not).
        return T.Compose(
            [
                T.RandomResizedCrop(input_size, scale=(0.5, 1.0), interpolation=bicubic),
                T.RandomHorizontalFlip(),
                T.RandomRotation(15, interpolation=T.InterpolationMode.BILINEAR),
                T.RandomApply([T.ColorJitter(brightness=0.3, contrast=0.3)], p=1 / 3),
                T.RandomApply([T.GaussianBlur(9, sigma=(0.1, 2.0))], p=1 / 3),
                *normalize,
                T.RandomErasing(p=0.25, scale=(0.02, 0.2)),
            ]
        )
    if train:
        resize = [
            T.RandomResizedCrop(input_size, scale=CROP_SCALE, interpolation=bicubic),
            T.RandomHorizontalFlip(),
        ]
    else:  # resize only: a center crop would cut the borders of an enlarged 96 px photo
        resize = [T.Resize((input_size, input_size), interpolation=bicubic)]
    return T.Compose([*resize, *normalize])
