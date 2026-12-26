"""Build the class model and the attribute model.

The attribute model keeps the notebook's submodule names (`backbone`, `heads`), because saved
checkpoints use them as keys.
"""

from __future__ import annotations

from functools import cache
from typing import Any

from object_search.data.label_space import LabelSpace


def create_model(model_name: str, task: str, space: LabelSpace, pretrained: bool) -> Any:
    import timm

    if task == "classification":
        return timm.create_model(
            model_name, pretrained=pretrained, num_classes=len(space.class_names)
        )
    if task == "attributes":
        if not space.attributes:
            raise ValueError("no attribute group has enough labeled photos to train on")
        backbone = timm.create_model(model_name, pretrained=pretrained, num_classes=0)
        return _attribute_model_class()(backbone, space)
    raise ValueError(f"unknown task {task!r}")


def parameter_groups(
    model: Any,
    task: str,
    *,
    backbone_lr: float,
    head_lr: float,
    weight_decay: float,
    layer_decay: float = 1.0,
) -> list[dict[str, Any]]:
    """Optimizer groups. With `layer_decay` below 1, every earlier layer learns that much slower."""
    backbone, head = split_parameters(model, task)
    head_group = {"params": head, "lr": head_lr, "weight_decay": weight_decay}
    if layer_decay == 1:
        return [{"params": backbone, "lr": backbone_lr, "weight_decay": weight_decay}, head_group]
    from timm.optim import param_groups_layer_decay

    network = model if task == "classification" else model.backbone
    backbone_ids = {id(parameter) for parameter in backbone}
    groups = []
    never_decayed = getattr(network, "no_weight_decay", set)()  # position embeddings and the like
    for group in param_groups_layer_decay(
        network, weight_decay, never_decayed, layer_decay=layer_decay
    ):
        parameters = [p for p in group["params"] if id(p) in backbone_ids]
        if parameters:
            groups.append(
                {
                    "params": parameters,
                    "lr": group["lr_scale"],
                    "weight_decay": group["weight_decay"],
                }
            )
    # timm counts the class head as a layer; scale so the last backbone layer gets backbone_lr.
    top = max(group["lr"] for group in groups)
    return [*({**group, "lr": backbone_lr * group["lr"] / top} for group in groups), head_group]


def split_parameters(model: Any, task: str) -> tuple[list[Any], list[Any]]:
    """(backbone, head) parameters; the new head trains with a higher learning rate."""
    head_module = model.get_classifier() if task == "classification" else model.heads
    head = list(head_module.parameters())
    head_ids = {id(parameter) for parameter in head}
    return [p for p in model.parameters() if id(p) not in head_ids], head


@cache
def _attribute_model_class() -> type:
    """Defined on first use so that importing this module does not import torch."""
    from torch import nn

    class MultiHeadAttributeModel(nn.Module):
        """One softmax head per attribute group on a shared backbone."""

        def __init__(self, backbone: Any, space: LabelSpace) -> None:
            super().__init__()
            self.backbone = backbone
            self.heads = nn.ModuleDict(
                {
                    group: nn.Linear(backbone.num_features, len(values))
                    for group, values in space.attributes.items()
                }
            )

        def forward(self, photos: Any) -> dict[str, Any]:
            features = self.backbone(photos)
            return {group: head(features) for group, head in self.heads.items()}

    return MultiHeadAttributeModel
