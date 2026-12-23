"""Object-level generalization: how many unseen physical objects were recognized."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Sequence


def object_level(instance_ids: Sequence[str], correct: Sequence[bool]) -> dict[str, float | int]:
    """Count objects whose photos were all right, all wrong, or some of each."""
    if len(instance_ids) != len(correct):
        raise ValueError(f"{len(instance_ids)} instance ids but {len(correct)} results")
    per_object: dict[str, list[bool]] = defaultdict(list)
    for instance_id, ok in zip(instance_ids, correct, strict=True):
        per_object[instance_id].append(bool(ok))
    total = len(per_object)
    every = sum(all(results) for results in per_object.values())
    none = sum(not any(results) for results in per_object.values())
    return {
        "objects": total,
        "every_photo_right": every,
        "no_photo_right": none,
        "some_photos_right": total - every - none,
        "share_seen_in_at_least_one_photo": (total - none) / total if total else float("nan"),
    }
