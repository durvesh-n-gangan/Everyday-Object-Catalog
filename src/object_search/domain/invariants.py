"""Rules every dataset version must satisfy, independent of how the data is stored."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Hashable, Iterable


def identity_conflicts(pairs: Iterable[tuple[str, Hashable]]) -> dict[str, tuple[str, ...]]:
    """Return each object id that carries more than one distinct value, with those values.

    Enforces "one class, one team and one split per physical object": pass
    `(instance_id, class_label)` pairs, then `(instance_id, team)`, then `(instance_id, split)`.
    """
    values: dict[str, set[str]] = defaultdict(set)
    for instance_id, value in pairs:
        values[instance_id].add(str(value))
    return {iid: tuple(sorted(vals)) for iid, vals in sorted(values.items()) if len(vals) > 1}
