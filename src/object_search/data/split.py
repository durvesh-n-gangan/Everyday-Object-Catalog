"""Split photos into train and val so that no physical object is on both sides."""

from __future__ import annotations

import random

import pandas as pd

V1_SEED = 42
V1_VAL_SHARE = 0.20
V2_SEED = 42
V2_VAL_SHARE = 0.15
V2_TEST_SHARE = 0.15
COVER_TEAM = "16"
MIN_COVER_OBJECTS = 3  # one each for test, val and train
MIN_OBJECTS_FOR_TEST = 3  # classes this size or larger always get a test and a val object


class SplitError(ValueError):
    """The requested split cannot be made from the verified objects."""


def split_v1(
    table: pd.DataFrame, seed: int = V1_SEED, val_share: float = V1_VAL_SHARE
) -> tuple[pd.Series, tuple[str, ...]]:
    """Return (split per row, classes with a single object, which stay all-train).

    Per class, objects are shuffled and each is added to val only if that moves val's photo
    count closer to `val_share`. Val never takes every object and is never left empty.
    """
    rng = random.Random(seed)
    split = pd.Series("train", index=table.index, dtype=object)
    single_object_classes: list[str] = []
    for class_label, group in table.groupby("class_label"):
        objects = sorted(group["instance_id"].unique())
        if len(objects) < 2:
            single_object_classes.append(str(class_label))
            continue
        rng.shuffle(objects)
        sizes = group["instance_id"].value_counts()
        target = val_share * len(group)
        val_ids: list[str] = []
        count = 0
        for instance_id in objects:
            if abs(count + sizes[instance_id] - target) < abs(count - target):
                val_ids.append(instance_id)
                count += sizes[instance_id]
        if len(val_ids) == len(objects):
            val_ids = val_ids[:-1]
        if not val_ids:
            val_ids = [sizes.idxmin()]
        split.loc[group.index[group["instance_id"].isin(val_ids)]] = "val"
    return split, tuple(single_object_classes)


def split_v2(
    table: pd.DataFrame,
    verified: frozenset[str],
    seed: int = V2_SEED,
    val_share: float = V2_VAL_SHARE,
    test_share: float = V2_TEST_SHARE,
) -> pd.Series:
    """Train/val/test where val and test hold only human-verified objects.

    Unverified objects always stay in train. In every class with Team16 photos, one verified
    Team16 object goes to test, one to val, and at least one stays in train, so D1 can be
    trained and scored on all of its classes.
    """
    if not verified:
        raise SplitError("no verified objects yet; finish the S6 review before splitting v2")
    rng = random.Random(seed)
    split = pd.Series("train", index=table.index, dtype=object)
    for class_label, group in table.groupby("class_label"):
        sizes = group["instance_id"].value_counts()
        candidates = sorted(i for i in sizes.index if i in verified)
        rng.shuffle(candidates)
        chosen = _cover_team(str(class_label), group, candidates)
        keep_one_for_train = set(sizes.index) <= verified
        remaining = [i for i in candidates if i not in chosen]
        for name, share in (("test", test_share), ("val", val_share)):
            target = share * len(group)
            count = sum(sizes[i] for i, side in chosen.items() if side == name)
            for instance_id in list(remaining):
                if keep_one_for_train and len(remaining) == 1:
                    break
                if abs(count + sizes[instance_id] - target) < abs(count - target):
                    chosen[instance_id] = name
                    count += sizes[instance_id]
                    remaining.remove(instance_id)
        if len(sizes) >= MIN_OBJECTS_FOR_TEST:  # small classes still get one test, one val
            for name in ("test", "val"):
                spare = len(remaining) - (1 if keep_one_for_train else 0)
                if name not in chosen.values() and spare > 0:
                    smallest = min(remaining, key=lambda i: (sizes[i], i))
                    chosen[smallest] = name
                    remaining.remove(smallest)
        for instance_id, side in chosen.items():
            split.loc[group.index[group["instance_id"] == instance_id]] = side
    return split


def _cover_team(class_label: str, group: pd.DataFrame, candidates: list[str]) -> dict[str, str]:
    if not group["instance_id"].str.startswith(f"Team{COVER_TEAM}_").any():
        return {}
    team_objects = [i for i in candidates if i.startswith(f"Team{COVER_TEAM}_")]
    if len(team_objects) < MIN_COVER_OBJECTS:
        raise SplitError(
            f"{class_label}: Team{COVER_TEAM} has {len(team_objects)} verified objects, "
            f"needs {MIN_COVER_OBJECTS} (test, val and train)"
        )
    return {team_objects[0]: "test", team_objects[1]: "val"}
