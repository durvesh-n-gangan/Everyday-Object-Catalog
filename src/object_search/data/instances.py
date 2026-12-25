"""Group photos into physical objects (instance ids).

Teams typed one id per photo, not per object, so groups are rebuilt from naming patterns.
The last resort treats every 5 consecutive file numbers as one object; that guess is only
confirmed for teams 8, 13 and 15, and is wrong for Team16 (see the blueprint, step S5).
"""

from __future__ import annotations

import re
from pathlib import PurePosixPath

import pandas as pd

from object_search.data.contracts import DataContractError, team_numbers
from object_search.domain.invariants import identity_conflicts

BLOCK_SIZE = 5


def team_of(path: str) -> str:
    match = re.search(r"/((?i:team)[_ ]?\d+)", path)
    return match.group(1).replace(" ", "_") if match else "unknown_team"


def file_number(path: str) -> int | None:
    match = re.search(r"(\d+)\.\w+$", path)
    return int(match.group(1)) if match else None


def derive_instance(
    path: str, raw_label: str, class_label: str, original_id: object, id_counts: pd.Series
) -> tuple[str, str]:
    """Return (group id, how it was found) for one photo, trying the most reliable rule first."""
    stem = re.sub(r"\.\w+$", "", PurePosixPath(path).name)
    has_id = pd.notna(original_id)
    if has_id and id_counts.get(original_id, 0) > 1:  # an id shared by several photos
        return str(original_id).strip(), "original_grouped"
    if raw_label.startswith("water_bottle_"):  # Team23 put the object number in the label
        return f"Team23_water_bottle_{raw_label.rsplit('_', 1)[1]}", "derived_from_class"
    match = re.match(r"(.+)_(\d+)_(\d+)$", stem)  # Team17: <object>_<instance>_<shot>
    if match and team_of(path).lower() == "team17":
        return f"{match.group(1)}_{match.group(2)}", "derived_pattern_filename"
    match = re.match(r"(.+)_([a-z])$", stem)  # trailing shot letter: team9_cup_10_c
    if match:
        return match.group(1), "derived_pattern_filename"
    if has_id:  # id with a trailing shot letter: Team14_BlackWatch_A / _B
        match = re.match(r"(.*[A-Za-z].*)_([A-Za-z])$", str(original_id).strip())
        if match:
            return match.group(1), "derived_pattern_id"
    number = file_number(path)
    if number is not None:
        block = (number - 1) // BLOCK_SIZE + 1
        return f"{team_of(path)}_{class_label}_blk{block}", "derived_block5"
    return stem, "derived_unique"


def assign_instances(table: pd.DataFrame) -> pd.DataFrame:
    """Add instance_id, instance_id_source and original_image_id (the team's per-photo id)."""
    out = table.copy()
    out["original_image_id"] = out["instance_id"]
    id_counts = out["instance_id"].value_counts()
    derived = [
        derive_instance(path, raw, cls, original, id_counts)
        for path, raw, cls, original in zip(
            out["image_path"],
            out["raw_class_label"],
            out["class_label"],
            out["original_image_id"],
            strict=True,
        )
    ]
    out["instance_id"] = [group for group, _ in derived]
    out["instance_id_source"] = [source for _, source in derived]

    # a group id must not span two classes: suffix the class onto colliding ids
    classes_per_id = out.groupby("instance_id")["class_label"].nunique()
    colliding = out["instance_id"].isin(classes_per_id[classes_per_id > 1].index)
    out.loc[colliding, "instance_id"] = (
        out.loc[colliding, "instance_id"] + "__" + out.loc[colliding, "class_label"]
    )

    teams = team_numbers(out["image_path"])
    spanning = identity_conflicts(zip(out["instance_id"], teams, strict=True))
    if spanning:
        raise DataContractError(f"object groups span two teams: {list(spanning)[:3]}")

    out["instance_id"] = out["instance_id"].map(uniform_names(out))
    return out


def uniform_names(table: pd.DataFrame) -> dict[str, str]:
    """Map every object's id to `Team<N>_<class>_<nn>`, the one format all teams share.

    Objects are numbered per team and class. Reviewed ones come first, in the order of the numbers
    the reviewer saw; the others follow by their first photo's path. Each object must belong to one
    team and one class; the map is one to one, so the grouping never changes.
    """
    rename: dict[str, str] = {}
    teams = team_numbers(table["image_path"])
    for (team, class_label), group in table.assign(t=teams).groupby(["t", "class_label"]):
        first_photo = group.groupby("instance_id")["image_path"].min().sort_values()
        reviewed = re.compile(rf".*_obj-{re.escape(class_label.replace('_', '-'))}-(\d+)")
        seen_as = {i: int(m[1]) for i in first_photo.index if (m := reviewed.fullmatch(str(i)))}
        ordered = sorted(first_photo.index, key=lambda i: (i not in seen_as, seen_as.get(i, 0)))
        for seq, instance_id in enumerate(ordered, start=1):
            if instance_id in rename:
                raise DataContractError(f"object {instance_id} is in two teams or two classes")
            rename[instance_id] = f"Team{team}_{class_label}_{seq:02d}"
    return rename


def check_instance_names(table: pd.DataFrame) -> None:
    """Raise DataContractError unless every id is `Team<N>_<class>_<nn>` for its own photo."""
    wrong = [
        instance_id
        for instance_id, team, class_label in zip(
            table["instance_id"],
            team_numbers(table["image_path"]),
            table["class_label"],
            strict=True,
        )
        if not re.fullmatch(rf"Team{team}_{re.escape(class_label)}_[0-9]{{2,}}", instance_id)
    ]
    if wrong:
        raise DataContractError(
            f"{len(wrong)} photos have an instance id that is not Team<N>_<class>_<nn>, "
            f"e.g. {wrong[0]}"
        )


def photo_ids(table: pd.DataFrame) -> pd.Series:
    """Give every photo its own id: the object's id plus the photo's number, `<instance_id>_<n>`.

    All photos of one object share its instance_id; this is what tells them apart. An object's
    photos are numbered from 1 by the number in the file name.
    """
    order = table.assign(number=table["image_path"].map(file_number).fillna(0))
    order = order.sort_values(["number", "image_path"])
    count = order.groupby("instance_id").cumcount() + 1
    return table["instance_id"] + "_" + count.reindex(table.index).astype(str)
