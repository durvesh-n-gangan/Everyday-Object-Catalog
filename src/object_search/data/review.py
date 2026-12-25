"""Human review of object groupings: contact sheets, the overrides file and the S6 gate.

A reviewer looks at one contact sheet per team and class, decides which photos show the same
physical object, and records that in data/reference/instance_overrides.csv. Only objects whose
every photo was reviewed count as verified, and only verified objects may go to val or test.

Objects that another team photographed too are listed in data/reference/training_only.csv instead,
in the same format: they get their own ids, but never count as verified, so no copy leaves train.
"""

from __future__ import annotations

import math
import re
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

from object_search.data.contracts import DataContractError, check_clean_table, team_numbers
from object_search.data.instances import check_instance_names, file_number, uniform_names
from object_search.data.split import COVER_TEAM, MIN_COVER_OBJECTS

OVERRIDE_COLUMNS = ("image_path", "object", "reviewer", "reviewed_on", "note")
OBJECT_NAME = re.compile(r"[a-z0-9][a-z0-9-]{0,39}")
OVERRIDE_SOURCE = "override"
TRAINING_ONLY_SOURCE = "training_only"
MIN_BLOCK_ROWS_VERIFIED = 0.80
MIN_VERIFIED_OBJECTS = 2  # one for val, one for test
CLASS_SIZE_NEEDING_TEST = 3

THUMB = 96
LABEL_HEIGHT = 14
PADDING = 4
SHEET_COLUMNS = 10
TITLE_HEIGHT = 22


# ---------------------------------------------------------------- contact sheets


def contact_sheet(photos: Sequence[tuple[Path, str]], title: str) -> Image.Image:
    """Grid of 96 px thumbnails, each labeled (e.g. with its file number and current block)."""
    rows = max(1, math.ceil(len(photos) / SHEET_COLUMNS))
    cell_w, cell_h = THUMB + PADDING, THUMB + LABEL_HEIGHT + PADDING
    sheet = Image.new(
        "RGB", (SHEET_COLUMNS * cell_w + PADDING, TITLE_HEIGHT + rows * cell_h + PADDING), "white"
    )
    draw = ImageDraw.Draw(sheet)
    draw.text((PADDING, 4), title, fill="black")
    for index, (path, label) in enumerate(photos):
        x = PADDING + (index % SHEET_COLUMNS) * cell_w
        y = TITLE_HEIGHT + (index // SHEET_COLUMNS) * cell_h
        with Image.open(path) as photo:
            sheet.paste(photo.convert("RGB").resize((THUMB, THUMB)), (x, y))
        draw.text((x, y + THUMB + 1), label, fill="black")
    return sheet


def write_review_sheets(
    table: pd.DataFrame, root: Path, team: str, out_dir: Path, force: bool = False
) -> list[Path]:
    """One PNG per class for `team`, plus a CSV template the reviewer fills in.

    Refuses to replace an existing template (it may hold a reviewer's work) unless `force`.
    """
    rows = table[team_numbers(table["image_path"]) == team]
    if rows.empty:
        raise DataContractError(f"no photos from team {team}")
    template = out_dir / f"team{team}_review.csv"
    if template.exists() and not force:
        raise DataContractError(f"{template} already exists; use --force to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    ordered = rows.assign(_n=rows["image_path"].map(lambda p: file_number(p) or 0))
    for class_label, group in ordered.sort_values(["_n", "image_path"]).groupby("class_label"):
        photos = [
            (root / path, f"{number} {instance_id.rsplit('_', 1)[-1]}")
            for path, number, instance_id in zip(
                group["image_path"], group["_n"], group["instance_id"], strict=True
            )
        ]
        path = out_dir / f"team{team}_{class_label}.png"
        contact_sheet(photos, f"Team{team} {class_label}: number, current block").save(path)
        written.append(path)
    pd.DataFrame(
        {
            "image_path": ordered.sort_values(["class_label", "_n"])["image_path"],
            "current_instance_id": ordered.sort_values(["class_label", "_n"])["instance_id"],
            **{column: "" for column in OVERRIDE_COLUMNS[1:]},
        }
    ).to_csv(template, index=False, lineterminator="\n")
    written.append(template)
    return written


# ---------------------------------------------------------------- overrides


def load_instance_overrides(path: Path) -> pd.DataFrame:
    """Read and validate the reviewers' overrides, or the training-only photos.

    Both files have the same columns; an absent file gives an empty table.
    """
    if not path.is_file():
        return pd.DataFrame(columns=list(OVERRIDE_COLUMNS))
    overrides = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(overrides.columns) != OVERRIDE_COLUMNS:
        raise DataContractError(f"{path.name} columns must be {OVERRIDE_COLUMNS}")
    _validate_overrides(overrides, path.name)
    return overrides


def import_review_template(template: Path, overrides_path: Path) -> int:
    """Merge a filled review template into the overrides file; returns the rows imported.

    Rows whose `object` is still blank are skipped (not reviewed yet). A photo that is already
    in the overrides file is replaced by the template's newer answer.
    """
    filled = pd.read_csv(template, dtype=str, keep_default_na=False)
    missing = set(OVERRIDE_COLUMNS) - set(filled.columns)
    if missing:
        raise DataContractError(f"{template.name} is missing columns: {sorted(missing)}")
    rows = filled.loc[filled["object"].str.strip() != "", list(OVERRIDE_COLUMNS)]
    _validate_overrides(rows, template.name)
    existing = load_instance_overrides(overrides_path)
    kept = existing[~existing["image_path"].isin(rows["image_path"])]
    merged = pd.concat([kept, rows], ignore_index=True).sort_values("image_path")
    overrides_path.parent.mkdir(parents=True, exist_ok=True)
    merged.to_csv(overrides_path, index=False, lineterminator="\n")
    return len(rows)


def _validate_overrides(overrides: pd.DataFrame, name: str) -> None:
    problems = []
    for number, row in enumerate(overrides.itertuples(index=False), start=2):
        if not OBJECT_NAME.fullmatch(row.object):
            problems.append(f"line {number}: object must be a short lowercase name")
        if not row.reviewer.strip():
            problems.append(f"line {number}: reviewer is empty")
        if not _is_iso_date(row.reviewed_on):
            problems.append(f"line {number}: reviewed_on must be YYYY-MM-DD")
    repeated = overrides["image_path"][overrides["image_path"].duplicated()]
    if not repeated.empty:
        problems.append(f"photos listed twice: {list(repeated[:3])}")
    if problems:
        raise DataContractError(f"{name}: " + "; ".join(problems[:5]))


def apply_instance_overrides(
    table: pd.DataFrame, overrides: pd.DataFrame, training_only: pd.DataFrame | None = None
) -> tuple[pd.DataFrame, frozenset[str]]:
    """Regroup reviewed photos into objects; return the table and the verified objects.

    The reviewer's object names say which photos belong together, and a number in them sets the
    order. Every object, reviewed or not, then gets its id in the one format `Team<N>_<class>_<nn>`.
    An object with a `training_only` photo is grouped the same way, but is never verified.
    """
    names = dict(zip(overrides["image_path"], overrides["object"], strict=True))
    held = {}
    if training_only is not None:
        held = dict(zip(training_only["image_path"], training_only["object"], strict=True))
    if both := set(names) & set(held):
        raise DataContractError(f"photos are both reviewed and training only: {sorted(both)[:3]}")
    names |= held
    unknown = set(names) - set(table["image_path"])
    if unknown:
        raise DataContractError(f"overrides name photos not in the table: {sorted(unknown)[:3]}")
    reviewed = table["image_path"].isin(names)
    teams = team_numbers(table["image_path"])
    out = table.copy()
    # "obj-" keeps a reviewed group apart from an unreviewed one until both are renumbered
    out.loc[reviewed, "instance_id"] = [
        f"Team{team}_{class_label}_obj-{names[path]}"
        for path, team, class_label in zip(
            out.loc[reviewed, "image_path"],
            teams[reviewed],
            out.loc[reviewed, "class_label"],
            strict=True,
        )
    ]
    out.loc[reviewed, "instance_id_source"] = OVERRIDE_SOURCE
    out.loc[table["image_path"].isin(held), "instance_id_source"] = TRAINING_ONLY_SOURCE
    out["instance_id"] = out["instance_id"].map(uniform_names(out))
    by_object = out.groupby("instance_id")
    fully_reviewed = by_object["instance_id_source"].agg(
        lambda sources: (sources == OVERRIDE_SOURCE).all()
    )
    # an object with a photo flagged for review (e.g. a mislabeled one) stays in train
    flagged = by_object["needs_review"].any()
    verified = fully_reviewed & ~flagged
    return out, frozenset(verified[verified].index)


# ---------------------------------------------------------------- gate


@dataclass(frozen=True)
class ReviewStatus:
    team_photos_reviewed: float
    block_rows_reviewed: float
    classes_short_of_verified_objects: tuple[str, ...]
    classes_short_of_team_objects: tuple[str, ...] = ()

    @property
    def problems(self) -> tuple[str, ...]:
        found = []
        if self.team_photos_reviewed < 1.0:
            found.append(
                f"Team{COVER_TEAM} photos reviewed: {self.team_photos_reviewed:.1%} (need 100%)"
            )
        if self.block_rows_reviewed < MIN_BLOCK_ROWS_VERIFIED:
            found.append(
                f"blocks-of-5 rows reviewed: {self.block_rows_reviewed:.1%} "
                f"(need {MIN_BLOCK_ROWS_VERIFIED:.0%})"
            )
        if self.classes_short_of_verified_objects:
            found.append(
                f"{len(self.classes_short_of_verified_objects)} classes with at least "
                f"{CLASS_SIZE_NEEDING_TEST} objects have fewer than {MIN_VERIFIED_OBJECTS} "
                "verified objects"
            )
        if self.classes_short_of_team_objects:
            found.append(
                f"{len(self.classes_short_of_team_objects)} Team{COVER_TEAM} classes have fewer "
                f"than {MIN_COVER_OBJECTS} verified Team{COVER_TEAM} objects (test, val, train): "
                f"{', '.join(self.classes_short_of_team_objects[:5])}"
            )
        return tuple(found)

    @property
    def gate_met(self) -> bool:
        return not self.problems


def review_status(
    v1_table: pd.DataFrame, overrides: pd.DataFrame, training_only: pd.DataFrame | None = None
) -> ReviewStatus:
    """Progress against the S6 gate; training-only photos do not count as reviewed."""
    reviewed = v1_table["image_path"].isin(set(overrides["image_path"]))
    team_rows = team_numbers(v1_table["image_path"]) == COVER_TEAM
    block_rows = v1_table["instance_id_source"] == "derived_block5"
    regrouped, verified = apply_instance_overrides(v1_table, overrides, training_only)
    short, short_of_team = [], []
    team_prefix = f"Team{COVER_TEAM}_"
    for class_label, group in regrouped.groupby("class_label"):
        objects = set(group["instance_id"])
        if (
            len(objects) >= CLASS_SIZE_NEEDING_TEST
            and len(objects & verified) < MIN_VERIFIED_OBJECTS
        ):
            short.append(str(class_label))
        team_objects = {i for i in objects if i.startswith(team_prefix)}
        if team_objects and len(team_objects & verified) < MIN_COVER_OBJECTS:
            short_of_team.append(str(class_label))  # split_v2 would refuse this class
    return ReviewStatus(
        team_photos_reviewed=_share(reviewed, team_rows),
        block_rows_reviewed=_share(reviewed, block_rows),
        classes_short_of_verified_objects=tuple(short),
        classes_short_of_team_objects=tuple(short_of_team),
    )


def check_v2_table(table: pd.DataFrame) -> None:
    check_clean_table(table, ("train", "val", "test"))
    check_instance_names(table)


def _share(selected: pd.Series, within: pd.Series) -> float:
    return float(selected[within].mean()) if within.any() else 1.0


def _is_iso_date(text: str) -> bool:
    try:
        date.fromisoformat(text)
    except ValueError:
        return False
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", text))
