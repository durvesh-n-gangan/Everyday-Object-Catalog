"""Label corrections that apply from dataset version 2 on.

v1 is frozen because the saved models and reported results rest on it, so photos found to be
mislabeled are corrected here and not in the tables v1 is built from. Listing a photo settles
its class: it is no longer flagged for review, and training stops excluding it. A photo that
fits no class is listed with `leave_out` as its class, and v2 does not contain it.

Captions that describe another photo are replaced the same way, from `v2_captions.csv`, and so are
wrong colors and materials, from `v2_attributes.csv`. Teams that used different words for the same
color, material, condition or size get one word, from `v2_value_names.csv`; the other files use
that word. A class whose name does not fit its photos is
renamed as a whole in `v2_class_names.csv`, or merged into the class that already has the new name;
the other files use the new name.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from object_search.data.attributes import SCHEMA_KEYS, attribute_vocabulary
from object_search.data.captions import synthesize_caption
from object_search.data.contracts import DataContractError, team_numbers

CORRECTIONS_FILE = "v2_corrections.csv"
CORRECTION_COLUMNS = ("image_path", "class_label", "note")
CAPTIONS_FILE = "v2_captions.csv"
CAPTION_COLUMNS = ("image_path", "caption")
CAPTION_WORDS = range(5, 13)
ATTRIBUTES_FILE = "v2_attributes.csv"
ATTRIBUTE_COLUMNS = ("image_path", "color", "material")  # an empty cell keeps the old value
VALUE_NAMES_FILE = "v2_value_names.csv"
VALUE_NAME_COLUMNS = ("attribute", "value", "new_value")
CLASS_NAMES_FILE = "v2_class_names.csv"
CLASS_NAME_COLUMNS = ("class_label", "new_label")
LEAVE_OUT = "leave_out"  # in place of a class: the photo fits none


def load_corrections(path: Path) -> pd.DataFrame:
    """Read and validate the corrections (an empty table if the file is absent)."""
    return _load(path, CORRECTION_COLUMNS)


def load_captions(path: Path) -> pd.DataFrame:
    """Read and validate the corrected captions (an empty table if the file is absent)."""
    captions = _load(path, CAPTION_COLUMNS)
    words = captions["caption"].str.split().map(len)
    wrong = captions["image_path"][~words.isin(CAPTION_WORDS)]
    if not wrong.empty:
        raise DataContractError(
            f"{path.name}: captions must have {CAPTION_WORDS[0]}-{CAPTION_WORDS[-1]} words, "
            f"see {list(wrong[:3])}"
        )
    return captions


def load_attributes(path: Path) -> pd.DataFrame:
    """Read and validate the corrected colors and materials (an empty table if absent)."""
    return _load(path, ATTRIBUTE_COLUMNS)


def load_class_names(path: Path) -> pd.DataFrame:
    """Read and validate the renamed classes (an empty table if the file is absent)."""
    return _load(path, CLASS_NAME_COLUMNS)


def load_value_names(path: Path) -> pd.DataFrame:
    """Read and validate the merged attribute values (an empty table if the file is absent)."""
    names = _load(path, VALUE_NAME_COLUMNS, key=["attribute", "value"])
    unknown = sorted(set(names["attribute"]) - set(SCHEMA_KEYS))
    if unknown:
        raise DataContractError(f"{path.name}: no such attribute: {unknown[:3]}")
    return names


def _load(path: Path, columns: tuple[str, ...], key: list[str] | None = None) -> pd.DataFrame:
    if not path.is_file():
        return pd.DataFrame(columns=list(columns), dtype=str)
    listed = pd.read_csv(path, dtype=str, keep_default_na=False)
    if tuple(listed.columns) != columns:
        raise DataContractError(f"{path.name} columns must be {columns}")
    key = key or [columns[0]]
    repeated = listed[key[-1]][listed.duplicated(key)]
    if not repeated.empty:
        raise DataContractError(f"{path.name} lists {list(repeated[:3])} more than once")
    return listed


def rename_classes(table: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Give whole classes a new name, in their label and in their object ids.

    A class renamed to an existing one is merged into it. Its objects stay apart from the others:
    one whose id is taken gets the next free number.
    """
    unknown = sorted(set(names["class_label"]) - set(table["class_label"]))
    if unknown:
        raise DataContractError(f"renamed classes not in the table: {unknown[:3]}")
    out = table.copy()
    teams = team_numbers(out["image_path"])
    for old, new in zip(names["class_label"], names["new_label"], strict=True):
        listed = out["class_label"] == old
        out.loc[listed, "class_label"] = new
        for old_id in sorted(out.loc[listed, "instance_id"].unique()):
            same_object = out["instance_id"] == old_id
            new_id = old_id.replace(f"_{old}_", f"_{new}_")
            if new_id != old_id and (out["instance_id"] == new_id).any():
                new_id = _next_object(out["instance_id"], teams[same_object].iloc[0], new)
            out.loc[same_object, "instance_id"] = new_id
    return out


def apply_captions(table: pd.DataFrame, captions: pd.DataFrame) -> pd.DataFrame:
    """Replace the listed photos' captions and mark them as corrected."""
    unknown = sorted(set(captions["image_path"]) - set(table["image_path"]))
    if unknown:
        raise DataContractError(f"captions name photos not in the table: {unknown[:3]}")
    new = dict(zip(captions["image_path"], captions["caption"], strict=True))
    listed = table["image_path"].isin(new)
    out = table.copy()
    out.loc[listed, "caption"] = out.loc[listed, "image_path"].map(new)
    out.loc[listed, "caption_source"] = "corrected"
    return out


def merge_values(table: pd.DataFrame, names: pd.DataFrame) -> pd.DataFrame:
    """Give attribute values that mean the same one name."""
    vocabulary = attribute_vocabulary(table["attributes"])
    listed = list(names.itertuples(index=False, name=None))
    unknown = [value for key, value, _ in listed if value not in vocabulary[key]]
    if unknown:
        raise DataContractError(f"merged values not in the table: {unknown[:3]}")
    new = {f"{key}:{value}": f"{key}:{new_value}" for key, value, new_value in listed}
    out = table.copy()
    out["attributes"] = [
        ";".join(new.get(pair, pair) for pair in text.split(";")) for text in table["attributes"]
    ]
    return out


def apply_attributes(table: pd.DataFrame, attributes: pd.DataFrame) -> pd.DataFrame:
    """Replace the listed photos' color and material; only values already in use are allowed."""
    unknown = sorted(set(attributes["image_path"]) - set(table["image_path"]))
    if unknown:
        raise DataContractError(f"attributes name photos not in the table: {unknown[:3]}")
    groups = [column for column in ATTRIBUTE_COLUMNS if column in SCHEMA_KEYS]
    vocabulary = attribute_vocabulary(table["attributes"])
    for group in groups:
        new_values = sorted(set(attributes[group]) - {"", *vocabulary[group]})
        if new_values:
            raise DataContractError(f"{group} values not in the table: {new_values[:3]}")
    out = table.set_index("image_path")
    for row in attributes.to_dict("records"):
        path = row["image_path"]
        values = dict(pair.split(":", 1) for pair in out.loc[path, "attributes"].split(";"))
        values |= {group: row[group] for group in groups if row[group]}
        out.loc[path, "attributes"] = ";".join(f"{key}:{values[key]}" for key in SCHEMA_KEYS)
    return out.reset_index()[list(table.columns)]


def apply_corrections(table: pd.DataFrame, corrections: pd.DataFrame) -> pd.DataFrame:
    """Give each listed photo its corrected class, or drop it if it is to be left out.

    A photo that changes class becomes an object of its own, because its old group belongs to
    the old class. Its caption named the old class too, so it is rebuilt from the attributes;
    `v2_captions.csv` can still replace it.
    """
    unknown = sorted(set(corrections["image_path"]) - set(table["image_path"]))
    if unknown:
        raise DataContractError(f"corrections name photos not in the table: {unknown[:3]}")
    left_out = corrections["class_label"] == LEAVE_OUT
    relabeled = corrections[~left_out]
    new_classes = sorted(set(relabeled["class_label"]) - set(table["class_label"]))
    if new_classes:
        raise DataContractError(f"corrections name classes not in the table: {new_classes[:3]}")

    out = table.set_index("image_path")
    teams = team_numbers(pd.Series(out.index, index=out.index))
    for path, class_label in zip(relabeled["image_path"], relabeled["class_label"], strict=True):
        out.loc[path, "needs_review"] = False
        if out.loc[path, "class_label"] == class_label:
            continue
        out.loc[path, "class_label"] = class_label
        out.loc[path, "instance_id"] = _next_object(out["instance_id"], teams[path], class_label)
        out.loc[path, "instance_id_source"] = "correction"
        out.loc[path, "caption"] = synthesize_caption(out.loc[path, "attributes"], class_label)
        out.loc[path, "caption_source"] = "derived"
    return (
        out.drop(index=corrections["image_path"][left_out])
        .reset_index()[list(table.columns)]
        .sort_values(["class_label", "image_path"])
        .reset_index(drop=True)
    )


def _next_object(instance_ids: pd.Series, team: str, class_label: str) -> str:
    prefix = f"Team{team}_{class_label}_"
    used = instance_ids[instance_ids.str.startswith(prefix)].str.removeprefix(prefix)
    numbers = [int(number) for number in used if number.isdigit()]
    return f"{prefix}{max(numbers, default=0) + 1:02d}"
