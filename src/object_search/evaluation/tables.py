"""The analysis as Markdown tables, ready to paste into the report."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from object_search.data.captions import object_name
from object_search.data.label_space import ATTRIBUTE_GROUPS
from object_search.evaluation.analysis import SIZE_GROUPS
from object_search.evaluation.figures import DATASET_NAMES, model_label

TASK_NAMES = {"classification": "Object class", "attributes": "Attributes"}
PLACES = {"team16": "Team 16's photos", "other_teams": "Other teams' photos"}


def report_tables(summary: Mapping[str, Any]) -> str:
    runs = {tuple(key.split("|")): run for key, run in sorted(summary["runs"].items())}
    classes = {k: run for k, run in runs.items() if k[1] == "classification"}
    attributes = {k: run for k, run in runs.items() if k[1] == "attributes"}
    parts = [f"# Results on {summary['split']} photos ({summary['recipe']} recipe)\n"]

    rows = [
        (
            model_label(model),
            DATASET_NAMES[dataset],
            run["metrics"]["n"],
            f"{run['metrics']['accuracy']:.1%}",
            f"{run['metrics']['macro_f1_all_classes']:.3f}",
            f"{run['macro_f1']:.3f}",
            f"{run['metrics']['weighted_f1']:.3f}",
            f"{run['metrics']['domain_accuracy']:.1%}",
            f"{run['best_epoch']} of {run['epochs_run']}",
            f"{run['cpu_latency']['mean_ms']:.0f} ms",
        )
        for (model, _, dataset), run in classes.items()
    ]
    header = (
        "Model|Dataset|Photos|Accuracy|Macro-F1, all classes|Macro-F1, classes with photos|"
        "Weighted F1|Right domain|Best epoch|CPU, 1 photo"
    )
    parts.append(_table("Object class", header, rows))

    rows = [
        (
            model_label(model),
            DATASET_NAMES[dataset],
            *(
                f"{size['f1']:.3f} ({size['classes']} classes)" if size else "-"
                for size in (run["f1_by_size"].get(name) for name in SIZE_GROUPS)
            ),
        )
        for (model, _, dataset), run in classes.items()
    ]
    header = "Model|Dataset|100 or more|20 to 99|Fewer than 20"
    parts.append(_table("F1 by the number of training photos of a class", header, rows))

    rows = [
        (model_label(model), DATASET_NAMES[dataset], *_attribute_cells(run["metrics"]))
        for (model, _, dataset), run in attributes.items()
    ]
    header = "Model|Dataset|Color|Material|Condition|Size"
    parts.append(_table("Attributes (accuracy / macro-F1)", header, rows))

    together = {tuple(k.split("|")): found for k, found in sorted(summary["both_models"].items())}
    rows = [
        (
            DATASET_NAMES[dataset],
            f"{found['metrics']['accuracy']:.1%}",
            f"{found['metrics']['macro_f1_all_classes']:.3f}",
            f"{found['macro_f1']:.3f}",
        )
        for (task, dataset), found in together.items()
        if task == "classification"
    ]
    header = "Dataset|Accuracy|Macro-F1, all classes|Macro-F1, classes with photos"
    parts.append(_table("Both models together, object class", header, rows))
    rows = [
        (DATASET_NAMES[dataset], *_attribute_cells(found["metrics"]))
        for (task, dataset), found in together.items()
        if task == "attributes"
    ]
    header = "Dataset|Color|Material|Condition|Size"
    parts.append(_table("Both models together, attributes (accuracy / macro-F1)", header, rows))

    rows = [
        (
            model_label(key.split("|")[0]),
            DATASET_NAMES[key.split("|")[1]],
            PLACES[key.split("|")[2]],
            result["photos"],
            f"{result['accuracy']:.1%}",
            f"{result['macro_f1']:.3f}",
        )
        for key, result in sorted(summary["transfer"].items())
    ]
    header = "Model|Trained on|Tested on (classes it knows)|Photos|Accuracy|Macro-F1"
    parts.append(_table("Small dataset against pooled dataset", header, rows))

    rows = [
        (
            model_label(model),
            DATASET_NAMES[dataset],
            run["objects"]["objects"],
            run["objects"]["every_photo_right"],
            run["objects"]["some_photos_right"],
            run["objects"]["no_photo_right"],
        )
        for (model, _, dataset), run in classes.items()
    ]
    header = "Model|Dataset|New objects|All photos right|Some right|None right"
    parts.append(_table("Physical objects never seen in training", header, rows))

    rows = [
        (
            model_label(model),
            object_name(pair["true"]),
            object_name(pair["guessed"]),
            pair["photos"],
        )
        for (model, _, dataset), run in classes.items()
        if dataset == "D2"
        for pair in run["confusions"][:6]
    ]
    parts.append(_table("Most common mistakes (all teams)", "Model|True|Guessed|Photos", rows))

    rows = [
        (
            model_label(key.split("|")[0]),
            TASK_NAMES[key.split("|")[1]],
            found["seeds"],
            f"{found['mean']:.3f}",
            f"{found['std']:.3f}",
        )
        for key, found in summary["seeds"].items()
    ]
    header = "Model|Task|Seeds|Mean macro-F1|Standard deviation"
    parts.append(_table("Repeated training (validation, all teams)", header, rows))

    rows = [
        (
            DATASET_NAMES[dataset],
            f"{model_label(found['a'])}: {found['only_a_right']}",
            f"{model_label(found['b'])}: {found['only_b_right']}",
            f"{found['p_value']:.3g}",
        )
        for dataset, found in summary["model_vs_model"].items()
    ]
    header = "Dataset|Only this model right|Only this model right|McNemar p-value"
    parts.append(_table("Model against model on the same photos", header, rows))

    rows = [
        (
            model_label(model),
            f"{run['calibration']['temperature']:.2f}",
            f"{run['calibration']['ece_before']:.3f}",
            f"{run['calibration']['ece_after']:.3f}",
        )
        for (model, _, _), run in classes.items()
        if "calibration" in run
    ]
    header = "Model|Temperature|Error before|Error after"
    parts.append(_table("Confidence error (ECE, lower is better)", header, rows))
    return "\n".join(part for part in parts if part)


def _attribute_cells(metrics: Mapping[str, Any]) -> list[str]:
    return [
        f"{metrics[group]['accuracy']:.1%} / {metrics[group]['macro_f1']:.3f}"
        if metrics.get(group, {}).get("n")
        else "-"
        for group in ATTRIBUTE_GROUPS
    ]


def _table(title: str, header: str, rows: Iterable[tuple]) -> str:
    """A titled Markdown table, or nothing when it would be empty."""
    lines = ["| " + " | ".join(map(str, row)) + " |" for row in rows]
    if not lines:
        return ""
    columns = header.split("|")
    top = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    return "\n".join([f"## {title}\n", *top, *lines, ""])
