# Everyday Object Catalog - Deep Learning Project

<a href="https://durvesh-n-gangan.github.io/durvesh-n-gangan/#repo=Everyday-Object-Catalog"><img src="https://durvesh-n-gangan.github.io/durvesh-n-gangan/assets/gitworld/cards/Everyday-Object-Catalog.svg" alt="Everyday-Object-Catalog's building in my GitHub city, with a window for each day of commits" width="420"></a>

This repository contains a deep learning workflow for an everyday-object catalog task with:
- image-based classification,
- attribute prediction,
- and text-to-image retrieval.

The project is organized around a cleaned dataset pipeline and a patched notebook workflow that was rebuilt after a code review.

## Project overview

The repository is designed for a multi-task image understanding problem:
- classify everyday objects into canonical classes,
- predict attributes such as color, material, condition, and size,
- and support retrieval from text prompts to matching images.

The current workflow is centered around:
- `DL_patched.ipynb` for the main patched training/retrieval pipeline,
- `demo.ipynb` for a lighter demo of inference and retrieval,
- `clean_dataset.py` for preparing and cleaning the dataset.

## Repository contents

### Core notebooks
- `DL.ipynb` - original notebook version (older workflow)
- `DL_patched.ipynb` - patched end-to-end pipeline for training and evaluation
- `demo.ipynb` - lightweight demo notebook for inference and retrieval

### Data and preprocessing
- `Dataset.xlsx` - original dataset spreadsheet
- `clean_dataset.py` - cleans and standardizes the dataset, resolves label issues, creates the cleaned dataset outputs, and quarantines duplicate-content images
- `attributes.yaml` - attribute schema used by the model heads
- `class_mapping.csv` - mapping from raw labels to canonical class labels
- `audit_report.md` - audit summary of the cleaned dataset and label decisions

### Data assets
- `images/` - image corpus used for training/inference
- `duplicates_removed/` - quarantined duplicate-content images moved out of the active image set
- `duplicates_removed.csv` - log of removed duplicate files

### Model and result artifacts
- `*.pth` files - root-level model checkpoints (older or local artifacts)
- `results_colab/` - Colab-style result outputs and patched experiment artifacts

### Documentation and notes
- `REPORT_TODO.md` - internal TODO notes
- `report_updated_sections.md` - report update notes
- `notebook_code_review.md` - review notes for the notebook pipeline
- `DL Milestone 1 Everyday Object Catalog.pdf`, `DL Milestone 2 Image modelling retrieval.pdf`, `DL Project report.docx` - project deliverables and reports

## Data cleaning pipeline

The cleaning pipeline is implemented in `clean_dataset.py`.

It performs tasks such as:
- loading the raw Excel dataset,
- normalizing labels and class names,
- resolving ambiguous labels,
- deriving a cleaned dataset structure,
- quarantining duplicate-content images,
- and producing supporting files such as `class_mapping.csv`, `attributes.yaml`, and `audit_report.md`.

## Requirements

The notebooks and scripts rely on common Python ML libraries, including:
- `pandas`
- `numpy`
- `torch`
- `torchvision`
- `timm`
- `torchmetrics`
- `transformers`
- `openpyxl`
- `matplotlib`
- `Pillow`
- `scikit-learn`

## Quick start

1. Install the required Python packages:
   ```bash
   pip install pandas numpy torch torchvision timm torchmetrics transformers openpyxl matplotlib pillow scikit-learn pyyaml
   ```

2. Ensure the dataset and images are available:
   - `Dataset.xlsx`
   - `images/`

3. Run the data cleaning script:
   ```bash
   python clean_dataset.py
   ```

4. Open the notebook workflow:
   - `DL_patched.ipynb` for the main patched pipeline
   - `demo.ipynb` for a lightweight demo

## Notes

- Some notebooks assume a Colab-style environment and may reference `/content` paths.
- The repository includes large image data and model checkpoints; these may be heavy to clone or sync.
- The `.gitignore` file is used to exclude generated or non-source artifacts such as duplicated archives, old checkpoints, and local report notes.

## Recommended workflow

For the most up-to-date pipeline, use:
- `DL_patched.ipynb` for training and experimentation,
- `demo.ipynb` for quick inference and retrieval demonstration,
- `clean_dataset.py` for dataset preparation.

## Package, tests and CI (blueprint step S1)

The notebooks are being turned into the `object_search` package step by step; the plan is in
[`plans/object-image-search-engine-blueprint.md`](plans/object-image-search-engine-blueprint.md).
Dependencies are pinned in `uv.lock` (Python 3.12). The deep-learning libraries are an optional
`ml` group, so the command-line tools, data checks and tests run without torch.

```bash
uv sync                    # base + dev tools
uv sync --extra ml         # add torch, torchvision, timm, transformers, torchmetrics
uv run objsearch --help    # list commands; later ones say which step builds them
uv run objsearch data verify      # check Dataset.xlsx and every photo against data/MANIFEST.md5
uv run pytest                     # tests (CI skips the `network` and `gpu` markers)
```

After a deliberate change to the data, rebuild the manifest with `uv run objsearch data manifest`
and commit it together with the data change.

### Cleaning, evaluation, search and the object review (steps S2–S6)

```bash
uv run objsearch clean                     # rebuild v1 in memory and report (writes nothing)
uv run objsearch clean --write             # write data/processed/v1/ (identical to clean_dataset.py)
uv run objsearch evaluate --predictions preds.csv --dataset-version v1 --output metrics.json
uv run objsearch review sheets --team 16   # contact sheets + template in artifacts/review/team16/
uv run objsearch review status             # progress against the review gate
uv run objsearch clean --version v2 --write   # refuses until the review gate is met
```

Cleaning rules live in `data/reference/`. Wrong labels are corrected in `v2_corrections.csv`, which
applies from version 2 on, because v1 is frozen. Give a photo that fits no class `leave_out` as its
class, and version 2 drops it. Captions that described another photo are replaced the same way, in
`v2_captions.csv`, wrong colors and materials in `v2_attributes.csv`, and different words for the
same color, material, condition or size in `v2_value_names.csv`. `v2_class_names.csv` renames or
merges whole classes. To review a team, fill its template's `object`, `reviewer` and `reviewed_on`
columns (one short lowercase name per physical object, e.g. `blue-diamond`; leave unreviewed rows
blank), then run `uv run objsearch review import --team 16` to merge it into
`data/reference/instance_overrides.csv`. In version 2 every object gets its id in one format,
`Team<N>_<class>_<nn>` (for example `Team16_travel_backpack_03`). All photos of one object share
that id. `photo_ids.csv` adds a number for each photo (`Team16_travel_backpack_03_1`, `..._2`), so
every photo has an id of its own too. Objects that another team photographed too are listed in
`training_only.csv`, in the same format as the overrides: they get their own ids but always stay in
training, so no copy reaches validation or test. The names in the overrides file say which photos
show the same object, and a number in them sets the order. CLIP weights are pinned and prepared once
(about 600 MB) with `uv run python -c "from object_search.retrieval.clip_encoder import
prepare_weights; prepare_weights()"`.

### Training (step S7)

```bash
uv sync --extra ml
uv run objsearch train --config configs/train/mobilevit_s.toml --task classification \
  --dataset D2 --dataset-version v1        # D1 = Team16 only, D2 = all teams
```

Each run writes a checkpoint, a history and a manifest (data MD5, git commit, library versions) to
`artifacts/checkpoints/`. Add `--resume` to continue an interrupted run. An existing run is never
replaced unless you pass `--overwrite`. Full training needs a GPU. Use either notebook:

- [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) on Kaggle, which can run in the
  background. Choose **GPU T4 x2**; the locked PyTorch version does not support the P100.
- [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) on Colab, which saves to Google Drive.

### Checking a Colab runtime against the lockfile

Run in a Colab cell. This replaces Colab's preinstalled torch with the locked version on purpose,
so training uses the same library versions as the tests. A private repository needs a GitHub
token in the clone URL.

```bash
!git clone https://github.com/durvesh-n-gangan/Everyday-Object-Catalog.git
%cd /content/Everyday-Object-Catalog
!pip -q install uv
!uv export --frozen --no-dev --extra ml --format requirements-txt --no-emit-project --quiet -o /tmp/requirements.txt
!pip -q install -r /tmp/requirements.txt && pip -q install --no-deps -e .
!python -m object_search env --output artifacts/manifests/env-colab.json
```
