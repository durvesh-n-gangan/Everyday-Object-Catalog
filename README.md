# Everyday Object Catalog - Deep Learning Project

<a href="https://durvesh-n-gangan.github.io/durvesh-n-gangan/#repo=Everyday-Object-Catalog"><img src="https://durvesh-n-gangan.github.io/durvesh-n-gangan/assets/gitworld/cards/Everyday-Object-Catalog.svg" alt="Everyday-Object-Catalog's building in my GitHub city, with a window for each day of commits" width="420"></a>

This repository contains a deep learning workflow for an everyday-object catalog task with:
- image-based classification,
- attribute prediction,
- and text-to-image retrieval.

The current code is the `object_search` package in `src/`, which replaces the original notebooks.

## Run the whole project

| Notebook | What it does | Where |
|---|---|---|
| [`notebooks/final_project.ipynb`](notebooks/final_project.ipynb) | trains, evaluates, builds the search, saves one zip file | Kaggle, GPU T4 x2, estimated 6 hours after the first run, 9 without it |
| [`notebooks/demo.ipynb`](notebooks/demo.ipynb) | describes a photo and finds photos by text, with the final models | your own computer |

1. On Kaggle, import `final_project.ipynb` and choose **GPU T4 x2** and **Internet → On**. With **Add
   Input → Your Work → Notebooks**, add the notebook of the first run, whose finished models are used
   again. To train everything from the start instead, set `CONTINUE_FIRST_RUN = False`.
2. Choose **Save Version → Save & Run All**. It runs in the background. If it stops early, add its own
   output as the input and run it again: finished runs are kept. `TRIAL = True` tests the whole
   notebook with one epoch per run.
3. Download `object_search_final_2.zip`, unzip it into `artifacts/`, and open `demo.ipynb` or the demo
   page:

   ```bash
   uv run --extra ml --with jupyter jupyter lab notebooks/demo.ipynb
   ```

   ```bash
   uv run objsearch demo --index artifacts/final_2/index/best --checkpoints artifacts/final_2/checkpoints
   ```

The notebook clones the `main` branch from GitHub. To try a branch before merging it, push it and put
its name in `BRANCH` in the first code cell.

## Project overview

The repository is designed for a multi-task image understanding problem:
- classify everyday objects into canonical classes,
- predict attributes such as color, material, condition, and size,
- and support retrieval from text prompts to matching images.

### Which training code is current

| Version | Where | Dataset | Status |
|---|---|---|---|
| 1st, July 2026 | `DL.ipynb` (three copies of the training loop) | uncleaned | old; a review found 62 problems |
| 2nd, July 2026 | `DL_patched.ipynb` | v1 | old; gave the reported results (85.3%, macro-F1 0.751) |
| **3rd, December 2026** | **`src/object_search/training/`** | **v1 or v2** | **current: use this one** |

`notebooks/final_project.ipynb` runs the current version from start to finish.
`notebooks/train_kaggle.ipynb` and `notebooks/train_colab.ipynb` only train the 8 main runs.

## Repository contents

### Core notebooks
- `DL.ipynb` - original notebook version (older workflow)
- `DL_patched.ipynb` - second notebook version (older workflow)
- `demo.ipynb` - old demo with the second version's models; the new one is `notebooks/demo.ipynb`
- `notebooks/` - the current notebooks, see [Run the whole project](#run-the-whole-project)

### Data and preprocessing
- `Dataset.xlsx` - original dataset spreadsheet
- `clean_dataset.py` - old cleaning script, replaced by `objsearch clean`: cleans and standardizes the dataset, resolves label issues, creates the cleaned dataset outputs, and quarantines duplicate-content images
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

The first cleaning pipeline was `clean_dataset.py`. `objsearch clean` (below) replaces it and gives the
same version 1 table. Do not run the old script: it overwrites files and can move photos.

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
   uv sync --extra ml
   ```

2. Ensure the dataset and images are available:
   - `Dataset.xlsx`
   - `images/`

3. Train as described in [Training](#training-step-s7). The cleaned datasets are already in
   `data/processed/`.

## Notes

- Some notebooks assume a Colab-style environment and may reference `/content` paths.
- The repository includes large image data and model checkpoints; these may be heavy to clone or sync.
- The `.gitignore` file is used to exclude generated or non-source artifacts such as duplicated archives, old checkpoints, and local report notes.

## Recommended workflow

For the most up-to-date pipeline, use:
- `objsearch clean` for dataset preparation,
- `notebooks/final_project.ipynb` for training, evaluation and the search index,
- `notebooks/demo.ipynb` or `objsearch demo` for a demonstration.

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
`v2_captions.csv`, wrong attribute values in `v2_attributes.csv`, and different words for the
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

Each run writes a checkpoint, a history, a loss graph and a manifest (data MD5, git commit, library
versions) to `artifacts/checkpoints/`. Training stops after 3 epochs in which neither macro-F1 nor
validation loss improved, and the epoch with the best macro-F1 is kept. The graph compares training
and validation loss, and marks where validation loss is over 10% above its lowest value, a sign of
overfitting. Add `--resume` to continue an interrupted run. An existing run is never
replaced unless you pass `--overwrite`. Full training needs a GPU. Use either notebook:

- [`notebooks/train_kaggle.ipynb`](notebooks/train_kaggle.ipynb) on Kaggle, which can run in the
  background. Choose **GPU T4 x2**; the locked PyTorch version does not support the P100.
- [`notebooks/train_colab.ipynb`](notebooks/train_colab.ipynb) on Colab, which saves to Google Drive.

There are five recipes in `configs/train/`, each the same for both models. The **baseline**
(`mobilevit_s.toml`, `deit_tiny.toml`) is used for the 8 main runs. The **modern** one
(`*_modern.toml`) adds slower learning for earlier layers, averaged weights and stronger
augmentation that never changes colors. `objsearch compare-recipes` chooses it only if both models
improve on validation photos by more than seeds differ, and only if its attribute models and
Team 16 models did not get worse.

Three more each change one setting of the modern recipe. **weighted** makes mistakes on labels with
few training photos cost more (1 / √photos). **adjusted** gives common classes a head start during
training, so that rare ones must score higher by themselves (logit adjustment). **smooth** adds label
smoothing to the attributes.
Compare them with the recipe they were built from, for one task at a time:

```bash
uv run objsearch compare-recipes --checkpoints $R --dataset-version v2 --output artifacts/recipe.json \
  --reference modern --candidate weighted smooth --task attributes
```

### Evaluation, search and demo (steps S8–S12)

```bash
R=artifacts/checkpoints                    # the folder of finished runs
uv run objsearch compare-recipes --checkpoints $R --dataset-version v2 --output artifacts/recipe.json
uv run objsearch analyze --checkpoints $R --dataset-version v2 --split val --output artifacts/val
uv run objsearch build-index --checkpoints $R --dataset-version v2 --split val --output artifacts/index
uv run objsearch benchmark --index artifacts/index --output artifacts/search.json
uv run objsearch search blue water bottle --index artifacts/index --output found.png
uv run objsearch predict photo.jpg --index artifacts/index --checkpoints $R
uv run objsearch demo --index artifacts/index --checkpoints $R    # http://127.0.0.1:8000
```

- `analyze` writes `summary.md` and `summary.json` with accuracy and F1 per model and dataset, F1
  per class, common mistakes, object-level results, how models trained on Team 16 and on all teams
  do on each other's photos, seeds, McNemar's test, calibration and CPU time. It also draws the
  figures (scores, hardest classes, confusion matrix or mistakes, reliability, t-SNE, Grad-CAM
  heatmaps). It groups the classes by their number of training photos and shows what both models
  score together. It will not score the same folder twice without `--overwrite`, because test photos
  are meant to be scored once.
- **Search** reads the object, color and material from the text (`navy mug` = blue cup) and multiplies
  the models' probabilities. A text without a known object goes to CLIP, which needs its weights (see
  above); without them, or with `build-index --no-clip`, only known objects can be searched.
- The **demo page** uses Python's own web server and answers only this computer. It is for showing the
  project, not for the internet.
- With the notebook's saved models, the search gives its saved scores: precision@5 0.728 and
  recall@10 0.484 (`tests/data/test_search_parity.py`). CLIP's old score of 0.0 was a bug; on the
  same photos it now gets 0.468.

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
