# Blueprint: Object Image Search Engine (Everyday Object Catalog)

> **Status, 27 Dec 2026:** steps S1–S12 are done; S13 is written, but its Docker image has not been built yet (see its status line). The final results are in the README. Sections 0–4 describe the project as it was on 18 Nov 2026.
> **Generated:** 18 Nov 2026, with the ECC `blueprint` skill, from the code in this repo. Reviewed by the `ecc:architect` and `ecc:planner` agents (see the review log at the end).
> **Git mode:** git with remote `origin` → `github.com/durvesh-n-gangan/Everyday-Object-Catalog` on branch `main`. The GitHub CLI (`gh`) is **not installed**, so each step uses its own branch, with PRs opened by hand (or install `gh` to automate this).
> **Legend:** 🟢 **Exists today** = in the repo now. 🔵 **Proposed** = smallest addition needed to make it production-ready.

---

## 0. Template inputs, filled from the codebase

### Project description
**Object Image Search Engine.** A computer-vision system for everyday objects (mugs, bottles, keyboards, toothbrushes, …) with three capabilities:

1. **Classify** a photo into one of **118** object classes, e.g. `tableware_mug`.
2. **Predict attributes** for the object: color, material, condition and size, with one softmax head per group.
3. **Text-to-image search** over a photo pool, through two routes:
   - a structured query scored by **P(class) × P(color) × P(material)** from the fine-tuned models;
   - free text through **OpenAI CLIP ViT-B/16**, matched by cosine similarity.

The data is a pooled course dataset: **19 teams** each collected photos of 10 classes (60 per class). That is 11,880 annotation rows, which become **11,848** after removing duplicates and **11,845** after the notebook drops 3 mislabeled photos. Cleaning maps **197 raw labels to 118 classes**.

There are two training sets:
- **D1:** Team16's own 600 photos, 10 classes.
- **D2:** the full pool.

Two ImageNet-pretrained models, **MobileViT-S** and **DeiT-Tiny** (plain, not distilled), are fully fine-tuned with one recipe. The best result is MobileViT-S on D2: 85.3% accuracy, macro-F1 0.751. The best search result is P@5 0.728 and R@10 0.484 over 50 queries. CLIP has **no valid score** yet.

Core domain rule: the train/val split is **identity-disjoint**, meaning no object ID appears in both splits. Many object IDs were guessed from file names, though: 9,779 of 11,848 rows used the "blocks of 5" rule, which was checked by eye for teams 8, 13 and 15 only.

### Tech stack (as used in the repo; nothing is pinned)

| Layer | 🟢 Today | Source |
|---|---|---|
| Language | Python 3 (version not recorded; Colab runtime) | notebook metadata |
| Deep learning | PyTorch, torchvision, `timm` (`mobilevit_s`, `deit_tiny_patch16_224`) | `DL_patched.ipynb` imports |
| Vision-language | Hugging Face `transformers` (`openai/clip-vit-base-patch16`) | cells E1, demo cell 4 |
| Metrics / stats | `torchmetrics`, `scikit-learn`, `scipy` (McNemar binomtest) | cells B4, C3, D1 |
| Data | `pandas` + `openpyxl` (Excel), `numpy`, `Pillow`, `hashlib` (MD5) | `clean_dataset.py` |
| Visualization | `matplotlib` | cells D2–D7 |
| UI | Jupyter notebooks; optional **Gradio** app | `demo.ipynb` cell 6 |
| Compute / storage | Google Colab GPU, optional Google Drive, local files | cells 1–4 |
| Source control | git + GitHub | `origin` |
| Dependency pinning | **none**; `%pip install` lines only | cell 1, README |

| Layer | 🔵 Proposed addition | Why |
|---|---|---|
| Packaging | `pyproject.toml` + lockfile (`uv` or `pip-tools`) | Unpinned `transformers` caused the CLIP 0.0 result |
| Quality | `pytest` (markers `data`, `network`, `gpu`), `pytest-cov`, `ruff`, `pip-audit` | No tests exist today |
| Data contracts | `pandera` schema for the clean table | Catches schema drift before training |
| Serving | **FastAPI + Uvicorn** (CPU) with the **Gradio UI mounted in the same app** | One process, one set of limits |
| Weights | Pinned Hugging Face revision of CLIP (safetensors), stored with the artifacts | No downloads at serving time |
| Search index | Pre-computed tensors on disk (`.pt`/`.npy`) | ≈ 7 MB for v1's 2,429-photo pool; no database needed |
| Packaging/CI | Dockerfile (CPU) + GitHub Actions (CPU only) | Reproducible build and tests |

**Not proposed:** a database server, an auth provider, or microservices. At this size (≈12k photos, one model per task) they add cost without benefit. The ERD below is the *logical* schema, stored as validated Parquet/CSV tables.

---

## Phase 1 — Research & context

| Check | Result |
|---|---|
| `CLAUDE.md` | **Not present** in the repo. Conventions are taken from the code; S1 may add one. |
| Entry points | `clean_dataset.py` (CLI script); `DL_patched.ipynb` (phases A–F, each gated by `RUN_*` flags); `demo.ipynb` |
| Source of truth for numbers | `results_colab/DL_project_patched/*.json` (12 checkpoints, 12 histories, 5 result files) |
| Notes-only numbers | McNemar p-values, object-level counts, calibration, CPU latency (`report_updated_sections.md`) |
| Reproducibility | Seed 42. Each checkpoint stores `state_dict`, `config`, `history`, `best_epoch` and `best_val_macro_f1`; `config` includes `data_md5`. |
| Data location | **Tracked in git:** `Dataset.xlsx`, all 11,848 photos in `images/` (96×96) and the 12 patched checkpoints (`.git` ≈ 279 MB). The two zips (61 MB images, 235 MB results) and the root `M2_*.pth` files are gitignored. Nothing checksums the data. |
| Known defects that block production | (1) CLIP benchmark invalid (API drift, never re-run). (2) Object IDs partly guessed; Team16 mug leak confirmed. (3) No test split; val is both the selection and the reporting set. (4) Two macro-F1 conventions. (5) `clean_dataset.py` moves files at import. (6) `Dataset_clean.xlsx` missing from the repo. (7) Five raw labels get their class from file-number ranges inside code. (8) `class_mapping.csv` repeats 3 (raw, class) pairs because it is grouped by `needs_review`. (9) D1's val split has no sneaker photos (all 60 landed in train), so D1 is validated on 9 of 10 classes. |

---

## Phase 2 — Architecture diagrams

### 2.1 C4 context — 🟢 today

```mermaid
C4Context
    title System context: Object Image Search Engine (today)
    Person(dev, "Team member", "Runs cleaning, training and analysis")
    Person(user, "Demo user", "Uploads a photo or types a search")
    System(oise, "Object Image Search Engine", "clean_dataset.py, DL_patched.ipynb, demo.ipynb, checkpoints")
    System_Ext(teams, "Course teams (19)", "Submit photos and annotation rows")
    System_Ext(colab, "Google Colab + Drive", "GPU runtime and checkpoint storage")
    System_Ext(hubs, "Model hubs", "timm ImageNet weights, Hugging Face CLIP")
    System_Ext(github, "GitHub", "Source repository")
    Rel(teams, oise, "Dataset.xlsx + images zip")
    Rel(dev, oise, "Runs notebooks and scripts")
    Rel(user, oise, "Searches via demo or Gradio")
    Rel(oise, colab, "Trains on GPU, saves checkpoints")
    Rel(oise, hubs, "Downloads pretrained weights")
    Rel(dev, github, "Pushes code")
```

### 2.2 C4 container — 🔵 proposed target (today's equivalents in the table)

```mermaid
C4Container
    title Container view: target architecture (proposed)
    Person(user, "Search user")
    Person(dev, "ML developer")
    System_Boundary(sys, "Object Image Search Engine") {
        Container(cli, "Pipeline CLI", "Python package", "clean, evaluate, build-index, benchmark")
        Container(nb, "Colab training notebook", "Jupyter on GPU", "Installs the package, runs objsearch train")
        Container(api, "Inference API", "Python, FastAPI", "predict and search; bounded CPU executor")
        Container(ui, "Demo UI", "Gradio mounted in the API app", "Calls the service layer in-process")
        ContainerDb(data, "Dataset store", "images/ + Parquet, versioned", "v1 frozen 80/20, v2 with test split")
        ContainerDb(art, "Artifact store", "files, mirrored to Drive", "Checkpoints, pinned CLIP, metrics, manifests")
        ContainerDb(idx, "Search index", "tensors on disk", "Pool probabilities and CLIP vectors")
    }
    System_Ext(hubs, "timm / Hugging Face", "Pretrained weights, pinned revisions")
    Rel(dev, cli, "Runs on CPU")
    Rel(dev, nb, "Runs on Colab GPU")
    Rel(cli, data, "Reads raw, writes clean")
    Rel(nb, data, "Reads a dataset version")
    Rel(nb, art, "Writes checkpoints and histories")
    Rel(cli, art, "Writes metrics, pins CLIP snapshot")
    Rel(cli, idx, "Builds")
    Rel(cli, hubs, "Downloads pinned weights once")
    Rel(user, ui, "Uses")
    Rel(ui, api, "In-process service calls")
    Rel(api, art, "Loads models at startup, offline")
    Rel(api, idx, "Loads index at startup")
```

| Proposed container | 🟢 Today's equivalent |
|---|---|
| Pipeline CLI | `clean_dataset.py` + notebook phases D–F |
| Colab training notebook | `DL_patched.ipynb` phases A–C |
| Inference API | `demo.ipynb` cells 2–5 (functions inside a notebook) |
| Demo UI | `demo.ipynb` cell 6 (Gradio, off by default) |
| Dataset store | `Dataset.xlsx`, `images/`, `class_mapping.csv`, `attributes.yaml` |
| Artifact store | `results_colab/DL_project_patched/` |
| Search index | `demo_clip_pool_*.pt` cache (keyed by pool MD5), recomputed probabilities |

### 2.3 Entity-relationship diagram — logical schema (🟢 stored as CSV/Excel today, 🔵 Parquet with a schema)

Cardinalities come from the asserts in `clean_dataset.py`: an object belongs to exactly one class, one team and one split.

Raw label ↔ class is **many-to-many**:
- `class_mapping.csv` maps 197 raw labels to 118 classes.
- 5 raw labels (`footwear`, `Earpods_headphones`, `footwear_shoes`, `clothing_shoes`, `personal_care_deodorant`) get their class **per photo**. Today that assignment is hard-coded in `clean_dataset.py`; 🔵 it moves to `IMAGE_CLASS_OVERRIDE`.

The mapping key is (raw, class). Today's file repeats 3 pairs because it also groups by `needs_review`; 🔵 that column is dropped from the mapping.

```mermaid
erDiagram
    TEAM ||--o{ OBJECT_INSTANCE : owns
    DOMAIN ||--|{ OBJECT_CLASS : groups
    OBJECT_CLASS ||--o{ OBJECT_INSTANCE : "is a"
    OBJECT_INSTANCE ||--|{ IMAGE : "photographed in"
    RAW_LABEL ||--|{ CLASS_MAPPING : "maps via"
    OBJECT_CLASS ||--|{ CLASS_MAPPING : receives
    RAW_LABEL ||--o{ IMAGE : "originally labeled"
    IMAGE ||--o| IMAGE_CLASS_OVERRIDE : "resolved by"
    OBJECT_CLASS ||--o{ IMAGE_CLASS_OVERRIDE : assigns
    IMAGE ||--|{ IMAGE_ATTRIBUTE : "has one per group"
    ATTRIBUTE_GROUP ||--|{ ATTRIBUTE_VALUE : defines
    ATTRIBUTE_VALUE ||--o{ IMAGE_ATTRIBUTE : "assigned as"
    IMAGE |o--o{ DUPLICATE_FILE : "kept copy of"
    OBJECT_INSTANCE ||--|{ SPLIT_ASSIGNMENT : "assigned in"
    DATASET_VERSION ||--|{ SPLIT_ASSIGNMENT : contains
    DATASET_VERSION ||--o{ TRAINING_RUN : "trained on"
    TRAINING_RUN ||--|{ EPOCH_METRIC : logs
    TRAINING_RUN ||--o{ EVALUATION : "scored by"
    DATASET_VERSION ||--o{ EVALUATION : "evaluated on"
    OBJECT_CLASS ||--o{ RETRIEVAL_QUERY : targets

    TEAM {
        int team_number PK "1..25, 19 present"
    }
    DOMAIN {
        string name PK "tableware, stationery, ..."
    }
    OBJECT_CLASS {
        string class_label PK "e.g. tableware_mug"
        string domain FK
        bool off_pool "55 classes outside the shared pool"
    }
    OBJECT_INSTANCE {
        string instance_id PK "Team16_tableware_mug_03"
        int team_number FK
        string class_label FK
        string instance_id_source "original_grouped, pattern, block5, unique, override, training_only"
        bool verified "human-checked grouping"
    }
    SPLIT_ASSIGNMENT {
        string instance_id PK, FK
        string version PK, FK
        string split "train, val or test"
    }
    IMAGE {
        string image_id PK "content MD5, public id"
        string image_path UK "images/file.jpg, 96x96"
        string instance_id FK
        string raw_class_label FK
        string caption "5-12 words target"
        string caption_source "original, derived or corrected"
        string original_image_id "per-photo id from the team"
        string extra_attributes "off-schema keys"
        bool needs_review
        bool excluded "3 mislabeled photos"
    }
    RAW_LABEL {
        string raw_class_label PK "197 spellings"
    }
    CLASS_MAPPING {
        string raw_class_label PK, FK
        string class_label PK, FK
        string basis "name_normalization, visual_inspection, kept_off_pool"
        int rows
    }
    IMAGE_CLASS_OVERRIDE {
        string image_id PK, FK
        string class_label FK
        string basis "file-number range, visual check"
    }
    ATTRIBUTE_GROUP {
        string name PK "color, material, condition, size"
    }
    ATTRIBUTE_VALUE {
        string group_name PK, FK
        string value PK "unknown allowed"
    }
    IMAGE_ATTRIBUTE {
        string image_id PK, FK
        string group_name PK, FK
        string value FK
    }
    DUPLICATE_FILE {
        string removed_file PK
        string kept_image_id FK "may be unreferenced"
        bool was_referenced
    }
    DATASET_VERSION {
        string version PK "v1 frozen 80-20, v2 with test"
        string data_md5 UK
        int rows
        int classes
    }
    TRAINING_RUN {
        string run_name PK "model_task_dataset_seed"
        string dataset_version FK
        string model_name
        string task "classification or attributes"
        string dataset "D1 or D2"
        int seed
        int best_epoch
        float best_val_macro_f1
    }
    EPOCH_METRIC {
        string run_name PK, FK
        int epoch PK
        float train_loss
        float val_loss
        float lr
        float val_macro_f1
    }
    EVALUATION {
        string run_name PK, FK
        string eval_version PK, FK
        string eval_subset PK "D1 val, D2 test, other teams, ..."
        string metric PK "accuracy, macro_f1, ..."
        float value
    }
    RETRIEVAL_QUERY {
        string text PK "a photo of a black plastic mouse"
        string class_label FK
        string color
        string material
        int n_relevant
    }
```

### 2.4 Sequence diagram — happy path: text search (🔵 API; 🟢 logic from `demo.ipynb` cells 4–5)

```mermaid
sequenceDiagram
    autonumber
    actor U as User
    participant C as Client (mounted Gradio or HTTP)
    participant API as Inference API
    participant EX as Bounded CPU executor
    participant SVC as SearchService
    participant IDX as Search index (in memory)
    participant CLIP as CLIP text tower (pinned)
    U->>C: enters 'black plastic mouse'
    C->>API: POST /v1/search with query OR fields, k=5
    API->>API: auth, rate limit, schema check (exactly one of query or fields)
    API->>EX: submit search job
    alt queue full or timeout
        EX-->>API: rejected
        API-->>C: 503 unavailable
    else accepted
        EX->>SVC: search(request)
        alt fields given (class_label, color, material)
            SVC->>IDX: read P(class), P(color), P(material) for every pool photo
            IDX-->>SVC: probability columns
            SVC->>SVC: score = product, sort descending
        else free text
            SVC->>CLIP: tokenize, encode, project, L2-normalize
            CLIP-->>SVC: 512-d unit vector
            SVC->>IDX: dot product with cached image vectors
            IDX-->>SVC: cosine scores
        end
        SVC-->>API: top-k image ids, scores, method
        API-->>C: 200 SearchResponse
        C-->>U: gallery of top-5 photos
    end
```

**Single-photo prediction** (`POST /v1/predict`) follows the same path through the executor:
1. The upload is validated.
2. It is **downscaled to 96×96 first**, matching the training photos.
3. It is then upscaled with the shared evaluation transform (224, bicubic, the model's own mean/std).
4. It runs through the class model (softmax over 118) and the attribute model (softmax per group).

### 2.5 State diagram — primary entity: an annotation row / image record (🟢 today, as cleaned for v1)

```mermaid
stateDiagram-v2
    [*] --> Submitted
    Submitted --> Quarantined: MD5 matches a kept file
    Submitted --> Unique: content is unique
    Quarantined --> [*]
    Unique --> LabelMapped: raw label to canonical class
    LabelMapped --> FlaggedForReview: needs_review set
    LabelMapped --> AttributesNormalized
    FlaggedForReview --> AttributesNormalized
    AttributesNormalized --> ObjectAssigned: original id, pattern, block of 5, or unique
    ObjectAssigned --> Captioned: caption kept or derived
    Captioned --> InTrain: its object drawn into train
    Captioned --> InVal: its object drawn into val
    InTrain --> Excluded: one of 3 mislabeled photos, dropped at load
    InTrain --> Active
    InVal --> Active
    Excluded --> [*]
    state Active {
        [*] --> InD2
        InD2 --> InD1: path is a Team16 photo
    }
```

Dataset v2 (🔵) adds an `InTest` state after `Captioned`, and an `override` source for `ObjectAssigned`.

🔵 Proposed lifecycle for the secondary entity, a **model artifact**. Models are **chosen on val only**. The test split is reported once per dataset version and never used to accept or reject a model, so it stays an honest estimate.

```mermaid
stateDiagram-v2
    [*] --> Training
    Training --> Failed: crash or NaN loss
    Training --> Candidate: early stopping, best epoch by val macro-F1
    Candidate --> Evaluated: val metrics written to JSON
    Evaluated --> Rejected: val macro-F1 below the serving model
    Evaluated --> Promoted: val better, manifest signed
    Promoted --> Reported: test metrics written once
    Reported --> Serving: API loads it at startup
    Serving --> Retired: replaced by a newer promotion
    Failed --> [*]
    Rejected --> [*]
    Retired --> [*]
```

---

## Phase 3 — Target project structure (🔵 proposed)

The layering separates pure domain logic, data access and I/O:
- HTTP routes never contain ML logic, and the ML code never knows about HTTP.
- **No module may have side effects at import.** This fixes the `os.rename` that `clean_dataset.py` runs at import time today.
- `cli.py` only dispatches to each package's `commands` module, so steps after S1 never edit it.

```text
Everyday-Object-Catalog/
├── pyproject.toml                  # pinned deps; ruff + pytest config; markers: data, network, gpu
├── uv.lock                         # lockfile (exact versions incl. torch, timm, transformers)
├── README.md                       # quick start; links to this plan
├── CLAUDE.md                       # (optional, S1) agent conventions derived from this plan
├── configs/
│   ├── data.yaml                   # paths, seed=42, split ratios per dataset version, min_support=5
│   ├── train/
│   │   ├── mobilevit_s.toml        # recipe: 224px, AdamW, lr 1e-4/1e-3, warmup 1, cosine, patience 3
│   │   └── deit_tiny.toml          # identical recipe, different backbone
│   └── serve.yaml                  # model/index/CLIP versions, k_max, upload limit, executor size, threads
├── data/                           # tracked in git, as today's Dataset.xlsx and images/ already are
│   ├── MANIFEST.md5                # expected MD5 of Dataset.xlsx and every photo; checked in CI
│   ├── raw/                        # Dataset.xlsx (moved from the repo root; read-only input)
│   ├── images/                     # 96×96 photos (moved from the repo root)
│   ├── quarantine/                 # duplicates (was duplicates_removed/)
│   ├── reference/                  # tracked in git, hand-reviewed:
│   │   ├── class_mapping.csv       #   raw label → class (key: raw, class)
│   │   ├── image_class_overrides.csv  # per-photo class for the 5 split raw labels
│   │   ├── instance_overrides.csv  #   object groupings fixed by review (reviewer, date)
│   │   ├── training_only.csv       #   groupings of products another team also has; never in val or test
│   │   ├── excluded_images.csv     #   the 3 photos v1 leaves out of training, with reasons
│   │   ├── v2_attributes.csv       #   wrong attribute values, replaced from v2 on
│   │   ├── v2_value_names.csv      #   one word per color, material, condition and size from v2 on (teal → green, cloth → fabric)
│   │   ├── v2_class_names.csv      #   classes renamed or merged from v2 on (tape, cups, plates, jars, shoes, slippers, food containers, chargers, cricket bats)
│   │   ├── v2_captions.csv         #   captions that were empty or did not fit their photo, replaced from v2 on
│   │   └── v2_corrections.csv      #   label corrections, applied from v2 on
│   └── processed/
│       ├── v1/                     # frozen: today's 80/20 split (golden tests, old checkpoints)
│       └── v2/                     # train/val/test after review; the benchmark pool is v2 test
├── src/object_search/
│   ├── domain/                     # pure types and rules, no I/O
│   │   ├── records.py              # ImageRecord, ObjectInstance, ClassLabel, AttributeSchema
│   │   └── invariants.py           # single home of "one class/team/split per object"
│   ├── data/                       # cleaning steps, each a pure function on DataFrames
│   │   ├── verify.py               # check files against data/MANIFEST.md5
│   │   ├── ingest.py               # read raw sheet, validate columns, normalize paths (no traversal)
│   │   ├── dedupe.py               # MD5 groups → quarantine *plan*; applying it is explicit
│   │   ├── labels.py               # class_mapping.csv, then image_class_overrides.csv
│   │   ├── attributes.py           # key/value normalization, unknown fallback
│   │   ├── instances.py            # object-ID strategies, then instance_overrides.csv
│   │   ├── split.py                # identity-disjoint split per dataset version
│   │   ├── contracts.py            # pandera schema; calls domain/invariants (no duplicate rules)
│   │   ├── dataset.py              # torch Dataset/loader over a dataset version (RAM cache)
│   │   └── audit.py                # audit report + diff between versions
│   ├── features/
│   │   └── transforms.py           # train/eval transforms; predict path downsizes to 96 first
│   ├── models/
│   │   ├── factory.py              # classification model, MultiHeadAttributeModel
│   │   └── checkpoint.py           # self-describing save/load, weights_only=True, SHA-256 check
│   ├── training/
│   │   ├── losses.py               # CE + label smoothing; masked multi-head attribute loss
│   │   ├── loop.py                 # train/validate, warmup+cosine, AMP, early stopping, resume
│   │   └── runner.py               # experiment matrix, seeds, histories, run manifest
│   ├── evaluation/
│   │   ├── metrics.py              # accuracy, macro-F1 (both conventions, one primary), domain acc
│   │   ├── transfer.py             # D1 ↔ D2 matrix
│   │   ├── objects.py              # object-level generalization
│   │   ├── calibration.py          # temperature scaling, ECE
│   │   ├── stats.py                # McNemar, seed mean ± std
│   │   └── latency.py              # CPU benchmark → JSON (no more notes-only numbers)
│   ├── retrieval/
│   │   ├── clip_encoder.py         # explicit vision/text towers + projections, pinned revision
│   │   ├── scorer.py               # P(class)×P(color)×P(material), pure on tensors
│   │   ├── index.py                # build/load index; key = (checkpoint SHA-256, pool hash)
│   │   └── benchmark.py            # query generation, P@5 / R@10
│   ├── serving/
│   │   ├── api.py                  # FastAPI app + routes only
│   │   ├── schemas.py              # request/response models (pydantic)
│   │   ├── service.py              # predict/search orchestration, no HTTP types
│   │   ├── executor.py             # bounded worker pool, queue timeout → 503, fixed torch threads
│   │   ├── middleware.py           # request id, auth, size limit, rate limit, error envelope
│   │   ├── ui.py                   # Gradio Blocks mounted at /ui, calls service.py in-process
│   │   └── deps.py                 # load models + index + CLIP once at startup, offline
│   └── cli.py                      # objsearch data|clean|evaluate|build-index|benchmark|serve
├── notebooks/
│   ├── train_colab.ipynb           # thin: git clone, verify MD5, install lockfile, `objsearch train`, resume
│   ├── train_kaggle.ipynb          # the same on Kaggle, saving to its output folder
│   ├── demo.ipynb                  # thin client of the package
│   └── legacy/                     # DL.ipynb, DL_patched.ipynb kept for history
├── artifacts/                      # new checkpoints kept out of git (Drive or GitHub Releases + MD5); today's 12 stay where they are
│   ├── checkpoints/                # M2_<model>_<task>_<dataset>[_seedN].pth
│   ├── weights/                    # clip-vit-base-patch16@<revision> (safetensors)
│   ├── metrics/                    # evaluation, transfer, seeds, objects, calibration, latency, retrieval
│   ├── indexes/                    # pool probabilities + CLIP vectors + manifest
│   └── manifests/                  # data version + MD5, git SHA, package/torch/CUDA versions per run
├── tests/
│   ├── fixtures/                   # shared tiny images + mini sheet (S1); each step adds its own subfolder
│   ├── unit/                       # data/, models/, training/, evaluation/, retrieval/, serving/
│   ├── integration/                # clean→split→train(1 step)→evaluate on fixtures; API with stub models
│   └── golden/                     # @data: v1 counts (11,848 / 118 / 2,429) and split hash; runs in CI
├── docker/
│   └── Dockerfile.serve            # CPU image; checkpoints + pinned CLIP copied in; HF_HUB_OFFLINE=1
└── .github/workflows/
    └── ci.yml                      # ruff, MD5 manifest check, pytest -m "not network and not gpu", pip-audit
```

---

## Phase 4 — Component and interface specifications

### 4.1 API contracts (🔵 proposed REST, versioned `/v1`)

| Method | Path | Request | Response (200) |
|---|---|---|---|
| `GET` | `/v1/health` | — | `{"status":"ok","models":{"classification":"<run_name>","attributes":"<run_name>"},"clip":"<revision>","index":"<hash>","dataset":"v2"}` |
| `GET` | `/v1/classes` | — | `{"classes":[{"class_label":"tableware_mug","domain":"tableware","off_pool":false}]}` |
| `GET` | `/v1/attributes` | — | `{"color":["black","blue",…],"material":[…],"condition":[…],"size":[…]}` |
| `POST` | `/v1/predict` | `multipart/form-data`: `image` (JPEG/PNG ≤ 5 MB), `top_k` (1–5, default 3) | `{"class_label":"electronics_mouse","confidence":0.91,"top_k":[{"class_label":"…","confidence":…}],"attributes":{"color":{"value":"black","confidence":0.74},…},"models":{"classification":"<run>","attributes":"<run>"}}` |
| `POST` | `/v1/search` | **Exactly one of** `{"query":"black plastic mouse"}` or `{"fields":{"class_label":"electronics_mouse","color":"black","material":"plastic"}}`, plus `"k"` (1–50, default 5). In `fields`, `class_label` is required; `color`/`material` are optional but must exist in `/v1/attributes`. | `{"method":"clip"\|"finetuned","results":[{"image_id":"<md5>","score":0.83,"class_label":"…"}],"index":"<hash>"}` |
| `GET` | `/v1/images/{image_id}` | `image_id` = content MD5 from a result | image bytes from the serving pool; the id is a lookup key, never a path |

**Error envelope** (every non-2xx): `{"error":{"code":"…","message":"…","request_id":"…","fields":{…}}}`

| Code | HTTP | When |
|---|---|---|
| `invalid_request` | 422 | Schema errors: both or neither of `query`/`fields`, unknown `class_label`/color/material, `k` out of range. `fields` lists each error. |
| `unauthorized` | 401 | Hosted mode with a missing or wrong API key |
| `not_found` | 404 | Unknown `image_id` |
| `too_large` | 413 | Upload over 5 MB or over the pixel limit |
| `unsupported_media` | 415 | Not JPEG/PNG after sniffing |
| `rate_limited` | 429 | Per-client token bucket exhausted |
| `unavailable` | 503 | Executor queue full or timed out, or models not loaded yet |
| `internal` | 500 | Anything else; details only in logs |

### 4.2 Data layer
- **Access pattern:** pandas over versioned **Parquet**, with no ORM or SQL server. A `pandera` contract checks columns, allowed values, file existence and the invariants from `domain/invariants.py`.
- **Dataset versions:**
  - **v1** freezes today's 80/20 split. It backs the golden tests and the 12 existing checkpoints.
  - **v2** adds the reviewed object IDs and a test split.
  - Every checkpoint and metric records its dataset version.
- **Reference data in git:** the four CSVs in `data/reference/`, each small, reviewed by hand and diffable.
- **Getting the data:** the photos and `Dataset.xlsx` are already in git, so `git clone` brings them to the Mac, CI and Colab alike. `data/MANIFEST.md5` makes any corruption or silent edit fail CI. Moving the binaries to Git LFS or Drive is optional, and worth it only if the repo grows past a few hundred MB.
- **Serving reads:** one tensor file loaded at startup. For v1's pool that is 2,429 × (118 class + 59 attribute values) probabilities, plus 2,429 × 512 CLIP vectors, ≈ 7 MB. The CLIP weights load from `artifacts/weights/` with downloads disabled.
- **Caching:**
  - Index key = (checkpoint SHA-256, pool hash). This extends today's `demo_clip_pool_<model>_<pool md5>.pt` scheme.
  - An in-process LRU cache for query-text embeddings.
  - Training keeps the RAM cache of decoded 96 px photos (≈ 330 MB).
- **Scale-out trigger (not now):** above ~1M photos, move vectors to FAISS and metadata to SQLite/Postgres.

### 4.3 Security and middleware

| Concern | 🟢 Today | 🔵 Proposed |
|---|---|---|
| Model loading | `torch.load(..., weights_only=True)` (safe) | Keep; verify the SHA-256 from the manifest before loading |
| Third-party weights | CLIP downloaded at run time, unpinned | Pinned Hugging Face revision, safetensors only, copied into the image, `HF_HUB_OFFLINE=1` |
| Authentication | None (local notebooks; Gradio `launch()` without `share`) | Local: none. Hosted: API key header, compared in constant time. The mounted Gradio UI sits behind the same auth. |
| Authorization | None | Read-only API; no write endpoints |
| Rate limiting | None | Per-client token bucket (e.g. 30 req/min). Gradio is in-process, so the limiter sees real client IPs, not one UI server. |
| Capacity | Not applicable | Bounded executor (workers = cores, queue ≤ 32, 2 s queue timeout → 503); `torch.set_num_threads` fixed; no torch calls on the event loop |
| Input validation | Spreadsheet paths joined to `images/` without a containment check | Pydantic schemas; `k ≤ 50`; query ≤ 200 chars; resolved paths must stay inside `data/images/` |
| Uploads | Not applicable (no API) | Type sniffing, ≤ 5 MB, Pillow decompression-bomb limit, re-decode to RGB, downscale to 96; never stored |
| Side effects | `clean_dataset.py` moves files at import | Dry-run by default; `--apply` to quarantine; no I/O at import |
| Dependencies | Unpinned | Lockfile; `pip-audit` in CI; lockfile changes reviewed |
| Logging | `print` | Structured logs with request id; never log image bytes or full query text |

---

## Phase 5 — Implementation and TDD roadmap (Blueprint steps)

**Standard sequence for every step:** `/ecc:plan` → `/ecc:tdd-workflow` (write a failing test, then make it pass) → implement → `/ecc:python-review` → `/ecc:code-review` → `/ecc:verification-loop` → `/ecc:checkpoint`. Each step's **Adds** line lists only the extra commands it needs.

Command mapping, because the template's names differ from what this ECC install provides:

| Template command | Use instead | Why |
|---|---|---|
| `/tdd` | `/ecc:tdd-workflow` | Same job under its installed name |
| `/verify` | `/ecc:verification-loop` | Same job under its installed name |
| `/security-scan` | `/ecc:security-review` for app code | `/ecc:security-scan` audits agent, hook and MCP config, not application code |

**Where each step runs:** **CPU** = this Mac (install the lockfile first; local Python has no torch today). **GPU** = Colab.

**Test markers:**
- `data` needs the real dataset; it is in git, so CI runs these.
- `network` downloads weights.
- `gpu` needs CUDA.
- CI skips only `network` and `gpu`.

**Invariants (checked after every step):**
1. All tests pass.
2. v1 cleaning reproduces the golden counts (11,848 rows, 118 classes, 2,429 val, and the same (raw, class) pairs as today's `class_mapping.csv`).
3. No module does I/O at import.
4. No object ID appears in two splits of the same dataset version.
5. Every reported metric lands in a JSON file with its dataset version.
6. The test split is never used for model selection.

### Dependency graph

```mermaid
flowchart LR
    S1[S1 Env, data manifest, CI] --> S2[S2 Cleaning package + v1 golden]
    S1 --> S3[S3 Evaluation package]
    S1 --> S4[S4 CLIP encoder fix + scorer]
    S2 --> S5[S5 Review tooling + v2 split code]
    S5 --> S6[S6 Human relabel review, v2 release]
    S2 --> S7[S7 Model + training package]
    S3 --> S7
    S6 --> S8[S8 Retrain main runs, GPU]
    S7 --> S8
    S8 --> S9[S9 Seed study + full evaluation, GPU]
    S8 --> S10[S10 Search index]
    S4 --> S10
    S10 --> S11[S11 Retrieval re-benchmark]
    S10 --> S12[S12 Inference API + mounted UI]
    S9 --> S13[S13 Docker, docs, report]
    S11 --> S13
    S12 --> S13
```

**Parallel groups** (no shared files, because S1 creates `cli.py`, the shared fixtures and `domain/records.py`):
- **{S2, S3, S4}** after S1.
- **{S5 → S6}** alongside **S7**.
- **{S9, S10}** after S8.
- **{S11, S12}** after S10.

### Step checklist

- [x] **S1 — Environment, data bootstrap, CI** · CPU + one Colab check · default tier · depends on: none
  - *Context brief:* nothing is pinned (the CLIP bug came from library drift) and no tests exist. The data and 12 checkpoints are tracked in git, but nothing checksums them.
  - *Build:*
    - `pyproject.toml` + lockfile; ruff and pytest config with markers.
    - The package layout with empty modules; `cli.py` dispatching to per-package `commands`; `domain/records.py`; shared fixtures.
    - `data/MANIFEST.md5` and `data/verify` (MD5 check).
    - `ci.yml` (ruff, manifest check, pytest without `network`/`gpu`, pip-audit); `.gitignore`; optional `CLAUDE.md`.
    - Merge this plan to `main` first.
  - *TDD:* the package imports; `objsearch --help` runs; the MD5 check rejects a corrupted fixture file.
  - *Adds:* `/ecc:security-review` (lockfile, manifest check).
  - *Exit:*
    - CI green.
    - `uv sync` works on the Mac.
    - On Colab, the lockfile installs, `import object_search, torch, timm, transformers` works, and torch/CUDA versions are written to a manifest.
  - *Rollback:* delete the branch.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 1).
    - **Deviation:** S1 creates only the package folders, `cli.py`, `env.py`, `data/manifest.py` + `data/cli.py`, and `domain/records.py` (the 13 existing columns). Each leaf module in Phase 3 is created by the step that fills it.
    - **Test helpers:** shared helpers live in `tests/helpers.py`; the `make_git_repo` fixture is in `tests/conftest.py`.
    - **Python:** 3.12 is pinned for local work. Colab's version was never recorded, so `objsearch env` reports it.
    - **CI:** green on GitHub for commit `8ad6ab1` (Actions run 45206683010).
    - **GPU-runtime check:** done on Kaggle instead of Colab, 23 Dec 2026. The lockfile installed, all 11,849 data files matched, and `objsearch env` reported Python 3.12.3, torch 2.15.0+cu132, CUDA 13.2 and a Tesla T4.
- [x] **S2 — Cleaning package + v1 golden tests** · CPU · default · depends on: S1
  - *Context brief:* `clean_dataset.py` holds the logic. A dry run on 18 Nov 2026 reproduced 11,848 rows, 118 classes and val 2,429. Five raw labels are resolved by file-number ranges (lines 197–227), and the mapping file repeats 3 pairs.
  - *Build:*
    - `data/ingest|dedupe|labels|attributes|instances|split|contracts|audit` and `objsearch clean --dry-run|--apply`.
    - Move the hard-coded ranges into `image_class_overrides.csv`, and the 3 notebook exclusions into `excluded_images.csv`.
    - Freeze the output as `processed/v1/`.
  - *TDD:*
    - Unit tests per step on fixtures: typo keys, a compound color, an MD5 duplicate, Team17 `_n_shot`, block-of-5, a per-photo override.
    - `@data` golden test: today's counts and a hash of the v1 split column.
  - *Adds:* `/ecc:security-review` (paths, file moves), `/ecc:test-coverage` (≥ 80% on `data/`).
  - *Exit:* v1 output identical to today's, except that `class_mapping.csv` is deduplicated; no import-time side effects.
  - *Rollback:* keep `clean_dataset.py` until S6 merges.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 1).
    - **Exact match:** `object_search.data.pipeline.clean_v1` reproduces `clean_dataset.py`'s output cell for cell (0 of 11,848 × 13 cells differ). It is frozen in `data/processed/v1/` (`clean.csv` SHA-256 `a7b6fb30…`), and a `data` golden test rebuilds it.
    - **Reference tables:** the rules now live in `data/reference/`:
      - `class_mapping.csv` (192 fixed raw labels);
      - `image_class_overrides.csv` (257 photos across the 5 split labels);
      - `excluded_images.csv` (3);
      - `quarantined_duplicates.csv` (46, because the gitignored `duplicates_removed/` is invisible to CI).
    - **Deviations:**
      - `Dataset.xlsx` and `images/` stay at the repo root, not moved into `data/`. Moving 11,848 tracked photos would break the notebooks for no gain yet.
      - v1 is stored as CSV, not Parquet, to avoid a new dependency.
      - `objsearch clean` reports by default; `--write` writes the outputs and `--quarantine` moves duplicates.
      - The pandera contract is hand-written in `data/contracts.py`.
    - **Object count:** the v1 table has 2,502 objects (2,501 after the 3 excluded photos).
- [x] **S3 — Evaluation package** · CPU · default · depends on: S1
  - *Context brief:* macro-F1 has two conventions (0.751 counts the class with no val photos as 0; 0.758 skips it). McNemar, object-level, calibration and latency numbers live only in notes.
  - *Build:* `evaluation/*`, reporting both conventions with one marked primary; everything writes JSON with its dataset version.
  - *TDD:*
    - Hand-computed fixtures, including a zero-support class, known ECE bins and a known McNemar table.
    - A property test: with one empty class out of n, the "skip" value × (n−1)/n equals the "count as 0" value (as 0.7578 × 117/118 = 0.7514 and 0.9553 × 9/10 = 0.8598 do in the saved results).
  - *Adds:* `/ecc:test-coverage`.
  - *Exit:* every metric function covered and JSON-producing.
  - *Rollback:* trivial.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 1).
    - **Modules:** `evaluation/` metrics (both macro-F1 conventions, as `macro_f1_all_classes` and `macro_f1_seen_classes`), object-level counts, calibration (scipy instead of torch LBFGS), McNemar, seed summary and a latency timer.
    - **Output:** JSON tagged with the dataset version, plus `objsearch evaluate --predictions`.
    - **Check:** the seed-summary test reproduces the saved study's 0.754 ± 0.007.
- [x] **S4 — CLIP encoder fix + scorer** · CPU · default · depends on: S1
  - *Context brief:* the saved P@5 = 0.0 comes from `transformers` API drift. The fix (explicit towers + projections) was never run. The fine-tuned scorer exists only inside notebook cells.
  - *Build:* `retrieval/clip_encoder` (pinned revision, safetensors, offline load from `artifacts/weights/`) and `retrieval/scorer` (pure tensor maths).
  - *TDD:*
    - Unmarked: a tiny randomly initialized CLIP config gives unit-length, shape-matched text and image vectors; the scorer ranks a synthetic matching row first.
    - `@network`: a real-weights sanity check, where a mug photo ranks "a photo of a mug" above "a photo of a keyboard".
  - *Exit:* pinned CLIP snapshot stored; unit tests green in CI.
  - *Rollback:* trivial.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 1).
    - **Pin:** CLIP is pinned to revision `57c216476eef…` (looked up on Hugging Face, not recalled).
    - **Deviation:** that revision has only `pytorch_model.bin`. `prepare_weights()` downloads it once, transformers reads it in `weights_only` mode, and it is re-saved as safetensors in `artifacts/weights/` with a SHA-256 manifest. Serving loads safetensors only, offline.
    - **Tests:**
      - Tiny-model tests pass under transformers 5.27; they are skipped in CI, which has no torch.
      - The real-weights `network` test passed on this Mac: Team16 mug, keyboard and backpack photos each matched their own text.
      - This is a sanity check, not a benchmark; S11 measures retrieval.
- [x] **S5 — Review tooling + v2 split code** · CPU · **strongest tier** · depends on: S2
  - *Context brief:* 9,779 rows use the guessed blocks-of-5 rule; only teams 8, 13 and 15 (1,790 rows) were checked. Team16 mugs leak (photos 1, 21, 22 in train; 47, 48 in val).
  - *Build:*
    - Contact-sheet generator per team and class.
    - The `instance_overrides.csv` schema (reviewer, date, note) and its loader.
    - v2 split code: train/val/test ≈ 70/15/15, identity-disjoint, stratified by class.
    - Audit diff v1 → v2.
  - *TDD:*
    - Overrides apply before splitting.
    - No object ID in two v2 splits.
    - Every class with ≥ 3 objects gets a test object.
    - Every D1 (Team16) class has at least one val and one test object (v1 has no sneakers in val).
    - Val and test are drawn only from objects marked `verified`.
    - The v1 golden test stays green.
  - *Exit:* running on a fixture team produces sheets, applies overrides and emits a v2 split.
  - *Rollback:* tooling only; v1 untouched.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 1). The exit is met on fixtures only.
    - **Commands:** `objsearch review sheets|status`, `data/reference/instance_overrides.csv` (header only), and `split_v2`.
    - **Split rules:**
      - val and test come only from verified objects;
      - every Team16 class gets a test, a val and a train object;
      - every class with ≥ 3 objects gets one test and one val object.
    - **Gate:** `objsearch clean --version v2` refuses until the S6 gate is met. Every object, reviewed or not, is named `Team<N>_<class>_<nn>`; the reviewer's names in the overrides file say which photos belong together, and a number in them sets the order.
    - **Hardening after the code review:**
      - The gate also requires 3 verified Team16 objects in every Team16 class, matching `split_v2`.
      - An object containing a `needs_review` photo is never verified, so it stays in train.
      - `review sheets` will not overwrite a filled template without `--force`, and `review import` merges a filled template into the overrides.
      - Quarantine checks every target first and logs each move as it happens.
      - Stale reference-table paths are errors.
      - CLIP weights are checked against their manifest before loading.
    - **Naming note:** three files are called `class_mapping.csv`:
      - `data/reference/` holds the rules, one per raw label;
      - `data/processed/v1/` holds the summary, rows per (raw, class);
      - the legacy repo-root output of `clean_dataset.py`.
- [x] **S6 — Human relabel review, v2 release** · CPU + people · default · depends on: S5
  - *Context brief:* the review is the slow part. Do **one PR per team**, with its contact sheets attached.
  - *Build:* filled `instance_overrides.csv`; v2 published to `processed/v2/` with its MD5 in the manifest.
  - *Gate before v2 is released:*
    - 100% of Team16 objects verified.
    - At least 80% of all block-of-5 rows verified.
    - Every class with ≥ 3 objects has enough verified objects to fill its val and test share. The split code draws val and test only from verified objects, and unverified ones stay in train.
    - The remaining unverified share reported in the audit.
  - *TDD:* contract tests on the real overrides file (`@data`): no orphan photos, every override row signed.
  - *Adds:* reviewer sign-off in each PR; `/ecc:code-review` on the overrides diff.
  - *Exit:* gate met; audit diff committed.
  - *Rollback:* the overrides file is additive; revert per team.
  - *Status, 25 Dec 2026:* **done: gate met and v2 released.**
    - **Prepared:** Team16 contact sheets (10 classes) and a review template in `artifacts/review/team16/`.
    - **Label corrections (23 Dec 2026):** the 3 excluded photos were compared with their neighbors and are settled for v2 in `data/reference/v2_corrections.csv`. v1 is unchanged and still leaves them out.
      - `team14_slippers (61)` is a flip-flop, so it becomes `footwear_flip_flops`.
      - `Team15_bottle_42` (the same shaker as 41 and 43–45) and `team3_comb_020` (the same hairbrush as 16–19) keep their labels, as their neighbors do. `personal_care_comb` covers hairbrushes.
      - Wrong labels found during the review go in the same file. A photo that fits no class gets `leave_out` as its class, and v2 drops it: so far `Team16_plate51`, `52` and `56`, which show bowls, `Team16_wrist_watch1` (two watches in one photo), `Team16_plate36` (four plates in four colors) and `Team16_earphones45` and `47` (at the user's choice).
      - `team8_shoes_046` to `055` show the same shoes as Team 8's sneakers. All sneakers and shoes are one class, `footwear_shoes`, in v2 (24 Dec 2026), so one shoe cannot sit under two classes.
    - **Team16 done (25 Dec 2026):** 593 photos in 254 groups are recorded in `instance_overrides.csv`, in place of the 183 groups of 23 Dec. Another color, print or shape is another object. AI agents suggested the groups, and an independent one, given only the photos and the rules, checked them and made 9 splits and 1 join. Durvesh accepted its answers as final without viewing each group, and the `note` column says so. The photos are 96x96 pixels, so a few splits rest on small details.
    - **The other 18 teams done (25 Dec 2026):** recorded the same way, one independent AI agent per team, accepted as final by Durvesh without viewing each group. The agents left out 89 photos and moved 70 to another class. With the earlier decisions, `v2_corrections.csv` leaves out 129 photos of these teams. The 159 photos (67 objects) of products that another team also has are in `training_only.csv` instead: their ids follow their groups, but they never count as verified, so they stay in training.
    - **Removed classes (25 Dec 2026, Durvesh's decision):** `bathroom_soapbox` (1 photo) and `personal_care_deodorant_stick` (1 object) could not be tested, so v2 leaves them out and has 110 classes. The hairbrush photo `Team12_Bathroom_Comb_020` is back in `personal_care_comb`; `013` stays out, because it shows two brushes of different colors.
    - **v2 released (25 Dec 2026, labels fixed 26 Dec 2026):** `data/processed/v2/` holds `clean.csv` (11,500 photos, 110 classes, 4,200 objects; MD5 `44020e1f96f991320337c173bb90cf7c`), `photo_ids.csv` and `split_change.md`. `MANIFEST.md5` lists only the photos and `Dataset.xlsx`, so `tests/data/test_clean_v2_golden.py` guards v2 instead: it rebuilds v2 and compares every file. After a change to `data/reference/`, run `objsearch clean --version v2 --write` again.
    - **Known limits:** condition and size are the teams' own words and were not checked against the photos; where one object's photos disagreed, all of them got the value most of them had (on a tie: used, medium). They use only the words of the course sheet (`new`, `used`, `broken`; `small`, `medium`, `large`; else `unknown`); "deformed" became `broken`. `unknown` was filled in only where the team's own caption says it (10 objects used, 32 small, 1 medium). About 4,200 captions are plain ones built from the labels ("A photo of a black leather wallet."); they are stamped `corrected` like the hand-written ones. Shades between two colors follow the rules below, which are a convention.
    - **Label check (26 Dec 2026):** every object's color and material was judged by eye on all 19 teams (per object; a second check on the same day viewed the photos not yet seen one by one). All photos of one object have the same attributes, except in 2 listed Team 16 plate groups, and a test checks this. Every caption is 5–12 words, and its color, material, condition and size words were compared with the labels. What still differs was read and left on purpose: the color of a part (a watch strap) or of something else in the photo.
    - **Removals and shade rules (26 Dec 2026; Durvesh asked for the 14 and the 11 below and accepted the 10; the AI assistant chose the rest):** 35 objects (204 photos) were left out through `v2_corrections.csv`: 14 whose color or material their photos do not settle, 10 that look like different colors in their own photos or lie between two color words, and 11 groups that joined photo sets with different conditions or sizes. Another 8 photos were left out because the same product photo is already in the set from another team. Three objects that the review had split (Team 22 watch 08, Team 11 power bank 07 and water bottle 03) were joined, and three objects that may be the same as another one of their team (Team 25 shuttlecock 06, Team 20 yellow cups 32 and 35) are listed in `training_only.csv`. Color variants of one product stay separate objects and can sit in different splits. Shades have one word each, in labels and in captions of the object: teal, turquoise and mint = green; pale aqua and cyan = blue; maroon and burgundy = red; plum, lilac, lavender and mauve = purple (so the Team 18 bottle its team called maroon is purple); cream = white, but clearly yellowish = yellow; tan, khaki and natural wood = brown; pale sand = beige; bare metal = silver. Navy is blue where it shows; for very dark objects (navy, charcoal or black) the team's own word was mostly kept, because 96 px photos cannot settle it. A notebook cover without one main color is `multicolor`. The removals redraw the split and the numbers in some object ids.
    - **Gate:** `objsearch review status` reports 100% of Team16 photos and 98.9% of block-of-5 rows reviewed (80% needed), and no class is short of verified objects. The gate is met. v2 has 7,988 train, 1,756 val and 1,756 test photos.
    - **Unchanged:** every reported number (85.3%, 0.751, …) still rests on v1.
- [x] **S7 — Model + training package** · CPU tests + one Colab smoke · default · depends on: S2, S3
  - *Context brief:* the logic is in notebook cells B1–B4 and C1. It needs S2's contract for the loader and S3's macro-F1 for model selection.
  - *Build:* `data/dataset`, `features/transforms`, `models/factory|checkpoint`, `training/losses|loop|runner` (with resume), YAML configs, `notebooks/train_colab.ipynb`.
  - *TDD:*
    - The masked attribute loss ignores −100.
    - A checkpoint round-trip rebuilds the same outputs.
    - Warmup then cosine.
    - Early stopping at best + patience.
    - Resume continues from the saved epoch.
    - All on CPU with `pretrained=False` tiny models; `@gpu` for AMP.
  - *Adds:* `/ecc:test-coverage`.
  - *Exit:*
    - **Parity first:** the package loads the existing `M2_patched_mobilevit_s_classification_D2.pth` and, on the v1 val split, reproduces 85.3% accuracy and macro-F1 0.751 (±0.002; `@data`, CPU, a few minutes). This proves the packaged code matches the notebook before any GPU time is spent.
    - A 1-epoch run on fixtures (CPU) and a 1-epoch run on v1 (Colab) each write a checkpoint, history and manifest.
  - *Rollback:* the notebooks still work.
  - *Status, 23 Dec 2026:* built and merged to `main` on 23 Dec 2026 (PR 2). Finished with the GPU run on Kaggle the same day.
    - **Parity met:** in half precision, as the notebook ran, the five saved checkpoints tested on this Mac's GPU give their saved results: MobileViT-S classes on D2, and both models' classes and attributes on D1. MobileViT-S on D2 gets 2,071 of 2,429 right (accuracy 0.8526, macro-F1 0.7514).
    - **Full precision differs slightly:** on the CPU, 6 near-tied photos flip, giving 2,069 right and macro-F1 0.7543. That is outside ±0.002 on macro-F1, so the D2 and attribute parity tests run in half precision on a GPU (CUDA or Apple) and are skipped elsewhere. The D1 class tests also match on the CPU. CPU serving (S12) will see the full-precision numbers.
    - **Local run:** one CPU epoch on D1 for each task, with random starting weights, wrote a checkpoint, history and manifest. It checks the code path, not the model; the GPU run below also covers downloading the pretrained weights.
    - **Resume:** an interrupted run ends with the same weights and history as an uninterrupted one (tested on the CPU).
    - **GPU run:** `notebooks/train_kaggle.ipynb` on a Tesla T4. The `@gpu` mixed-precision test passed, and one epoch of MobileViT-S on v1 D2 took 1.4 minutes, including the pretrained-weight download, and wrote a checkpoint, history and manifest.
      - **It matches the original training's first epoch:** train loss 3.7550 (was 3.7548), val loss 1.9403 (1.9422), macro-F1 0.1735 (0.1733).
      - On Kaggle, use a T4: the locked PyTorch 2.15 wheels do not support the P100. The Colab notebook has not been run.
    - **Deviations:**
      - Recipes are TOML, which Python reads without a new dependency.
      - `data/label_space.py`, `training/recipe.py` and `evaluation/predict.py` are extra modules. The first two need no torch, so CI tests them.
      - Run names include the dataset version (`M2_<model>_<task>_<dataset>_<version>`), so a v2 run cannot replace a v1 checkpoint.
      - Validation loss is averaged over photos, not batches, so it differs slightly from the notebook's histories. It does not affect which epoch is kept.
      - **Stopping and loss graphs (26 Dec 2026, before S8):** a run stops after 3 epochs in which neither macro-F1 nor validation loss improved; before, only macro-F1 counted, as in the notebook. On the 12 saved v1 histories the new rule stops 9 at the same epoch and would have let 3 go on, among them DeiT-Tiny on D2 with seed 43, which had just reached its lowest validation loss. The best epoch is still the one with the best macro-F1. Each run also writes `<run>_curves.png` and records the training loss without label smoothing (`train_loss_plain`), so that it can be compared with validation loss. The graph and the manifest mark where validation loss is more than 10% above its lowest value (the "generalization loss" rule). That is a warning, not a stop: stopping there would have cost the DeiT-Tiny attribute model on D2 its best epoch (macro-F1 0.451 instead of 0.474).
      - **Not done:** the settings themselves were never tuned; both models use one fixed recipe.
- [x] **S8 — Retrain the 8 main runs on v2** · **GPU (Colab or Kaggle)** · default · depends on: S6, S7
  - *Build:* the 2 models × 2 tasks × D1/D2 on v2, resumable across sessions, with checkpoints saved to Drive (Colab) or the notebook version's output (Kaggle).
  - *TDD:* none new; S7's tests cover the code. The run manifest must show v2's MD5 and the locked versions.
  - *Adds:* `/ecc:verification-loop` on the manifest check only.
  - *Exit:* 8 checkpoints + histories with manifests, on Drive or in Kaggle's output.
  - *Rollback:* v1 checkpoints stay in the artifact store.
  - *Status, 27 Dec 2026:* **done.** `notebooks/final_project.ipynb` did S8–S11 on Kaggle in two sessions (T4 x2, one run per GPU), 60 runs in all. The 8 final models use the modern recipe.
    - **Second recipe, an extra:** `configs/train/*_modern.toml` (layer-wise learning rates, averaged weights, stronger augmentation without color changes). `objsearch compare-recipes` picks it only if both models gain on validation photos (D2 classes, seeds 42–44) by more than the seeds differ on average, and drops it again if its attribute or Team 16 runs are worse by more than that. The 8 main runs use the baseline, whose weights are bit-identical to before this change on a tiny CPU run.
    - **First run, 26 Dec 2026:** finished in 2.8 hours. The modern recipe was chosen (average gain +0.0233, spread between seeds 0.0158). Test photos, D2 classes: DeiT-Tiny 86.0% (macro-F1 0.735), MobileViT-S 84.3% (0.720), McNemar p = 0.053.
    - **Second run, 27 Dec 2026:** finished in 7.0 hours. **No candidate passed, so the final models are those of the first run.** There were three candidates, each one setting away from the modern recipe: `weighted` (loss weight 1 / √training photos per label), `adjusted` (logit adjustment 0.5, classes only) and `smooth` (label smoothing 0.1 for the attributes). They are compared with `modern`, on validation photos, seeds 42–44, separately for classes and attributes. Classes weigh `weighted` against `adjusted`, attributes `weighted` against `smooth`; the largest gain wins if several pass. The rule was fixed before the run. The test photos were scored a second time, with the same models and the same scores; the report says so. The strength 0.5 of `adjusted` was picked after logit adjustment was tried on finished models: there, 1.0 lowered macro-F1 for both.
      - *Classes* (validation macro-F1, mean of 3 seeds, MobileViT-S / DeiT-Tiny): modern 0.769 / 0.771, `weighted` 0.787 / 0.770, `adjusted` 0.776 / 0.760. Neither improved both models.
      - *Attributes:* modern 0.558 / 0.569, `weighted` 0.572 / 0.562, `smooth` 0.563 / 0.569. `smooth` improved both, but by 0.003 on average against a spread between seeds of 0.006.
      - *Same scores for `weighted` and `adjusted` on D1:* checked, not a bug. Both made the same guesses on the 121 validation photos.
    - **Measured on validation photos with the first run's models and left out:** mirroring at test time (macro-F1 −0.002 for both models), logit adjustment after training (helps MobileViT-S, hurts DeiT-Tiny), CLIP similarity added to the text search (P@5 +0.02 at best over 50 queries, not the same weight for both models).
    - **Not used:** a CLIP teacher or CLIP features. The course asks for ImageNet-pretrained models that are fine-tuned.
- [x] **S9 — Seed study + full evaluation** · **GPU (Colab)** · default · depends on: S8
  - *Build:* seeds 43/44 for D2 classification; the full evaluation (val for selection, **test reported once**); transfer matrix, object-level, calibration, McNemar, CPU latency, all to JSON; an old-vs-new comparison table.
  - *Exit:* no notes-only numbers remain.
  - *Rollback:* none needed; additive.
  - *Status, 26 Dec 2026:* **code done** (`objsearch analyze`), tried on the v1 models, where it gives the known results (MobileViT-S on D2: 85.3%). **Done on v2, 27 Dec 2026:** `results/final_test_modern_modern` in the Kaggle output has every number; the main ones are in the README. The old 85.3% was measured on v1 validation photos with 118 classes, so it cannot be compared directly with the new test scores.
- [x] **S10 — Search index** · CPU · default · depends on: S8, S4
  - *Build:* `objsearch build-index` with CLIP vectors from the pinned snapshot and a manifest. It builds two indexes:
    - **v1 val pool, from the existing v1 D2 checkpoints**, for S11's regression check;
    - **v2 test pool, from the S8 checkpoints**, for the benchmark and for serving.
  - *TDD:*
    - Shapes and dtypes.
    - The cache invalidates when the checkpoint or pool hash changes.
    - A load time under 2 s on CPU.
  - *Rollback:* rebuild from the previous manifest.
  - *Status, 26 Dec 2026:* **code done** (`objsearch build-index`). An index with the same checkpoints, data, split and CLIP version is not rebuilt. **Done on v2, 27 Dec 2026:** `index/best` in the Kaggle output, over the 1,756 test photos.
- [x] **S11 — Retrieval re-benchmark** · CPU · default · depends on: S10
  - *Build:* `retrieval/benchmark`.
  - *TDD:*
    - `@data` regression: the old D2 MobileViT-S checkpoints on the v1 val pool reproduce P@5 0.728 and R@10 0.484 (±0.005).
    - Then the new checkpoints and CLIP on the v2 test pool.
  - *Exit:* a valid CLIP P@5 / R@10 and fine-tuned scores on v2 test, in JSON.
  - *Rollback:* trivial.
  - *Status, 26 Dec 2026:* **code done** (`objsearch benchmark`, `search`, `predict`). The regression is met on this Mac's GPU: with the notebook's 50 queries, P@5 0.728 and R@10 0.4843, the saved values. The new query builder breaks ties by name, so 46 of its 50 queries are the notebook's. On those photos CLIP zero-shot gets P@5 0.468 (new queries); the old 0.0 was a bug. **Done on v2, 27 Dec 2026** (test photos, 50 queries; P@5 / R@10): DeiT-Tiny 0.784 / 0.563, MobileViT-S 0.776 / 0.553, CLIP zero-shot 0.556 / 0.364.
- [x] **S12 — Inference API + mounted UI** · CPU · **strongest tier** · depends on: S10
  - *Build:* `serving/*` per §4.1–4.3, with Gradio mounted at `/ui`.
  - *TDD:*
    - Contract tests for every endpoint and error code with stub models.
    - Both, neither or one of `query`/`fields` → 422/200.
    - Oversize, wrong type, decompression bomb.
    - Path containment; 429; queue full → 503.
    - The predict path downsizes to 96.
    - One integration test with a tiny real checkpoint.
  - *Adds:* `/ecc:security-review`.
  - *Exit:* on this Mac's CPU, single worker, over 200 requests: p95 ≤ 50 ms for `/v1/search` with fields, ≤ 200 ms for text search, and ≤ 400 ms for `/v1/predict`. These are targets: the notes measured 55–106 ms per model per photo, and predict runs two models.
  - *Rollback:* the demo notebook remains.
  - *Status, 27 Dec 2026:* built (`objsearch serve`). Measured over 200 requests with the rate limit off, p95: fields 0.7 ms, text 7.3 ms, predict 13.6 ms with DeiT-Tiny and 68.9 ms with MobileViT-S. Security review done; accepted: a photo may have up to 50 million pixels (about 150 MB while it is opened, two at a time), and clients behind one proxy share a rate limit. The page is the demo page moved to `/ui` instead of Gradio: it needs no extra libraries and can run under a strict content policy. `/v1/health` stays open without a key, for Docker's health check. Results also carry the caption, and errors 403, 405 and 408 were added. `/v1/classes` gives a readable `name` instead of `off_pool`, because the index does not know which classes are off-pool.
- [ ] **S13 — Docker, docs, report** · CPU · default · depends on: S9, S11, S12
  - *Build:* `Dockerfile.serve` (checkpoints + pinned CLIP inside, offline); README; the report and interview notes updated with the S9/S11 numbers.
  - *TDD:* an end-to-end smoke test: the container starts, `/v1/health` returns 200, one search returns 5 results.
  - *Adds:* `/ecc:save-session`.
  - *Exit:* one command starts the service; CI green.
  - *Rollback:* tag the previous release.
  - *Status, 27 Dec 2026:* `docker/Dockerfile.serve` and a CI job that builds and tries it with tiny models are written, but no image has been built yet: the Mac used has no Docker, so the same steps were only rehearsed in a clean Python environment. Tick this step when the CI job passes. The report is complete.

### Session prompts (one step per session; each is self-contained)

1. `Read plans/object-image-search-engine-blueprint.md and do step S1 only. Merge the plan to main first, use /ecc:tdd-workflow, and stop at S1's exit criteria.`
2. `Read the blueprint and do step S2 only. The golden v1 counts are 11,848 rows, 118 classes and val 2,429; output must stay identical except the deduplicated class_mapping.csv.`
3. `Read the blueprint and do step S3 only. Report both macro-F1 conventions; every metric writes JSON.`
4. `Read the blueprint and do step S4 only. Pin the CLIP revision; unit tests must not download weights.`
5. `Read the blueprint and do step S5 only. Tooling and v2 split code; do not edit any real overrides yet.`
6. `Read the blueprint and do step S6 for team <N> only. Generate its contact sheets, record overrides with reviewer and date, and open one PR.`
7. `Read the blueprint and do step S7 only. Finish with a 1-epoch Colab smoke run on v1.`
8. `Read the blueprint and do step S8 only, on Colab. Resume from Drive if a session drops.`
9. `Read the blueprint and do step S9 only, on Colab. Report test metrics once; select on val only.`
10. `Read the blueprint and do step S10 only.`
11. `Read the blueprint and do step S11 only. First reproduce P@5 0.728 on the v1 val pool.`
12. `Read the blueprint and do step S12 only. Run /ecc:security-review before opening the PR.`
13. `Read the blueprint and do step S13 only, and finish with /ecc:verification-loop and /ecc:save-session.`

---

## Persisting this blueprint

1. Run **`/ecc:save-session`** now. It writes this session's state to `~/.claude/session-data/` **on this Mac**.
2. Next time, start a session in this folder, run **`/ecc:resume-session`**, and paste the prompt for the step.
3. Because session data stays on this Mac, Colab steps (S8, S9) rely on this file instead. Merge it to `main` in S1 so every machine has the same plan. Nothing has been committed yet.

## Review log

**Draft 1** was written from the code and the saved results. The architect and planner agents then reviewed it (read-only), each claim was checked against the repo, and all findings were applied in this version.

**`ecc:architect`** (10 findings, none critical). Changes made:
- Per-photo class overrides for the 5 split raw labels.
- Pinned, offline CLIP weights.
- Gradio mounted in-process, so auth and rate limits apply to it.
- A bounded executor with 503 on overload.
- Search body takes exactly one of query or fields; full error codes; consistent field names.
- Promotion on val only, with test reported once.
- Dataset v1 frozen and v2 versioned.
- ER key fixes: the (raw, class) mapping key, the EVALUATION key, `image_id`, an optional duplicate link.
- The predict path downsizes to 96.
- The `CLASS` entity rename. This had also been caught by the render check: `CLASS` is reserved in Mermaid 11.
- The Colab container link corrected.

**`ecc:planner`** (10 findings). Changes made:
- The CLIP fix (S4) and the re-benchmark on the new pool (S11) split into separate steps.
- `scorer.py` placed in a step.
- The 0.728 regression check recomputed from checkpoints.
- An MD5 data manifest. A later check found the data is already tracked in git, so the planned Drive fetch was dropped and the golden tests run in CI.
- A Colab parity check in S1.
- Review tooling (S5) split from human relabeling (S6), with a verification gate.
- CI moved into S1.
- Shared files created once in S1; S7 now depends on S2 and S3.
- A 1-epoch Colab smoke run; resumable retraining split from the seed study.
- Consistent per-step commands.
- Measurable S12 latency targets; one step per prompt; the plan merged to `main` before work starts.

**Final check** (advisor pass). Changes made:
- Data location corrected: it is in git.
- S6's verification gate made non-circular: val and test come only from verified objects.
- The D1 missing-sneaker defect recorded, with a test in S5.
- S3's macro-F1 test made writable: it checks the relation between the two conventions.
- An S7 parity exit added: reproduce 85.3% / 0.751 before any GPU time.
- S10's v1 index built from the old checkpoints.
- Per-version split assignment in the ERD.

**Mermaid check:** all diagram blocks parse and render with Mermaid 11.16.1, from a local copy run in headless Chrome.
