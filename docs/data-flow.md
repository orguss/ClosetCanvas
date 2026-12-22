# Closet Canvas: Data Flow

## Overview

This document follows data from the Amazon Reviews 2023 product and review files to the
processed datasets, then from the 1,000-item catalog the app serves through a recommendation
session to the evaluation log. It covers the data lifecycle only, and leaves out
architecture, deployment and model internals.

## Data Pipeline Diagram

```mermaid
flowchart TD

    %% =================================================
    %% 1. SOURCE DATA
    %% =================================================
    subgraph SOURCE["01  SOURCE DATA"]
        direction LR
        META["Amazon Product Metadata<br/>JSONL + Parquet"]
        REV["Amazon Reviews<br/>JSONL + Parquet"]
        URLS["Product Image URLs"]
    end

    %% =================================================
    %% 2. RAW DATA PREPARATION
    %% =================================================
    subgraph RAW["02  RAW DATA PREPARATION"]
        direction TB

        META --> INGEST["Filter Metadata<br/>Usable image URL and parent_asin"]

        INGEST --> CLASSIFY["Classify Clothing Products<br/>Text rules, then an image model<br/>when the text is unclear"]

        URLS --> DOWNLOAD["Download and Validate Images"]
        DOWNLOAD --> CLASSIFY

        CLASSIFY -->|Accepted| CATALOG["Accepted<br/>raw_metadata_V2.parquet"]
        CLASSIFY -->|Excluded| REJECT["Rejected<br/>rejected_metadata_V2.parquet"]
        CLASSIFY -->|Ambiguous or conflicting| REVIEW["Manual Review"]
        DOWNLOAD -->|Failed or corrupt| REVIEW

        REVIEW -->|Accepted| CATALOG
        REVIEW -->|Rejected| REJECT
        REVIEW -->|Unresolved| QUEUE["Unresolved<br/>review_metadata_V2.parquet"]

        CLASSIFY --> AUDIT["Classification Evidence<br/>Columns on every output row"]
        REVIEW --> AUDIT
    end

    %% =================================================
    %% 3. PROCESSED DATASETS
    %% =================================================
    subgraph PROCESSED["03  PROCESSED DATASETS"]
        direction TB

        CATALOG --> PRODUCTS["processed_metadata_v1.parquet<br/><br/>parent_asin · title · features_text<br/>images · categories · clothing_type"]

        REV --> FILTER["Filter Reviews<br/>Keep accepted parent_asin"]

        CATALOG --> FILTER

        FILTER --> JOIN["Validate Product-Review Join<br/>Every parent_asin in processed metadata"]
        PRODUCTS --> JOIN

        JOIN --> INTERACTIONS["processed_reviews_v1.parquet<br/><br/>user_id · parent_asin<br/>rating · timestamp"]
    end

    %% =================================================
    %% 4. SERVED CATALOG
    %% =================================================
    subgraph EMBEDDINGS["04  SERVED CATALOG (built outside this repository)"]
        direction TB

        SAMPLE["Working-Set Sample<br/>catalog.sample.parquet"]

        SAMPLE --> IMAGEENC["EmbeddingGemma-2<br/>Image input only"]

        IMAGEENC --> STORE["1,000-Item Catalog<br/>embeddinggemma2_1k_v1<br/>768-d and 256-d vectors by parent_asin"]
    end

    %% =================================================
    %% 5. OFFLINE EVALUATION
    %% =================================================
    subgraph OFFLINE["05  OFFLINE EVALUATION"]
        direction TB

        STORE --> SIM["Simulated Users<br/>Known utility per persona"]

        SIM --> BENCH["Benchmark and Sweeps<br/>Regret, retention, coverage"]

        BENCH --> METRICS["Run Summaries<br/>docs/results/"]
    end

    %% =================================================
    %% 6. ONLINE SESSION
    %% =================================================
    subgraph ONLINE["06  ONLINE SESSION"]
        direction TB

        USER["Department Answer and<br/>Onboarding Picks"]

        USER --> FILTERING["Candidate Filtering<br/>department, showing cap"]

        STORE --> FILTERING

        FILTERING --> SCORING["Score and Build Slate<br/>Learned or uniform random arm"]

        SCORING --> SLATE["Show Slate<br/>Model or shuffled order"]

        SLATE --> FEEDBACK["Capture User Ranking"]

        FEEDBACK --> UPDATE["Update Session Preference"]
        UPDATE --> SCORING

        SLATE --> SESSION["Session Data<br/>Deleted at Stop"]
        UPDATE --> SESSION

        FEEDBACK --> LOGS["Evaluation Log<br/>rounds.jsonl · surveys.jsonl"]
    end

    %% =================================================
    %% 7. FUTURE POLICY LEARNING
    %% =================================================
    subgraph LEARNING["07  FUTURE POLICY LEARNING"]
        direction TB

        LOGS --> TRAJECTORIES["Construct Learning Records<br/>Slate, ranking, preference hash<br/>and policy version"]

        TRAJECTORIES --> POLICY["Offline Policy Evaluation<br/>RL / Contextual-Bandit Training"]

        POLICY --> UPDATED["Updated Recommendation Policy"]
        UPDATED -.-> SCORING
    end

    %% =================================================
    %% 8. QUALITY AND VERSIONING
    %% =================================================
    subgraph QUALITY["08  DATA QUALITY AND VERSIONING"]
        direction TB

        CHECKS["Validate in Each Script<br/>Counts, IDs, joins"]

        VERSION["Versions<br/>File names, catalog manifest,<br/>run manifests, policy_version"]

        CHECKS --> VERSION
    end

    %% =================================================
    %% QUALITY CONTROL CONNECTIONS
    %% =================================================
    CATALOG -.-> CHECKS
    AUDIT -.-> CHECKS
    JOIN -.-> CHECKS
    PRODUCTS -.-> CHECKS
    INTERACTIONS -.-> CHECKS
    STORE -.-> VERSION
    METRICS -.-> VERSION
    LOGS -.-> VERSION

    %% =================================================
    %% NODE COLORS
    %% =================================================
    classDef source fill:#263750,stroke:#6686B2,color:#E6EDF7,stroke-width:1.5px
    classDef raw fill:#173D3B,stroke:#3D9B8D,color:#D9F3ED,stroke-width:1.5px
    classDef review fill:#49391F,stroke:#C69A50,color:#FCECCB,stroke-width:1.5px
    classDef processed fill:#382C50,stroke:#9478C2,color:#EEE5FF,stroke-width:1.5px
    classDef embedding fill:#1E3B54,stroke:#5795C2,color:#DCEEFF,stroke-width:1.5px
    classDef offline fill:#3B3050,stroke:#987AC0,color:#F0E7FF,stroke-width:1.5px
    classDef online fill:#25442F,stroke:#68A779,color:#E0F4E4,stroke-width:1.5px
    classDef learning fill:#4A2B36,stroke:#C27383,color:#FFE5EA,stroke-width:1.5px
    classDef quality fill:#353B43,stroke:#89939E,color:#E8EDF2,stroke-width:1.5px

    class META,REV,URLS source
    class INGEST,CLASSIFY,DOWNLOAD raw
    class CATALOG,AUDIT,REVIEW,REJECT,QUEUE review
    class FILTER,JOIN,PRODUCTS,INTERACTIONS processed
    class SAMPLE,IMAGEENC,STORE embedding
    class SIM,BENCH,METRICS offline
    class USER,FILTERING,SCORING,SLATE,FEEDBACK,UPDATE,SESSION,LOGS online
    class TRAJECTORIES,POLICY,UPDATED learning
    class CHECKS,VERSION quality

    %% =================================================
    %% SUBGRAPH BACKGROUNDS
    %% =================================================
    style SOURCE fill:#111D30,stroke:#52749E,stroke-width:1.5px,color:#E6EDF7
    style RAW fill:#102B2A,stroke:#398477,stroke-width:1.5px,color:#D9F3ED
    style PROCESSED fill:#211B30,stroke:#8064A8,stroke-width:1.5px,color:#EEE5FF
    style EMBEDDINGS fill:#12283A,stroke:#4383B5,stroke-width:1.5px,color:#DCEEFF
    style OFFLINE fill:#241D32,stroke:#8566A8,stroke-width:1.5px,color:#F0E7FF
    style ONLINE fill:#172B20,stroke:#548B59,stroke-width:1.5px,color:#E0F4E4
    style LEARNING fill:#301B24,stroke:#B85C63,stroke-width:1.5px,color:#FFE5EA
    style QUALITY fill:#242A32,stroke:#777F89,stroke-width:1.5px,color:#E8EDF2

    %% =================================================
    %% DARK CANVAS
    %% =================================================
    %%{init: {
        "theme": "base",
        "themeVariables": {
            "background": "#0B1120",
            "primaryColor": "#263750",
            "primaryTextColor": "#E6EDF7",
            "primaryBorderColor": "#6686B2",
            "lineColor": "#718096",
            "secondaryColor": "#173D3B",
            "tertiaryColor": "#211B30",
            "clusterBkg": "#111827",
            "clusterBorder": "#475569",
            "titleColor": "#F1F5F9",
            "edgeLabelBackground": "#1E293B",
            "fontFamily": "Inter, Segoe UI, sans-serif",
            "fontSize": "13px"
        },
        "flowchart": {
            "curve": "basis",
            "nodeSpacing": 35,
            "rankSpacing": 45,
            "htmlLabels": true
        }
    }}%%
```

## Components

- **Data preparation:** source files, raw curation into three outputs (accepted, rejected,
  unresolved), and the processed metadata and review datasets.
- **Served catalog:** the 1,000-item catalog with its image embeddings, built outside this
  repository.
- **Session:** the department question and onboarding, ranked slates, and a preference that
  lives only as long as the session.
- **Evaluation:** the offline benchmark on simulated users, and the evaluation log of ranked
  rounds and survey answers (`docs/evaluation.md`).

## Stage 1: Source Data

The source is the Amazon Reviews 2023 product metadata, reviews and image URLs.
`scripts/source_data/` converts the JSONL files to Parquet with DuckDB and checks the
record count and schema (`convert_source_to_parquet.py`), compares every Parquet value with
its JSONL source (`validate_source_values.py`), and tabulates row counts and columns
(`generate_file_inventory.py`). The JSONL files are kept unchanged.

**Output:** source metadata and reviews in Parquet.

## Stage 2: Raw Catalog Curation

- `scripts/raw_data/create_raw_metadata_v1.py` drops records without a usable HTTP(S) image
  URL or without a `parent_asin`, and drops the `price`, `videos`, `bought_together`,
  `subtitle` and `author` columns.
- `scripts/raw_data/create_raw_metadata_v2.py` classifies the remaining products. Text rules
  decide first. When the text is unclear, it downloads the product image and scores it with
  Marqo-FashionSigLIP. Ambiguous products go to a local Gradio review page, whose accept or
  reject decisions are stored in SQLite. A failed image download sends the product to
  review. Garments are kept; shoes, jewelry, bags, hats, underwear and other accessories are
  excluded.
- `scripts/raw_data/create_raw_review_v1.py` keeps the source reviews whose `parent_asin` is
  in the accepted metadata.

**Output:** three files in `data/raw/metadata_v2/`: `raw_metadata_V2.parquet` (accepted),
`rejected_metadata_V2.parquet` and `review_metadata_V2.parquet` (unresolved). Every row
carries its classification evidence: `clothing_type`, method, reason, score, image status
and classifier version.

## Stage 3: Processed Datasets

### Processed Metadata

`scripts/processed_data/create_processed_metadata_v1.py` writes one row per `parent_asin`:

`parent_asin`, `title`, `features_text`, `images`, `categories`, `clothing_type`

- `features_text` joins the non-empty `features` values with newlines; the text itself is
  unchanged.
- `categories` and `images` keep their source values.
- A duplicate `parent_asin` fails the run.
- Classification evidence stays in the raw layer.

### Processed Reviews

`scripts/processed_data/create_processed_review_v1.py` writes one row per review:

`user_id`, `parent_asin`, `rating`, `timestamp`

- Every `parent_asin` must exist in the processed metadata, or the run fails.
- Repeated user-product reviews and users with one review are kept.
- Ratings and timestamps keep their source values.

**Output:**
- `data/processed/processed_metadata_v1.parquet`
- `data/processed/processed_reviews_v1.parquet`

No code in this repository reads the processed files.

## Stage 4: Served Catalog and Embeddings

No code in this repository builds embeddings. The app and the benchmark read the 1,000-item
catalog in `data/embeddings/embeddinggemma2_1k_v1/` (ADR 0001):

- `product_catalog.parquet`: product metadata, including `parent_asin`, `title`,
  `features_text`, `categories`, `clothing_type`, `department` and `main_image_url`;
- `product_embeddings.npy`: one 768-d image embedding per product from EmbeddingGemma-2;
- `product_embeddings_256.npy`: the 256-d Matryoshka truncation;
- `product_ids.json`: the `parent_asin` of each embedding row;
- `manifest.json`: model snapshot, input format and counts (500 Men, 500 Women).

Text is not embedded. The manifest names the source as a working-set sample,
`catalog.sample.parquet`, built outside this repository. `department` (Men or Women) comes
with that sample; no script here writes it. The Amazon metadata holds a `Department` entry
inside `details` (values such as `womens`, shown in
`scripts/raw_data/view_raw_metadata_v1.ipynb`); how the sample derived its column is not
recorded here.

`scripts/cache_images.py` downloads each product's main image to `data/images/`, so the app
can serve images locally.

## Stage 5: Offline Evaluation

The benchmark runs simulated users against the served catalog (`docs/evaluation.md`). Their
utility comes from random catalog items used as anchors, the catalog's `department` and
`clothing_type`, and per-item noise. No Amazon rating enters it, and simulated feedback never
enters the evaluation log. Results are in `docs/results/` and `docs/benchmark-results.md`.

`scripts/fit_personas.py` fits one anchor per user from a ratings file and reports how
coherent the anchors are. The benchmark does not use the fitted anchors.

## Stage 6: Online Session

1. The tester answers Men, Women or Prefer not to say. Men or Women filters every slate of
   the session.
2. The tester picks 3 of 9 products from a fixed template. The picks seed the session's
   preference.
3. Candidates are the products of the session's department (matched against a product's
   `department`, `main_category` and `categories`) shown fewer than twice. The learned arm
   takes the 100 closest to the preference; the random arm draws uniformly.
4. The policy scores the candidates and builds a slate of five, stored in session data with
   its selection probabilities. The tester sees it in model order or shuffled.
5. The tester's ranking updates the session's preference and policy state, and one line is
   appended to `data/local/evaluation/rounds.jsonl`.
6. Stop appends a stop line and, if given, the survey answer to `surveys.jsonl`, then deletes
   the session directory.

Session data (preference, slates, rankings) lives in one directory per session under
`data/local/sessions/`. Stop deletes it, and so does starting or stopping the server
(`docs/adr/0009-session-scoped-local-data.md`). No preference outlives its session. The
evaluation log is kept; `docs/pilot-data-notice.md` lists its fields.

**Output:** the evaluation log: anonymized ranked rounds, stops and survey answers.

## Stage 7: Future Learning and Policy Improvement

A later extension can build learning records from the evaluation log (displayed slate,
ranking, preference hash, policy version) for contextual-bandit or reinforcement
learning experiments, and validate updated policies before serving them. The log holds no
selection probabilities, so off-policy evaluation from it would need them logged first.
Historical Amazon ratings do not provide the logged actions and feedback that online
learning needs.

## Cross-Cutting: Data Quality and Versioning

- The pipeline scripts validate their input and output (record counts, identifiers, joins)
  and print a report to the terminal.
- Dataset versions are in the file names (`_v1`, `_V2`).
- The catalog manifest records the embedding model snapshot. Each benchmark run's manifest
  records the git SHA and the config and catalog digests. Each evaluation-log round records
  `policy_name` and `policy_version`.
