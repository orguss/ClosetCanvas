# Closet Canvas: Data Flow

## Overview

This document describes how data moves through Closet Canvas, from the original Amazon product and review datasets to the curated clothing catalog, processed product data, multimodal embeddings, category discovery, personalized recommendations, and preference learning. It is deliberately limited to the **data lifecycle** and does not describe the full project architecture, deployment topology, or model implementation.

Closet Canvas primarily uses product metadata and images to represent clothing items, combining this information with users’ ranked preferences to generate personalized recommendations. The data flow covers the key stages of ingestion, processing, storage, training, and serving, ensuring that product information and user preferences are effectively utilized to support recommendation requests.

User interactions and feedback are captured and fed back into the system to support continuous improvement and adapt recommendations to evolving preferences. The flowchart provides a clear visual representation of how data moves between these stages, illustrating how Closet Canvas manages data efficiently to deliver relevant, personalized recommendations over time.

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

        META --> INGEST["Ingest and Profile Metadata<br/>Validate fields, IDs and duplicates"]

        INGEST --> CLASSIFY["Classify Clothing Products<br/>Titles, descriptions, features,<br/>attributes and image evidence"]

        URLS --> DOWNLOAD["Download and Validate Images"]
        DOWNLOAD --> CLASSIFY

        CLASSIFY -->|Accepted| CATALOG["Raw Clothing Catalog"]
        CLASSIFY -->|Ambiguous or conflicting| REVIEW["Manual Review"]
        DOWNLOAD -->|Failed or corrupt| REVIEW

        REVIEW -->|Accepted| CATALOG
        REVIEW -->|Rejected| REJECT["Exclude Product"]
        REVIEW -->|Unresolved| QUEUE["Unresolved Review Queue"]

        CLASSIFY --> AUDIT["Classification Audit"]
        REVIEW --> AUDIT
    end

    %% =================================================
    %% 3. PROCESSED DATASETS
    %% =================================================
    subgraph PROCESSED["03  PROCESSED DATASETS"]
        direction TB

        CATALOG --> PRODUCTS["processed_products_v1.parquet<br/><br/>parent_asin · title · features_text<br/>images · categories · clothing_type"]

        REV --> FILTER["Filter Reviews<br/>Match accepted parent_asin"]

        CATALOG --> FILTER

        FILTER --> JOIN["Validate Product-Review Join<br/>Check unmatched IDs and coverage"]

        JOIN --> INTERACTIONS["processed_interactions_v1.parquet<br/><br/>user_id · parent_asin<br/>rating · timestamp"]
    end

    %% =================================================
    %% 4. EMBEDDING GENERATION
    %% =================================================
    subgraph EMBEDDINGS["04  EMBEDDING GENERATION"]
        direction TB

        PRODUCTS --> TEXT["Prepare Text<br/>title + features_text"]
        PRODUCTS --> IMAGES["Prepare Product Images"]

        TEXT --> TEXTENC["Text fusion (deferred, ADR 0001)"]
        IMAGES --> IMAGEENC["EmbeddingGemma-2 Image Encoder"]

        TEXTENC --> TEXTVEC["Text Embeddings"]
        IMAGEENC --> IMAGEVEC["Image Embeddings"]

        TEXTVEC --> STORE["Embedding Store<br/>Aligned by parent_asin"]
        IMAGEVEC --> STORE
    end

    %% =================================================
    %% 5. OFFLINE DATA AND EVALUATION
    %% =================================================
    subgraph OFFLINE["05  OFFLINE PREFERENCE DATA"]
        direction TB

        INTERACTIONS --> HIST["Historical User Interactions"]
        HIST --> PREP["Prepare Preference Data<br/>Ratings as historical preference proxies"]

        STORE --> EVAL["Offline Recommendation Evaluation"]
        PREP --> EVAL

        EVAL --> METRICS["Evaluate Recommendation Quality<br/>Compare models and parameters"]

        PREP -.-> SIM["Optional Preference Simulation"]
        SIM -.-> EVAL
    end

    %% =================================================
    %% 6. ONLINE RECOMMENDATION
    %% =================================================
    subgraph ONLINE["06  ONLINE RECOMMENDATION"]
        direction TB

        USER["User Request and Preference State"]

        USER --> FILTERING["Candidate Filtering<br/>Use clothing_type"]

        STORE --> SCORING["Recommendation Scoring<br/>Product representations + preferences"]

        FILTERING --> SCORING

        SCORING --> SLATE["Rank and Display Recommendation Slate"]

        SLATE --> IMPRESSION["Record Recommendation Impression<br/>Item IDs, display order, timestamp,<br/>context and model version"]

        SLATE --> FEEDBACK["Capture User Ranking"]

        FEEDBACK --> UPDATE["Update Session Preference State"]
        UPDATE --> SCORING

        FEEDBACK --> PROFILE["Update Persistent User Preference"]

        IMPRESSION --> LOGS["Online Interaction Logs"]
        FEEDBACK --> LOGS
    end

    %% =================================================
    %% 7. FUTURE POLICY LEARNING
    %% =================================================
    subgraph LEARNING["07  FUTURE POLICY LEARNING"]
        direction TB

        LOGS --> TRAJECTORIES["Construct Learning Trajectories<br/>State, slate, ranking/reward,<br/>next state and policy metadata"]

        TRAJECTORIES --> POLICY["Offline Policy Evaluation<br/>RL / Contextual-Bandit Training"]

        POLICY --> UPDATED["Updated Recommendation Policy"]
        UPDATED --> SCORING
    end

    %% =================================================
    %% 8. QUALITY AND VERSIONING
    %% =================================================
    subgraph QUALITY["08  DATA QUALITY AND VERSIONING"]
        direction TB

        CHECKS["Validate Data and Processing<br/>Classification, images, joins,<br/>embeddings and interaction logs"]

        VERSION["Track Dataset, Model and<br/>Preprocessing Versions"]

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
    STORE -.-> CHECKS
    LOGS -.-> CHECKS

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
    class TEXT,IMAGES,TEXTENC,IMAGEENC,TEXTVEC,IMAGEVEC,STORE embedding
    class HIST,PREP,EVAL,METRICS,SIM offline
    class USER,FILTERING,SCORING,SLATE,IMPRESSION,FEEDBACK,UPDATE,PROFILE,LOGS online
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

## Components and Stages:

Closet Canvas consists of three primary components:

- **Offline:** Data preparation, from source datasets through raw curation, four-way catalog partitioning, processed datasets, and embeddings.

- **Online:** Recommendation, from user profile and clothing-category selection through size eligibility, ranked recommendation slates, and session-level preference learning.

- **Feedback and learning:** Preserves user interactions, updates persistent preferences at session end, and feeds offline evaluation and future reinforcement-learning or contextual-bandit experiments.

## Stage 1: Source Data

Acquire the source product metadata, review records, and product image references from the Amazon Reviews 2023 dataset.

- Preserve the original JSONL files as immutable source data.
- Use Parquet as the primary format for downstream processing.
- Validate schemas, identifiers, record counts, and duplicate records.
- Track source files, processing batches, and checkpoints to support resumable ingestion.

**Output:** Validated source records ready for curation.

## Stage 2: Raw Catalog Curation

Identify products that belong to the target clothing catalog using product titles, descriptions, features, structured details, category information, and images.

- Include supported garments across genders and age groups.
- Exclude shoes, jewelry, bags, and other non-target accessories.
- Do not rely exclusively on category labels for classification.
- Route ambiguous or insufficiently supported products to manual review.
- Keep technical failures separate from classification decisions. An image download failure must not automatically reject a product.
- Record classification outcomes, reasons, evidence, and processing versions for traceability.

**Output:** An accepted raw clothing catalog, with rejected and unresolved products tracked separately.

## Stage 3: Image Retrieval and Validation

Retrieve product images when required for classification, visual processing, or embedding generation.

- Prefer valid high-resolution images when available.
- Validate downloads for availability, readability, format, dimensions, and completeness.
- Retry transient failures and record persistent failures.
- Preserve the association between each image and its product identifier.
- Route products to manual review when unavailable or unusable images prevent reliable classification.

**Output:** Validated product images and image-status records linked to product identifiers.

## Stage 4: Processed Datasets

Transform accepted raw products and their associated reviews into compact, versioned datasets for downstream processing.

### Processed Products

One row per `parent_asin`, containing:

`parent_asin`, `title`, `features_text`, `images`, `categories`, `clothing_type`

- Normalize product titles and feature text.
- Retain the original category hierarchy.
- Use `clothing_type` for product classification and candidate filtering.
- Keep classification audit information in the raw layer.

### Processed Interactions

One row per review or interaction, containing:

`user_id`, `parent_asin`, `rating`, `timestamp`

- Retain interactions associated with products in the curated catalog.
- Validate identifier coverage and join integrity using `parent_asin`.
- Keep product and interaction datasets separate, linked through `parent_asin`.

**Output:**
- `processed_products_v1.parquet`
- `processed_interactions_v1.parquet`

## Stage 5: Embedding Generation

Generate one image embedding per processed product using EmbeddingGemma-2 (768-d, Matryoshka 256-d truncation). Text fusion is deferred; see `docs/adr/0001-embedding-choice.md`.

- Encode `title` and `features_text` to generate text embeddings.
- Encode available product images to generate image embeddings.
- Keep text and image embeddings separate and align them through `parent_asin`.
- Maintain product-to-vector mappings.
- Record model, preprocessing, and dataset versions.
- Track missing images and failed embedding jobs.

**Output:** Versioned text and image embedding stores linked to the processed product catalog.

## Stage 6: Offline Preference Data and Evaluation

Use historical product interactions to support initial preference analysis and offline recommender evaluation.

- Match historical ratings to curated products through `parent_asin`.
- Treat Amazon ratings as historical preference proxies, not explicit rankings or logged recommendation actions.
- Validate interaction coverage and preserve signal provenance.
- Prepare suitable user-level data splits for training and evaluation.
- Use preference simulation where necessary for early experiments, while keeping simulated feedback separate from real user interactions.

**Output:** Validated offline interaction data and evaluation datasets.

## Stage 7: Online Recommendations and User Feedback

Generate personalized recommendation slates using the processed catalog, embedding stores, and current user preferences.

1. Receive the user's request and load the relevant preference state.
2. Retrieve eligible candidates using `clothing_type` and configured constraints.
3. Score and rank candidates using product embeddings and the current preference representation.
4. Display a recommendation slate and record its products, display order, timestamp, and model or policy version.
5. Capture the user's ranking of the displayed products.
6. Validate the ranking and update the session preference representation.
7. Persist eligible preference updates and retain the complete impression and feedback history.

Maintain separate records for persistent user preferences, temporary session preferences, recommendation impressions, and explicit ranking events.

**Output:** Recommendation impressions, validated ranking events, and updated user preference states.

## Stage 8: Future Learning and Policy Improvement

Use validated online interaction logs to support future contextual bandit and reinforcement learning experiments.

- Construct learning records from recommendation context, displayed slates, user rankings or derived rewards, subsequent states, and policy versions.
- Preserve impression details and propensity information where available.
- Use the resulting data for offline policy evaluation and future policy training.
- Validate updated policies before integrating them into the online recommendation system.

This stage represents a future extension. The initial system uses embedding-based recommendation and preference updates. Historical Amazon ratings alone do not provide the logged actions and feedback required for genuine online reinforcement learning.

## Cross-Cutting: Data Quality and Versioning

Apply validation and version tracking throughout the pipeline.

- Validate record counts, identifier integrity, classification quality, image availability, join coverage, and embedding completeness.
- Track dataset, model, preprocessing, and policy versions.
- Maintain audit records for rejected, unresolved, unmatched, and failed records.
- Monitor data quality and consistency between offline processing and online recommendations.
## Session data and the evaluation log (current)

Session data (preference state, slates, interactions, feedback) lives in one directory per
session under `data/local/sessions/`. Stop deletes it, and so does starting or stopping the
server (`docs/adr/0009-session-scoped-local-data.md`). The anonymized evaluation log
(`data/local/evaluation/rounds.jsonl`, `surveys.jsonl`) is kept; its fields are listed in
`docs/pilot-data-notice.md`. Earlier references to a per-user storage directory describe the
previous layout.
