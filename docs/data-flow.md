# Closet Canvas: Data Flow

## Overview

This document describes how data moves through Closet Canvas, from the original Amazon product and review datasets to the curated clothing catalog, processed product data, multimodal embeddings, category discovery, personalized recommendations, and preference learning. It is deliberately limited to the **data lifecycle** and does not describe the full project architecture, deployment topology, or model implementation.

Closet Canvas primarily uses product metadata and images to represent clothing items, combining this information with users’ ranked preferences to generate personalized recommendations. The data flow covers the key stages of ingestion, processing, storage, training, and serving, ensuring that product information and user preferences are effectively utilized to support recommendation requests.

User interactions and feedback are captured and fed back into the system to support continuous improvement and adapt recommendations to evolving preferences. The flowchart provides a clear visual representation of how data moves between these stages, illustrating how Closet Canvas manages data efficiently to deliver relevant, personalized recommendations over time.

## Data Pipeline Diagram

```mermaid
flowchart TD
    A["Product Metadata Source<br/>JSONL and Parquet"]
    B["Review Source<br/>JSONL and Parquet"]

    A --> C["Ingestion and Schema Validation"]
    C --> D["Batch Processing and Checkpoints"]
    D --> E["Retrieve Product Images"]
    E --> F["Validate Images and Record Status"]
    F --> G["Multimodal Product Classification"]

    G -->|Accepted| H["Master Raw Clothing Catalog"]
    G -->|Rejected| I["Rejected Products Store"]
    G -->|Uncertain or Image Failure| J["Review Queue"]
    G -->|Operational Failure| K["Error Ledger and Retry"]

    K --> D
    J --> L["Review and Resolution"]
    L --> H
    L --> I
    L --> J

    H --> M["Create Four Raw Catalog Partitions"]

    M --> N1["Male + Unisex Adult"]
    M --> N2["Male + Unisex Child"]
    M --> N3["Female + Unisex Adult"]
    M --> N4["Female + Unisex Child"]

    H --> O["Normalize Product Data"]
    O --> P["Extract Attributes and Size Charts"]
    P --> Q["Master Processed Catalog"]
    Q --> R["Create Four Processed Partitions"]

    R --> S1["Processed Adult Male + Unisex"]
    R --> S2["Processed Child Male + Unisex"]
    R --> S3["Processed Adult Female + Unisex"]
    R --> S4["Processed Child Female + Unisex"]

    B --> T["Validate Review Identifiers"]
    H --> T
    T --> U["Link Reviews to Curated Products"]
    U --> V["Review Join Audit"]

    S1 --> W["Evaluate Embedding Models and Fusion"]
    S2 --> W
    S3 --> W
    S4 --> W

    W --> X1["Embedding Collection 1"]
    W --> X2["Embedding Collection 2"]
    W --> X3["Embedding Collection 3"]
    W --> X4["Embedding Collection 4"]

    W --> Y["Category Discovery and Validation"]
    Y --> Z["Versioned Taxonomy and Category Mappings"]

    X1 --> AA["Online Retrieval"]
    X2 --> AA
    X3 --> AA
    X4 --> AA

    Z --> AA
    Q --> AA
    AA --> AB["Eligibility and Size Checks"]
    AB --> AC["Recommendation Slate"]
    AC --> AD["User Ranking Events"]
    AD --> AE["Session Preference Update"]
    AE --> AF{"Continue Session?"}

    AF -->|Yes| AA
    AF -->|No| AG["Session-End Profile Update"]

    AD --> AH["Durable Interaction History"]
    AG --> AI["Persistent Preference Profile"]

    AH --> AJ["Validated Feedback Dataset"]
    U --> AK["Historical Review Signals"]
    AJ --> AL["Offline Evaluation and Future Training"]
    AK --> AL
```

## Components and Stages:

Closet Canvas consists of three primary components:

- **Offline:** Data preparation, from source datasets through raw curation, four-way catalog partitioning, processed datasets, and embeddings.

- **Online:** Recommendation, from user profile and clothing-category selection through size eligibility, ranked recommendation slates, and session-level preference learning.

- **Feedback and learning:** Preserves user interactions, updates persistent preferences at session end, and feeds offline evaluation and future reinforcement-learning or contextual-bandit experiments.

**These components are split into the following stages:**

### Stage 1: Ingestion and Source Validation

Ingest the source datasets and validate their schema, identifiers, and record counts. Profile the data to identify missing or malformed records, duplicate identifiers, and other anomalies.

#### 1.1 Ingestion

- Load the source datasets using a Python-based batch pipeline.

- Use Parquet as the primary processing format. Preserve the original JSONL files as immutable source data.

- The ingestion stage must:
    - Validate the expected columns and data types.
    - Count source records and processing records.
    - Identify missing identifiers and malformed records.
    - Detect duplicate identifiers and duplicate records.
    - Record batch boundaries and processing checkpoints.
    - Preserve source identifiers and source provenance.
    - Support restart after an interruption without reprocessing completed work unnecessarily.

- Do not silently discard malformed or incomplete records. Route them to an appropriate error or review dataset with a recorded reason.

#### 1.2 Batch Processing

- Process the catalog in manageable batches rather than loading the entire dataset into memory.

- For every batch, record:
    - Batch identifier.
    - Source file and source partition.
    - Number of input records.
    - Number of successfully processed records.
    - Number of accepted products.
    - Number of rejected products.
    - Number of unresolved records.
    - Number of operational failures.
    - Processing timestamp.
    - Pipeline and configuration version.

- Use checkpoints so that interrupted processing can resume from the last successfully committed batch.

#### 1.3 Record Accountability

- Every source product must have a traceable outcome.

- The primary outcomes are:
    - Accepted into the raw clothing catalog.
    - Rejected as outside the target clothing scope.
    - Routed to the review queue because the classification is uncertain or required evidence is unavailable.
    - Recorded as an operational failure that requires retry or recovery.

- Operational failures are not classification decisions. A failed download or interrupted processing task must not automatically become a rejected product.

- Maintain a reconciliation report that explains the outcome of every input record.

### Stage 2: Image Retrieval and Validation

Product metadata can contain image URLs. The pipeline must retrieve images when they are required for classification, attribute extraction, size-chart extraction, or embedding generation.

#### 2.1 Image Selection

- For a product with one available image and multiple image-resolution variants, prefer the hi_res version when available and valid.

- For products with multiple images:
    - Download and validate all available relevant images needed by the pipeline.
    - Preserve the association between each image and its product identifier.
    - Record the image URL or source reference, selected variant, download status, and validation result.
    - Avoid treating duplicate image URLs as separate unique images without recording that relationship.

- Image downloading and validation should be resumable.

#### 2.2 Image Validation

- Validate that each downloaded image is readable and usable by downstream models.

- Check for:
    - Missing URLs.
    - HTTP or network failures.
    - Timeouts.
    - Corrupt or unsupported image files.
    - Empty or incomplete downloads.
    - Duplicate images.
    - Invalid dimensions or other model-specific input constraints.

- Retry transient failures with bounded retry attempts and backoff. Persistent failures must be recorded in the image status ledger and routed to the review queue when they prevent a reliable classification decision.

- Do not silently skip products with unavailable images.

- If a product cannot be classified due to missing or unusable images, it should be routed to the review queue for manual intervention.

- A product can still be accepted without a usable image only if the classification policy explicitly supports that case and sufficient independent evidence remains. Otherwise, keep the product unresolved until it can be reviewed.

### Stage 3: Product Classification and Raw Dataset Creation

The classification stage determines whether a product belongs in the target clothing catalog. It uses multiple evidence sources, including text, structured attributes, and images.

#### 3.1 Target Product Scope

- The raw clothing dataset should contain garments worn primarily on the torso or legs.

- Examples include:
    - Shirts and tops.
    - Trousers and pants.
    - Jeans.
    - Dresses.
    - Skirts.
    - Jackets.
    - Coats.
    - Other clearly identifiable target garments.

- The following are outside the initial target scope:
    - Shoes.
    - Jewelry.
    - Bags and backpacks.
    - Hats and other standalone accessories.
    - Scarves, gloves, belts, and socks.
    - Other non-target accessories.
    - Products that cannot be reliably identified as supported garments.

- Sets, bundles, costumes, and ambiguous multi-item products require individual evaluation according to the classification policy. Do not accept or reject an entire ambiguous category solely because of its category label.

#### 3.2 Classification Evidence

- Do not rely exclusively on Amazon category labels. They can be broad, inconsistent, or inaccurate for the intended application.

- Use multiple evidence sources where available:
    - Product title.
    - Product description.
    - Features.
    - Structured product details.
    - Existing category hierarchy.
    - Brand and other relevant metadata.
    - Product images.
    - Consistency between textual, structured, and visual evidence.

- The classification process should distinguish the actual product from objects merely shown in the image or mentioned in the description.

- For example, a listing for a shirt should not be rejected because its image also contains a model, trousers, or accessories. Conversely, a bag should not be accepted as a garment because the image shows a person wearing clothing.

#### 3.3 Classification Outcomes

- Each product receives a traceable classification result.

- **Accepted:** The available evidence supports inclusion in the target clothing catalog.

- **Rejected:** The evidence supports exclusion from the target product scope.

- **Review required:** The evidence is ambiguous, conflicting, incomplete, or insufficient for a reliable decision. Image failures that prevent required classification are included here unless the product can be confidently classified using the remaining evidence.

- **Operational failure:** Processing did not complete because of a technical failure. The pipeline records the failure and retries or resumes it separately from classification.

#### 3.4 Classification Quality

- The goal is high-precision classification with minimal false positives and false negatives. However, near-zero error cannot be guaranteed merely by combining a multimodal model with a review queue.

- The pipeline should record the classification model, prompt or rule version, evidence used, confidence or decision score where available, and final disposition.

- Use conservative acceptance thresholds for ambiguous cases. Route uncertain cases to the review queue instead of forcing a decision.

- A small manual inspection of the final dataset is useful as a sanity check, but it does not establish near-zero classification error. Quantitative quality claims require a suitable reference dataset or another defensible validation method. If a manually verified reference set cannot be created, report that limitation and avoid unsupported accuracy claims.

#### 3.5 Raw Catalog Creation

- Accepted products enter the master raw clothing catalog.

- Retain the original metadata fields and add traceability fields where appropriate, such as:
    - Source product identifier.
    - Source record reference.
    - Classification outcome.
    - Classification reason.
    - Classification model or rule version.
    - Image status.
    - Processing batch identifier.
    - Processing timestamp.

- Store rejected products separately. Maintain a review queue for unresolved products and an operational error ledger for technical failures.

- The raw catalog should preserve the information needed to reproduce downstream processing without unnecessarily discarding useful source fields.

### Stage 4: Raw Catalog Partitioning

After raw catalog curation, create four logical catalog partitions:
- Male + Unisex (Adult).
- Male + Unisex (Child).
- Female + Unisex (Adult).
- Female + Unisex (Child).

The adult-versus-child age cutoff has not yet been specified. Keep it configurable and do not hardcode an arbitrary threshold.

#### 4.1 Gender and Age Assignment

- Use supported product metadata and evidence to determine the intended audience.

- Do not infer an unsupported audience from weak signals such as the color of the product or the gender of the model shown in an image.

- Products with unknown, conflicting, or ambiguous audience or age information must remain unresolved until the policy supports a reliable assignment.

#### 4.2 Unisex Products

- Unisex products can appear in both corresponding gender partitions for the same age group.

- Consequently, the four partitions are recommendation views, not necessarily mutually exclusive physical datasets.

- Preserve one canonical product identifier so that duplicated partition membership does not create duplicate product identities in the master catalog.

#### 4.3 Partition Metadata

- Each partition should retain:
    - Canonical product identifier.
    - Assigned audience.
    - Assigned age group.
    - Assignment evidence or reason.
    - Partitioning policy version.
    - Source dataset version.

- Partitioning decisions must be reproducible when the cutoff or audience policy changes.

### Stage 5: Review Association

Filter the source review dataset to reviews that can be reliably associated with curated clothing products.

#### 5.1 Identifier Validation

- Before joining reviews, profile the relationship between asin and parent_asin in both datasets.

- Determine which identifier represents the product record and which represents a product family or variation in the source data.

- Validate:
    - Identifier availability.
    - Duplicate identifiers.
    - One-to-many relationships.
    - Many-to-one relationships.
    - Reviews that match only one identifier.
    - Reviews that match multiple candidate products.
    - Reviews with no matching curated product.

- Do not silently discard ambiguous or unmatched joins. Record their counts and reasons in a join audit.

#### 5.2 Linked Review Dataset

- The linked review dataset should retain relevant original review fields and add association metadata where appropriate.

- Preserve the distinction between:
    - Historical review ratings and review text.
    - Explicit Closet Canvas ranking events.
    - Derived preference labels or training targets.

- These signals have different meanings and must not be treated as interchangeable without a separately justified modeling decision.

#### 5.3 Review Join Audit

- Record:
    - Total source review count.
    - Number of reviews considered for matching.
    - Number of matched reviews.
    - Number of unmatched reviews.
    - Number of ambiguous matches.
    - Number of duplicate or conflicting associations.
    - Join key and join-policy version.

- The join audit must make the coverage and limitations of the linked review dataset measurable.

### Stage 6: Product Processing and Attribute Extraction

The processed catalog is derived from the accepted master raw clothing catalog. It is the primary product dataset used by category discovery, embedding generation, candidate retrieval, and recommendation eligibility checks.

#### 6.1 Text and Metadata Normalization

- Normalize the fields required by downstream processing while preserving the original values when useful for provenance.

- Processing can include:
    - Cleaning and normalizing titles.
    - Normalizing descriptions and feature text.
    - Standardizing category labels.
    - Extracting garment type.
    - Extracting color when supported by evidence.
    - Extracting brand where available.
    - Normalizing prices and currency metadata where possible.
    - Normalizing structured product attributes.
    - Recording missing or conflicting values.
    - Linking validated image metadata.
    - Recording data-processing and taxonomy versions.

- Do not fabricate values when the source data does not support them.

- Retain raw source values alongside normalized values where this helps auditing or later reprocessing.

#### 6.2 Garment Taxonomy

- Use a hybrid category system.

- Start with a predefined taxonomy of supported garment types and broader categories. Then use embedding-based analysis to discover potentially useful subcategories that the initial taxonomy does not adequately represent.

- The predefined taxonomy supplies stable, interpretable labels for retrieval and user selection. Discovered subcategories can expand or refine the taxonomy after validation.

- Do not automatically expose every discovered cluster as a user-facing category.

#### 6.3 Processed Master and Partitions

- Create one processed master catalog and derive the four processed partitions from it.

- The partitions are:
    - Male + Unisex (Adult).
    - Male + Unisex (Child).
    - Female + Unisex (Adult).
    - Female + Unisex (Child).

- Apply the same processing and validation rules across all four partitions.

- Record the processed dataset version, transformation version, and partitioning policy version.

### Stage 7: Size-Chart Extraction and Eligibility

Size information is a recommendation eligibility signal. It must not be confused with a guarantee that a garment will fit a user.

#### 7.1 Size-Chart Sources

- Extract size information from available:
    - Product descriptions.
    - Structured product details.
    - Size-chart text.
    - Product images that contain size charts.

- Image-based extraction may require OCR or a vision-language model. The pipeline should preserve the source and extraction status for every size-chart result.

#### 7.2 Size-Chart Processing

- Where supported by the source, extract and normalize:
    - Size labels.
    - Measurement names.
    - Measurement values.
    - Measurement units.
    - Size-to-measurement relationships.
    - Available garment or body measurement context.
    - Extraction confidence or validation status.
    - Source location and extraction method.

- Do not assume that every size chart uses the same units, measurement conventions, or sizing system.

- The matching rule, measurement tolerances, unit conversion policy, and treatment of inconsistent charts remain to be specified.

#### 7.3 Size Eligibility Outcomes

- Each product considered for a user receives one of three size eligibility outcomes.

- **Compatible:** The available size chart and the user's stored dimensions satisfy the configured matching rule.

- **Incompatible:** The available and sufficiently reliable size information fails the configured matching rule. Exclude this product from the current recommendation slate.

- **Unknown or unverified:** The chart is missing, extraction failed, the information is ambiguous, or the available measurements do not support a reliable decision.

- A missing size chart is not evidence that a product is incompatible. Products marked unknown or unverified may proceed if they pass all other eligibility checks. Clearly mark their size status as unverified.

- A compatibility result indicates compatibility under the configured rule. It does not guarantee actual fit, comfort, or satisfaction.

### Stage 8: Multimodal Embedding Generation

Generate embeddings from the processed product catalog for semantic retrieval and personalized recommendations. The initial model candidate is *EmbeddingGemma 2*. Its suitability for the required image and text modalities must be verified before it is selected as the production model. Do not assume that a candidate model supports both modalities in the required configuration.

#### 8.1 Embedding Modalities

- Evaluate the following representations:
    - Visual embeddings from product images.
    - Text embeddings from product titles, descriptions, features, and selected metadata.
    - Fused representations, where supported by the selected models and validated experiments.

- Keep modality-specific status and failure information so that a missing visual or text embedding is not mistaken for a complete multimodal representation.

#### 8.2 Fusion Strategies

- Evaluate the following strategies before choosing the default:

    - **Weighted concatenation:** Concatenate normalized modality vectors after applying configured weights. This requires a documented treatment of dimensionality and normalization.

    - **Weighted sum:** Combine vectors only when their dimensions and representation spaces make the operation meaningful. Equal dimensions alone do not establish that two embedding spaces can be combined directly.

    - **Separate retrieval with score fusion:** Retrieve candidates separately from visual and text embedding collections, then combine their retrieval scores using a validated fusion rule.

- Compare these strategies using retrieval quality, category coherence, latency, storage requirements, and hardware compatibility.

#### 8.3 Multiple Images per Product

- For products with multiple valid images, evaluate at least two approaches:
    - Normalize and aggregate image embeddings into a product-level representation.
    - Retrieve using individual image embeddings and aggregate scores at the product level.

- Compare normalized mean-pooling with image-level retrieval and score aggregation. Select a default only after measuring the trade-offs.

- Ensure that multiple images from the same product do not unintentionally appear as multiple independent products in the recommendation slate.

#### 8.4 Four Embedding Collections

- Create separate embedding collections for the four processed partitions:
    - Male + Unisex (Adult).
    - Male + Unisex (Child).
    - Female + Unisex (Adult).
    - Female + Unisex (Child).

- Each collection must map every embedding back to the canonical product identifier.

- Store metadata including:
    - Product identifier.
    - Embedding model and version.
    - Modality.
    - Preprocessing version.
    - Vector dimensionality.
    - Image or text source reference.
    - Embedding generation status.
    - Embedding collection version.

- Record failures explicitly and reconcile expected product counts against successfully generated embeddings.

### Stage 9: Category Discovery and Validation

- Use both the predefined taxonomy and embedding-based subcategory discovery.

- A possible discovery process is:
    - Select suitable product representations.
    - Normalize embeddings according to the chosen procedure.
    - Apply a candidate clustering or grouping method.
    - Inspect cluster membership and separation.
    - Generate candidate labels from representative products and available metadata.
    - Evaluate label accuracy and category usefulness.
    - Review ambiguous or low-quality clusters.
    - Version the accepted taxonomy and product-category mappings.

- Evaluate clusters for semantic coherence, category purity, stability, and usefulness for user-facing selection and retrieval.

- Do not treat every cluster as a valid category. Some clusters may reflect background, photography style, brand, or other irrelevant visual features rather than garment type.

- Store taxonomy definitions and product-category mappings separately from the source product records so that taxonomy revisions do not require destructive changes to the original catalog.

### Stage 10: Online Recommendation

The online recommendation system will utilize the processed and validated data to generate personalized product recommendations for each user.

#### 10.1 Login and Session Initialization

- When a user logs in, create or resume an appropriate application session.

- Load the user's persistent preference profile if one exists. Keep persistent preferences separate from temporary session state.

- A new session may represent a different shopping goal. Historical preferences should inform recommendations without forcing the system to recommend only products similar to items liked in previous sessions.

#### 10.2 User Profile Inputs

- Collect the required profile information, including:
    - Body dimensions required by the size-matching policy.
    - Age or the information needed to determine the configured age group.
    - Explicit gender selection.

- The user must explicitly choose Male or Female under the current routing policy. If the user has not made a choice, do not route to a gender-specific partition. Wait for the required input.

- Do not infer the user's gender from name, appearance, or past product interactions.

#### 10.3 Catalog Routing

- Use the configured age cutoff to determine the appropriate age group.

- Combine the explicit gender choice and age group to select the appropriate catalog and embedding collection.

- Unisex products may be available within either applicable gender route.

- If age information is insufficient or the age group cannot be determined under the configured policy, request clarification rather than silently selecting a partition.

#### 10.4 Category Selection

- Present categories from the validated taxonomy and accepted embedding-discovered subcategories.

- Allow the user to select one or more categories relevant to the current session.

- The selected categories constrain the initial candidate retrieval. They should not permanently constrain the user's preference profile unless a separate preference-learning policy explicitly supports that behavior.

#### 10.5 Candidate Retrieval

- Retrieve candidate products from the selected partition using the selected categories and available preference representations.

- The candidate retrieval stage should:
    - Restrict candidates to the selected catalog route.
    - Apply category constraints.
    - Use available text, visual, or fused embeddings.
    - Apply any supported catalog eligibility filters.
    - Avoid duplicate products caused by multiple images or overlapping partition membership.
    - Retain product identifiers and retrieval scores for auditability.

- The retrieval method and ranking algorithm can evolve independently of the data preparation pipeline.

#### 10.6 Eligibility Checks

- Before presenting candidates, apply the required eligibility checks.

- These include:
    - Catalog partition compatibility.
    - Category compatibility.
    - Product availability and image usability where required by the application.
    - Size-chart compatibility status.
    - Any additional configured product constraints.

- Exclude products marked incompatible under the size-matching policy.

- Products with unknown or unverified size status may proceed if they pass the other eligibility checks. Preserve the status so the interface can communicate the limitation accurately.

- If too few eligible products remain, retrieve additional candidates rather than filling the slate with incompatible products.

#### 10.7 Recommendation Slate

- Present a slate containing k eligible products, subject to the number of valid candidates available.

- Each slate must have a unique slate identifier and retain:
    - User and session identifiers, subject to the application's privacy design.
    - Slate identifier.
    - Product identifiers.
    - Display order.
    - Selected categories.
    - Retrieval and ranking policy versions.
    - Product eligibility outcomes.
    - Size verification status.
    - Timestamp.

- This information allows the system to reconstruct what the user saw and which policy generated the slate.

#### 10.8 User Ranking

- The user ranks the displayed products from first through kth.

- Validate each completed ranking before using it for preference updates. The validation should confirm that the ranking refers to the products in the original slate, contains no duplicate ranks, and satisfies the expected completeness rules.

- Record both the original slate and the resulting ranking. Do not retain only the final preference vector because doing so would remove the evidence needed to audit or replay preference-learning decisions.

#### 10.9 Session Preference Update

- Use valid ranking events to update the temporary preference representation for the current session.

- The update mechanism may begin with the existing embedding-based preference model. It can later be extended to contextual bandits or reinforcement learning after appropriate offline and online evaluation.

- Keep the following concepts separate:
    - Persistent user preferences.
    - Temporary session preferences.
    - The candidate slate.
    - Explicit user rankings.
    - Historical review signals.
    - The retrieval and ranking policy.

- This separation allows the system to change learning algorithms without losing the underlying interaction history.

#### 10.10 Session Completion

- When the user ends the session, update the persistent preference profile using eligible, validated feedback from completed interactions.

- Retain the complete event history, including incomplete or abandoned sessions, for auditing and appropriate evaluation. Do not automatically treat an incomplete session as completed ranking feedback.

- The exact policy for learning from partial rankings remains a configurable decision. Until it is validated, use completed, validated ranking events for the primary persistent preference update.

### Stage 11: Online Data Entities

- The application should maintain logically distinct records for the following entities:

    - **User Profile:** Stores the required user-provided profile information, including dimensions and the selected routing attributes, according to the application's privacy and retention policies.

    - **Persistent Preference Profile:** Stores the user's preference representation across sessions, along with its version and update history where required.

    - **Session State:** Stores the current session's selected categories, temporary preference representation, and progress.

    - **Slate or Impression Event:** Records which products were displayed, their display order, the relevant eligibility statuses, and the policy versions used to generate the slate.

    - **Ranking Event:** Records the user's ranking of the products shown in a particular slate.

    - **Durable Interaction History:** Preserves the sequence of recommendation and ranking events needed for auditing, evaluation, and future training.

    - **Eligibility Result:** Records whether a product was eligible, incompatible, or unverified for a particular recommendation context, including the relevant policy version.

- These entities should be linked using stable identifiers. Their physical storage implementation can change as the application develops.

### Stage 12: Feedback and Reinforcement Learning

- The online application produces two primary feedback sources:
    
    - **Historical review signals:** These come from the linked Amazon review dataset. They can provide ratings and textual feedback, subject to identifier quality, source limitations, and an explicit modeling policy.

    - **Explicit interaction signals:** These come from Closet Canvas sessions, including the candidate slate and the user's ranking of products.

- Keep these sources separate in storage and preserve their provenance when preparing training or evaluation datasets.

#### 12.1 Feedback Validation

- Before feedback enters an evaluation or training dataset, validate:
    - Product identifiers.
    - Session and slate references.
    - Ranking completeness and uniqueness.
    - Event timestamps.
    - Policy and model versions.
    - Product eligibility at the time of display.
    - Duplicate or conflicting events.
    - Missing fields required by the downstream task.

- Do not assume that a displayed product is a positive preference signal. The user's ranking provides the explicit comparative signal.

#### 12.2 Versioned Feedback Datasets

- Produce versioned datasets for evaluation and future training.

- Record the data extraction date, included source types, filtering rules, split strategy, and transformation versions.

- Avoid using evaluation feedback to update model parameters or make tuning decisions in ways that invalidate the intended evaluation protocol.

#### 12.3 Reinforcement Learning

- The initial system can use embedding-based retrieval and ranking with session-level preference updates.

- Contextual bandits and reinforcement learning are extensions which will be implemented after the initial system is validated.

- Before introducing these methods, define the action space, context, reward or preference objective, exploration policy, safety constraints, and evaluation protocol. Preserve the logged candidate slates and policy versions so that future experiments can reason about what the system actually displayed.
