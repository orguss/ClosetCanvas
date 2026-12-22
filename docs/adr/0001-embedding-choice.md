# ADR 0001: Image-only EmbeddingGemma-2 embeddings for a 1,000-item catalog

Status: Accepted

## Context

The recommender needs one fixed vector per product. Text and image fusion is possible
later, but it needs a second model and a fusion design.

## Decision

- Model: `google/embeddinggemma-2` (snapshot in `data/embeddings/embeddinggemma2_1k_v1/manifest.json`),
  image input only (`input_format: "<|image|>"`).
- Catalog: 1,000 items, 500 Men and 500 Women, 768-d unit-norm vectors, with a
  256-d Matryoshka truncation. Rows are keyed by `parent_asin` through `product_ids.json`.
- The catalog carries `embedding_version` as its model-agnostic identity. Scaling to the
  full catalog and adding text fusion are deferred.

## Consequences

- Everything runs on 1,000 items, so exact retrieval is cheap and the 100-item candidate pool
  is a tenth of the catalog. Scaling needs approximate nearest-neighbour retrieval (deferred).
- Image-only embeddings cannot see text attributes. The simulator's metadata terms
  (`department`, `clothing_type`) are therefore outside what the embedding captures.
