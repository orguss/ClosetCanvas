"""
feature_extractor.py
---------------------
Turns product text metadata into fixed-length numeric feature vectors.

Design decision: TF-IDF over item text, reduced with truncated SVD.
------------------------------------------------------------------
- Image processing is explicitly out of scope, so items are represented
  purely from textual metadata (title, description, features, categories,
  brand). TF-IDF is a simple, well-understood, dependency-light way to turn
  that text into vectors, and is standard in contextual-bandit recommender
  literature as the item "context" (Li et al., 2010, "A Contextual-Bandit
  Approach to Personalized News Article Recommendation",
  https://dl.acm.org/doi/10.1145/1772690.1772758).
- Truncated SVD (LSA) reduces TF-IDF's high dimensionality down to a small
  dense vector (default 32 dims). This keeps the contextual bandit's
  per-round matrix operations (which scale with d^2) cheap, which matters
  because LinUCB inverts a (d x d) matrix for every one of the 5 candidate
  arms shown per round.
- All feature vectors are L2-normalized so that item "size" in text length
  doesn't bias the dot-product-based scoring in the RL agent.
"""

from __future__ import annotations

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .data_loader import Product


class FeatureExtractor:
    def __init__(self, n_components: int = 32, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.vectorizer = TfidfVectorizer(
            max_features=5000,
            stop_words="english",
            ngram_range=(1, 2),
        )
        self.svd = TruncatedSVD(n_components=n_components, random_state=random_state)
        self._fitted = False

    def fit_transform(self, products: list[Product]) -> np.ndarray:
        texts = [p.text_blob() for p in products]
        tfidf = self.vectorizer.fit_transform(texts)
        n_comp = min(self.n_components, tfidf.shape[1] - 1, tfidf.shape[0] - 1)
        n_comp = max(n_comp, 2)
        self.svd = TruncatedSVD(n_components=n_comp, random_state=self.random_state)
        dense = self.svd.fit_transform(tfidf)
        dense = normalize(dense)
        self._fitted = True
        self.dim = dense.shape[1]
        return dense.astype(np.float32)

    def transform(self, products: list[Product]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("FeatureExtractor must be fit before calling transform().")
        texts = [p.text_blob() for p in products]
        tfidf = self.vectorizer.transform(texts)
        dense = self.svd.transform(tfidf)
        dense = normalize(dense)
        return dense.astype(np.float32)


if __name__ == "__main__":
    from .data_loader import load_catalog

    catalog = load_catalog(n_items=200)
    fe = FeatureExtractor(n_components=16)
    X = fe.fit_transform(catalog)
    print("Feature matrix shape:", X.shape)
