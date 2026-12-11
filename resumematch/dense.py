"""Dense / latent retrievers.

Two interchangeable backends share the same interface (``fit(texts)`` then
``scores(query)``):

* ``LSARetriever``  - TF-IDF + truncated SVD (latent semantic analysis).  Runs
  offline with only scikit-learn, so the app works out of the box.
* ``SentenceTransformerRetriever`` - neural sentence embeddings
  (all-MiniLM-L6-v2 by default).  Needs ``pip install sentence-transformers`` and
  a one-time model download.  Embeddings are cached on disk.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import normalize

from .text import tokenize


class LSARetriever:
    name = "lsa"

    def __init__(self, n_components: int = 256, random_state: int = 0):
        self.n_components = n_components
        self.random_state = random_state

    def fit(self, texts: list[str]) -> "LSARetriever":
        self._vec = TfidfVectorizer(
            tokenizer=tokenize, lowercase=False, token_pattern=None,
            sublinear_tf=True, ngram_range=(1, 2), min_df=2 if len(texts) > 200 else 1,
            max_features=200_000,
        )
        X = self._vec.fit_transform(texts)
        k = max(2, min(self.n_components, X.shape[0] - 1, X.shape[1] - 1))
        self._svd = TruncatedSVD(n_components=k, random_state=self.random_state)
        self._Z = normalize(self._svd.fit_transform(X))
        return self

    def scores(self, query: str) -> np.ndarray:
        q = normalize(self._svd.transform(self._vec.transform([query])))
        return self._Z @ q[0]


def _chunk_words(text: str, size: int = 180) -> list[str]:
    words = text.split()
    return [" ".join(words[i:i + size]) for i in range(0, max(len(words), 1), size)] or [""]


class SentenceTransformerRetriever:
    name = "minilm"

    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
                 cache_dir: str | Path | None = ".cache"):
        self.model_name = model_name
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self._model = None

    def _load(self):
        if self._model is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as e:  # pragma: no cover - depends on environment
                raise RuntimeError(
                    "The 'minilm' backend needs sentence-transformers: "
                    "pip install sentence-transformers  (or use --dense lsa)"
                ) from e
            self._model = SentenceTransformer(self.model_name)
        return self._model

    def fit(self, texts: list[str]) -> "SentenceTransformerRetriever":
        key = hashlib.sha1((self.model_name + str(len(texts))).encode()
                           + "\x00".join(t[:200] for t in texts[:50]).encode()
                           + str(sum(len(t) for t in texts)).encode()).hexdigest()[:16]
        path = self.cache_dir / f"emb_{key}.npy" if self.cache_dir else None
        if path is not None and path.exists():
            self._E = np.load(path)
        else:
            model = self._load()
            self._E = model.encode(texts, batch_size=64, normalize_embeddings=True,
                                   show_progress_bar=len(texts) > 500)
            if path is not None:
                path.parent.mkdir(parents=True, exist_ok=True)
                np.save(path, self._E)
        return self

    def scores(self, query: str) -> np.ndarray:
        model = self._load()
        # resumes are longer than the model's input window: embed chunks, average
        emb = model.encode(_chunk_words(query), normalize_embeddings=True)
        q = emb.mean(axis=0)
        q = q / (np.linalg.norm(q) + 1e-12)
        return self._E @ q


def make_dense(backend: str):
    if backend == "lsa":
        return LSARetriever()
    if backend in ("minilm", "sentence-transformers"):
        return SentenceTransformerRetriever()
    raise ValueError(f"unknown dense backend {backend!r}; choose 'lsa' or 'minilm'")
