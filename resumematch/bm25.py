"""Okapi BM25 over a sparse term matrix (no Java / Lucene required)."""
from __future__ import annotations

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer

from .text import tokenize


class BM25:
    """BM25 with query-term-frequency saturation, suited to long queries (resumes).

    score(q, d) = sum_t  w_q(t) * idf(t) * tf*(k1+1) / (tf + k1*(1-b+b*|d|/avgdl))
    w_q(t)      = (k3+1)*qtf / (k3+qtf)          (so a word repeated 10x in a resume
                                                   does not dominate the ranking)
    idf(t)      = ln(1 + (N-df+0.5)/(df+0.5))
    """

    def __init__(self, k1: float = 1.2, b: float = 0.75, k3: float = 2.0):
        self.k1, self.b, self.k3 = k1, b, k3
        self._vec: CountVectorizer | None = None
        self._W = None

    def fit(self, texts: list[str]) -> "BM25":
        self._vec = CountVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
        tf = self._vec.fit_transform(texts).tocsr().astype(np.float64)
        n_docs = tf.shape[0]
        dl = np.asarray(tf.sum(axis=1)).ravel()
        avgdl = max(dl.mean(), 1e-9)
        df = np.bincount(tf.indices, minlength=tf.shape[1])
        self.idf_ = np.log1p((n_docs - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(n_docs), np.diff(tf.indptr))
        denom = tf.data + self.k1 * (1 - self.b + self.b * dl[rows] / avgdl)
        tf.data = tf.data * (self.k1 + 1) / denom * self.idf_[tf.indices]
        self._W = tf
        return self

    def scores(self, query: str) -> np.ndarray:
        if self._vec is None:
            raise RuntimeError("call fit() first")
        q = self._vec.transform([query])
        if q.nnz == 0:
            return np.zeros(self._W.shape[0])
        qtf = q.data.astype(np.float64)
        qvec = np.zeros(self._W.shape[1])
        qvec[q.indices] = (self.k3 + 1) * qtf / (self.k3 + qtf)
        return self._W.dot(qvec)
