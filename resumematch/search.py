"""Search engine tying BM25, dense retrieval, fusion and explanation together."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .bm25 import BM25
from .dense import make_dense
from .explain import Explanation, explain_extractive, explain_ollama

METHODS = ("bm25", "dense", "hybrid")


def rrf(rankings: list[np.ndarray], k: int = 60, depth: int = 200) -> dict[int, float]:
    """Reciprocal Rank Fusion: score(d) = sum over rankings of 1 / (k + rank)."""
    fused: dict[int, float] = {}
    for order in rankings:
        for rank, idx in enumerate(order[:depth], start=1):
            fused[int(idx)] = fused.get(int(idx), 0.0) + 1.0 / (k + rank)
    return fused


@dataclass
class Hit:
    rank: int
    score: float
    job: dict
    explanation: Explanation | None = None


class Engine:
    def __init__(self, jobs: list[dict], dense_backend: str = "lsa"):
        if not jobs:
            raise ValueError("no job postings to index")
        self.jobs = jobs
        texts = [j["text"] for j in jobs]
        self.bm25 = BM25().fit(texts)
        self.dense = make_dense(dense_backend).fit(texts)

    def rank(self, resume: str, method: str = "hybrid", depth: int | None = None):
        """Return (job indices, scores) best first."""
        if method not in METHODS:
            raise ValueError(f"method must be one of {METHODS}")
        depth = depth or len(self.jobs)
        if method == "bm25":
            s = self.bm25.scores(resume)
        elif method == "dense":
            s = self.dense.scores(resume)
        else:
            orders = [np.argsort(-self.bm25.scores(resume), kind="stable"),
                      np.argsort(-self.dense.scores(resume), kind="stable")]
            fused = rrf(orders)
            s = np.zeros(len(self.jobs))
            for idx, v in fused.items():
                s[idx] = v
        order = np.argsort(-s, kind="stable")[:depth]
        return order, s[order]

    def search(self, resume: str, method: str = "hybrid", k: int = 10,
               explain: str | None = "extractive", ollama_model: str = "llama3.2:3b") -> list[Hit]:
        order, scores = self.rank(resume, method, depth=k)
        hits = []
        for rank, (idx, sc) in enumerate(zip(order, scores), start=1):
            job = self.jobs[int(idx)]
            exp = None
            if explain == "extractive":
                exp = explain_extractive(resume, job)
            elif explain == "ollama":
                exp = explain_ollama(resume, job, model=ollama_model)
            hits.append(Hit(rank, float(sc), job, exp))
        return hits
