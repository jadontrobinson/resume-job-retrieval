"""Offline evaluation with graded relevance judgements (qrels)."""
from __future__ import annotations

import csv
import math
from pathlib import Path

import numpy as np

from .data import ROOT, load_jobs, read_resume
from .search import METHODS, Engine


def precision_at_k(rels: list[int], k: int, min_rel: int = 1) -> float:
    return sum(r >= min_rel for r in rels[:k]) / k


def dcg(rels: list[int], k: int) -> float:
    return sum(r / math.log2(i + 2) for i, r in enumerate(rels[:k]))


def ndcg_at_k(rels: list[int], ideal: list[int], k: int) -> float:
    best = dcg(sorted(ideal, reverse=True), k)
    return dcg(rels, k) / best if best > 0 else 0.0


def average_precision(rels: list[int], n_relevant: int, min_rel: int = 1) -> float:
    hits, total = 0, 0.0
    for i, r in enumerate(rels, start=1):
        if r >= min_rel:
            hits += 1
            total += hits / i
    return total / n_relevant if n_relevant else 0.0


def load_qrels(path: str | Path) -> dict[str, dict[str, int]]:
    qrels: dict[str, dict[str, int]] = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            qrels.setdefault(row["resume_id"], {})[row["job_id"]] = int(row["rel"])
    return qrels


def evaluate(engine: Engine, resumes: dict[str, str], qrels: dict[str, dict[str, int]],
             methods=METHODS, k_p: int = 5, k_ndcg: int = 10) -> dict[str, dict[str, float]]:
    """Mean metrics per method over all resumes that have judgements."""
    ids = [j["id"] for j in engine.jobs]
    out = {}
    for method in methods:
        p, p2, nd, ap = [], [], [], []
        for rid, text in resumes.items():
            judged = qrels.get(rid)
            if not judged:
                continue
            order, _ = engine.rank(text, method)
            rels = [judged.get(ids[int(i)], 0) for i in order]
            ideal = list(judged.values())
            p.append(precision_at_k(rels, k_p))
            p2.append(precision_at_k(rels, k_p, min_rel=2))
            nd.append(ndcg_at_k(rels, ideal, k_ndcg))
            ap.append(average_precision(rels, sum(v >= 1 for v in ideal)))
        out[method] = {f"P@{k_p}": float(np.mean(p)), f"P@{k_p} (strict)": float(np.mean(p2)),
                       f"nDCG@{k_ndcg}": float(np.mean(nd)), "MAP": float(np.mean(ap)),
                       "n_resumes": len(p)}
    return out


def load_resumes(directory: str | Path) -> dict[str, str]:
    return {p.stem: read_resume(p) for p in sorted(Path(directory).glob("*.txt"))}


def format_table(results: dict[str, dict[str, float]]) -> str:
    cols = [c for c in next(iter(results.values())) if c != "n_resumes"]
    lines = ["| method | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for m, r in results.items():
        lines.append(f"| {m} | " + " | ".join(f"{r[c]:.3f}" for c in cols) + " |")
    return "\n".join(lines)


def run_default(dense: str = "lsa") -> str:
    jobs = load_jobs("sample")
    engine = Engine(jobs, dense_backend=dense)
    res = evaluate(engine, load_resumes(ROOT / "data" / "sample_resumes"),
                   load_qrels(ROOT / "data" / "qrels.csv"))
    n = next(iter(res.values()))["n_resumes"]
    return f"Evaluated {n} resumes against {len(jobs)} postings (dense backend: {dense})\n\n" + format_table(res)
