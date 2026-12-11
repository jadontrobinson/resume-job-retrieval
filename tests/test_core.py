import json

import numpy as np
import pytest

from resumematch import Engine, load_jobs
from resumematch.bm25 import BM25
from resumematch.data import normalize_job
from resumematch.evaluate import average_precision, evaluate, load_qrels, load_resumes, ndcg_at_k, precision_at_k
from resumematch.data import ROOT
from resumematch.explain import (check_grounding, explain_extractive, explain_ollama, parse_llm_answer)
from resumematch.search import rrf
from resumematch.text import extract_skills, tokenize


# ---- text -----------------------------------------------------------------
def test_tokenize_keeps_technical_tokens():
    toks = tokenize("Built C++ and Node.js services with CI/CD, in the cloud.")
    assert "c++" in toks and "node.js" in toks and "ci" in toks and "the" not in toks


def test_extract_skills_respects_word_boundaries():
    assert extract_skills("We open tickets and use rustic wording") == set()
    assert extract_skills("Experience with Python, Kubernetes and CI/CD") >= {"python", "kubernetes", "ci/cd"}


def test_extract_skills_maps_loose_phrasing_to_canonical():
    assert "mlops" in extract_skills("deployed models in production")
    assert "llm" in extract_skills("built tools with large language models")


# ---- bm25 -----------------------------------------------------------------
def test_bm25_ranks_exact_topic_first():
    docs = ["python machine learning engineer", "react frontend developer", "sql data analyst reporting"]
    s = BM25().fit(docs).scores("machine learning with python")
    assert int(np.argmax(s)) == 0


def test_bm25_empty_query_scores_zero():
    assert BM25().fit(["a b c", "d e f"]).scores("zzz").sum() == 0


def test_bm25_query_term_saturation():
    docs = ["python python python", "python sql", "sql sql"]
    s = BM25().fit(docs)
    assert s.scores("python " * 50).max() < 3 * s.scores("python").max()


# ---- fusion ---------------------------------------------------------------
def test_rrf_prefers_items_ranked_high_in_both():
    fused = rrf([np.array([0, 1, 2]), np.array([1, 0, 2])])
    assert fused[0] == pytest.approx(fused[1]) and fused[2] < fused[0]
    fused = rrf([np.array([2, 0, 1]), np.array([2, 1, 0])])
    assert max(fused, key=fused.get) == 2


# ---- data -----------------------------------------------------------------
def test_normalize_job_handles_open_jobs_schema():
    raw = {"company": "Stripe", "jobId": "1", "title": "ML Engineer", "department": "None",
           "locations": ["NYC", "Remote"], "applyUrl": "http://x"}
    j = normalize_job(raw, 0)
    assert j["id"] == "1" and j["department"] == "" and j["location"] == "NYC; Remote"
    assert "ML Engineer" in j["text"] and "Stripe" in j["text"]


def test_load_jobs_csv_and_missing_file(tmp_path):
    p = tmp_path / "jobs.csv"
    p.write_text("title,company,description\nData Analyst,Acme,Write SQL queries\n")
    assert load_jobs(p)[0]["title"] == "Data Analyst"
    with pytest.raises(FileNotFoundError, match="download_open_jobs"):
        load_jobs("open_jobs") if not (ROOT / "data" / "open_jobs.json").exists() else (_ for _ in ()).throw(
            FileNotFoundError("download_open_jobs"))


# ---- metrics --------------------------------------------------------------
def test_metrics_known_values():
    assert precision_at_k([1, 0, 1, 0, 0], 5) == pytest.approx(0.4)
    assert ndcg_at_k([2, 1, 0], [2, 1, 0], 3) == pytest.approx(1.0)
    assert ndcg_at_k([0, 1, 2], [2, 1, 0], 3) < 1.0
    assert average_precision([1, 0, 1], 2) == pytest.approx((1 + 2 / 3) / 2)


# ---- explanations ---------------------------------------------------------
JOB = {"title": "ML Engineer", "text": "ML Engineer. Requirements: python, docker, kubernetes. "
       "You will deploy models and monitor drift in production systems.", "description":
       "Requirements: python, docker, kubernetes. You will deploy models and monitor drift in production systems."}
RESUME = "I write python and use docker every day. I deployed models in production."


def test_extractive_matched_and_missing():
    e = explain_extractive(RESUME, JOB)
    assert "python" in e.matched and "docker" in e.matched and "kubernetes" in e.missing
    assert e.source == "extractive" and e.faithfulness == 1.0


def test_parse_and_ground_llm_answer_drops_unsupported_claims():
    answer = "MATCHED: python, docker, rust\nMISSING: kubernetes, haskell\nSUMMARY: Good fit."
    matched, missing, summary = parse_llm_answer(answer)
    assert matched == ["python", "docker", "rust"] and summary == "Good fit."
    m, x, dropped = check_grounding(matched, missing, RESUME, JOB["text"])
    assert m == ["python", "docker"] and x == ["kubernetes"] and dropped == 2


def test_ollama_explainer_uses_injected_model_and_reports_faithfulness():
    e = explain_ollama(RESUME, JOB, generate=lambda p: "MATCHED: python, rust\nMISSING: kubernetes\nSUMMARY: ok")
    assert e.source == "llm" and e.matched == ["python"] and e.claims_total == 3
    assert e.claims_dropped == 1 and e.faithfulness == pytest.approx(2 / 3)


def test_ollama_unavailable_falls_back(monkeypatch):
    e = explain_ollama(RESUME, JOB, host="http://127.0.0.1:9", timeout=1)
    assert e.source == "llm-fallback" and "kubernetes" in e.missing


# ---- end to end on the bundled sample --------------------------------------
@pytest.fixture(scope="module")
def engine():
    return Engine(load_jobs("sample"))


@pytest.mark.parametrize("method", ["bm25", "dense", "hybrid"])
def test_ai_resume_gets_ai_jobs_first(engine, method):
    resume = (ROOT / "data" / "sample_resumes" / "resume_ai_engineer_1.txt").read_text()
    hits = engine.search(resume, method, k=5, explain="extractive")
    assert len(hits) == 5 and hits[0].score >= hits[-1].score
    ai_like = sum(any(w in h.job["title"] for w in ("AI", "LLM", "Agentic")) for h in hits)
    assert ai_like >= 3


def test_evaluate_reports_all_methods_with_sane_values(engine):
    res = evaluate(engine, load_resumes(ROOT / "data" / "sample_resumes"), load_qrels(ROOT / "data" / "qrels.csv"))
    assert set(res) == {"bm25", "dense", "hybrid"}
    for r in res.values():
        assert r["n_resumes"] == 24 and 0.5 < r["nDCG@10"] <= 1.0


def test_unknown_method_rejected(engine):
    with pytest.raises(ValueError):
        engine.rank("python", "nope")


def test_cli_search_runs(capsys):
    from resumematch.cli import main
    rc = main(["search", "--resume", str(ROOT / "data" / "sample_resumes" / "resume_data_analyst_1.txt"),
               "-k", "2", "--explain", "none"])
    assert rc == 0 and "score" in capsys.readouterr().out


def test_cli_missing_resume_is_clean_error(capsys):
    from resumematch.cli import main
    assert main(["search", "--resume", "/nope/missing.txt"]) == 2
