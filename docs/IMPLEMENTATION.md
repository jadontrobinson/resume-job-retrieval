# Implementation notes

This document explains how `resumematch` is built and why. For installation and usage see the [README](../README.md).

## Pipeline

```
resume text ──► BM25 scores ─┐
                             ├─► Reciprocal Rank Fusion ─► top-k postings ─► explanation
resume text ──► dense scores ┘                                              (extractive or RAG)
```

The resume is used directly as a (long) query. Postings are the document collection. Everything below the
interfaces (`cli.py`, `app.py`) lives in the `resumematch/` package.

## Modules

### `data.py`: loading and normalising postings
`normalize_job` maps differing column names (`jobId`, `job_title`, `locations`, ...) onto one schema
(`id, title, company, department, location, description, url`) and builds `job["text"]`, the string that is
indexed: `title. department. company. location. description`. Values such as `"None"`/`nan` and list-valued
columns are cleaned. `load_jobs` accepts a corpus name or a `.jsonl`/`.json`/`.csv` path. `read_resume` reads
`.txt`/`.md` directly and `.pdf` through `pypdf` (imported lazily so PDFs are optional).

### `text.py`: tokenisation and skill vocabulary
`tokenize` lower-cases, keeps technical tokens such as `c++`, `node.js` and `ci/cd` pieces, and removes a short
stop-word list. `SKILLS` maps 80 canonical skills to alias phrases (for example `mlops` ↔ "model deployment",
"models in production"). `extract_skills` finds canonical skills in a text with word-boundary regexes. The
boundary guard matters: an early version applied it to only the first and last alias, so "ts" matched inside
"tickets"; there is a regression test for this.

### `bm25.py`: sparse retrieval
Okapi BM25 over a `scipy` sparse matrix built by `CountVectorizer`. For document `d` and query `q`:

```
score(q,d) = Σ_t  wq(t) · idf(t) · tf·(k1+1) / (tf + k1·(1 − b + b·|d|/avgdl))
idf(t)     = ln(1 + (N − df + 0.5)/(df + 0.5))
wq(t)      = (k3+1)·qtf / (k3 + qtf)
```
Defaults: `k1=1.2, b=0.75, k3=2.0`. The `wq` term is the query-side saturation used for long queries: without
it, a word repeated many times in a resume would dominate the ranking. With `k3=2` a repeated word can count at
most 3× a single mention. Document weights are precomputed, so a query is one sparse matrix-vector product
(34k postings score in well under a second). This replaces the Pyserini/Lucene index named in the original
proposal: it removes the Java dependency, which makes the project much easier for graders to run.

### `dense.py`: dense / latent retrieval
Two backends with the same interface (`fit(texts)`, `scores(query)`):

* **LSA** (default): TF-IDF with unigrams and bigrams, reduced to up to 256 dimensions with truncated SVD, then
  cosine similarity. It captures co-occurrence ("llm" with "prompt" with "agents") and runs offline. It is a
  classical latent-semantic model, not a neural one.
* **MiniLM**: `sentence-transformers/all-MiniLM-L6-v2` embeddings with cosine similarity. Because resumes exceed
  the model's input window, the resume is split into ~180-word chunks, each chunk is embedded and the
  embeddings are averaged. Document embeddings are cached in `.cache/`.

### `search.py`: engine and fusion
`Engine` fits both retrievers once. `rank(resume, method)` returns indices and scores for `bm25`, `dense` or
`hybrid`. The hybrid ranking uses **Reciprocal Rank Fusion**:

```
score(d) = Σ_rankings 1 / (60 + rank(d))      (top 200 of each ranking)
```
RRF only uses ranks, so the incomparable BM25 and cosine scores never need to be normalised.
`search` returns `Hit(rank, score, job, explanation)` objects.

### `explain.py`: explanations
* **Extractive:** canonical skills in the resume and the posting are intersected (matched) and subtracted
  (missing). Up to two posting sentences with the highest overlap with the resume vocabulary
  (`|shared tokens| / sqrt(|sentence tokens|)`) are returned as evidence. Postings without descriptions get an
  explicit "title only" message instead of invented reasons.
* **RAG (Ollama):** the prompt contains only the resume and the retrieved posting and asks for `MATCHED`,
  `MISSING` and `SUMMARY` lines (temperature 0). The answer is parsed, then `check_grounding` keeps a
  *matched* claim only if it literally appears in both texts and a *missing* claim only if it appears in the
  posting and not in the resume. Removed claims are counted, so `Explanation.faithfulness =
  1 − dropped/total` is a measured number rather than an assumption. If Ollama is unreachable the extractive
  explanation is returned and labelled `llm-fallback`.

### `evaluate.py`: metrics
Precision@k (relevant = label ≥ 1, plus a "strict" variant with label = 2), nDCG@k with graded gains
`rel / log2(rank+1)`, and mean average precision, averaged over resumes. `qrels.csv` lists non-zero labels;
unlisted pairs count as 0.

### `cli.py` and `app.py`
`cli.py` exposes `search` and `evaluate`. `app.py` is a Streamlit app; the engine is created once per
(corpus, dense backend) with `st.cache_resource`, so changing the ranking method or k does not re-index.

## Sample data (`scripts/make_sample_data.py`)
Everything is synthetic and seeded (`SEED=410`). Twelve role families (ML engineer, data scientist, AI engineer,
data engineer, backend, frontend, DevOps/SRE, security, mobile, data analyst, product manager, solutions
engineer) each have title, duty and resume-bullet templates and a skill list.

* **Postings** state skills with the *formal* alias and use duty sentences.
* **Resumes** mostly use *looser* aliases for the same skills and different bullet wording, plus two skills
  from an adjacent family as noise, to mimic vocabulary mismatch.
* **Labels:** 2 = same family, 1 = adjacent family, otherwise 0.

Because labels derive from the generator, this set demonstrates the pipeline but is too easy to separate the
rankers (see the README's evaluation section).

## Testing
`tests/test_core.py` (21 tests) covers tokenisation, skill word boundaries, BM25 ranking and query saturation,
RRF, loaders, metric values, extractive and RAG explanations (with an injected fake LLM and an unreachable-host
fallback), end-to-end ranking on the sample for all three methods, evaluation, and the CLI.
The Streamlit app was additionally smoke-tested headlessly with `streamlit.testing.v1.AppTest`.

## Known gaps
* No human-labelled evaluation set; the faithfulness check verifies that claims appear in the text, not that
  the LLM's reasoning is correct.
* MiniLM and Ollama paths depend on external downloads and were not exercised end to end in the author's tests.
* The skill vocabulary is hand-written and covers technical roles only.
