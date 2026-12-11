# Resume-to-Job Retrieval with Explainable Matches

CS 410 (Text Information Systems, UIUC, Fall 2026) final project by Jadon Robinson (jadontr2).

Paste or upload a resume and get a ranked list of job postings, each with a short explanation of *why* it
matches: which skills overlap, which requirements are missing, and the posting sentences that best match the
resume. The resume is treated as a long query and the postings as the document collection.

* **Three rankers:** BM25 (keyword), a dense/latent ranker (offline LSA by default, MiniLM optional), and a
  hybrid that fuses both with Reciprocal Rank Fusion.
* **Explanations:** an extractive explainer that needs no model, and an optional RAG explainer that gives a
  local LLM (via Ollama) only the resume and the retrieved posting, then verifies every claim against the text.
* **Interfaces:** command line, Streamlit web app, and a Python API.
* **No Java, no GPU, no API keys.** Pure Python + scikit-learn.

Tested on Python 3.13 on Linux. macOS and Windows were not tested by the author; Python 3.9+ should work.

## Quick start

```bash
git clone https://github.com/jadontrobinson/resume-job-retrieval.git && cd resume-job-retrieval
python3 -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 1. Rank the bundled sample postings for a sample resume
python -m resumematch search --resume data/sample_resumes/resume_ai_engineer_1.txt -k 5

# 2. Launch the web app
streamlit run app.py

# 3. Run the tests and the evaluation
python -m pytest -q
python -m resumematch evaluate
```

The first search indexes the postings (about a second for the sample corpus).

## Using it

### Web app (`streamlit run app.py`)
1. Choose a **corpus**, **ranking method**, number of results and **explanation** type in the sidebar.
2. Provide a resume: paste text, upload a `.txt`/`.md`/`.pdf`, or tick a bundled sample resume.
3. Click **Find matching jobs**. Each result expands to show matched skills, missing requirements, evidence
   sentences and the full description.

### Command line
```
python -m resumematch search --resume RESUME [--corpus sample|open_jobs|PATH] [--method bm25|dense|hybrid]
                             [--dense lsa|minilm] [-k N] [--explain none|extractive|ollama]
                             [--ollama-model llama3.2:3b]
python -m resumematch evaluate [--dense lsa|minilm]
```

### Python API
```python
from resumematch import Engine, load_jobs, read_resume

engine = Engine(load_jobs("sample"), dense_backend="lsa")
for hit in engine.search(read_resume("my_resume.pdf"), method="hybrid", k=5, explain="extractive"):
    print(hit.rank, hit.job["title"], hit.job["company"], hit.explanation.matched)
```

### Corpora
| name | what it is |
|---|---|
| `sample` (default) | 96 **synthetic** postings with full descriptions, made by `scripts/make_sample_data.py`. Works offline. |
| `open_jobs` | ~34k **real** postings from ~380 tech companies. Run `python scripts/download_open_jobs.py` first. This dataset has **titles and metadata only, no descriptions**, so ranking is title-level and explanations are limited. Source: [ConorsCode/open-jobs-data](https://github.com/ConorsCode/open-jobs-data); check its license before redistributing. |
| a file path | Your own `.jsonl`, `.json` or `.csv` with columns such as `title`, `company`, `description`, `location`, `url` (see `resumematch/data.py` for accepted aliases). |

### Optional: neural dense retrieval (MiniLM)
```bash
pip install sentence-transformers
python -m resumematch search --resume my_resume.txt --dense minilm
```
Downloads `all-MiniLM-L6-v2` once and caches document embeddings under `.cache/`. Long resumes are split into
chunks whose embeddings are averaged.

### Optional: RAG explanations with a local LLM (Ollama)
```bash
# install Ollama from https://ollama.com, then:
ollama pull llama3.2:3b
python -m resumematch search --resume my_resume.txt --explain ollama
```
If Ollama is not running, the tool falls back to the extractive explanation and says so.

## Evaluation

`python -m resumematch evaluate` compares the three rankers on the bundled sample: 24 resumes, 96 postings,
graded labels (2 = same role family, 1 = adjacent family, 0 = other).

| method | P@5 | P@5 (strict) | nDCG@10 | MAP |
|---|---|---|---|---|
| bm25 | 1.000 | 0.933 | 0.929 | 0.730 |
| dense (LSA) | 1.000 | 0.950 | 0.917 | 0.731 |
| hybrid | 1.000 | 0.950 | 0.932 | 0.732 |

**How to read this:** the sample data is synthetic and the labels follow from how it was generated (they are not
independent human judgements), so the task is easy and the three methods are indistinguishable. This evaluation
shows the pipeline and metrics work and gives a regression check; it is **not** evidence that one method is better
on real postings. The MiniLM backend was not part of this evaluation.

## How it works (short version)
1. `data.py` normalises postings into one schema and builds the searchable text.
2. `bm25.py` scores postings with BM25 over a sparse matrix; `dense.py` scores them with LSA or MiniLM.
3. `search.py` can fuse the two rankings with Reciprocal Rank Fusion and returns the top-k hits.
4. `explain.py` produces the matched/missing/evidence explanation (extractive or RAG with verification).
5. `evaluate.py` computes P@k, nDCG@k and MAP from `data/qrels.csv`.

Full details, formulas and design decisions are in [docs/IMPLEMENTATION.md](docs/IMPLEMENTATION.md).

## Project layout
```
app.py                      Streamlit web app
resumematch/                library (data, bm25, dense, search, explain, evaluate, cli)
scripts/make_sample_data.py generates the synthetic sample corpus, resumes and labels (seeded)
scripts/download_open_jobs.py downloads the real open-jobs dataset
data/                       sample_jobs.jsonl, sample_resumes/, qrels.csv
tests/test_core.py          21 tests (retrieval, fusion, metrics, explainers, CLI)
docs/IMPLEMENTATION.md      implementation write-up
```

## Limitations
* The extractive explainer only knows about the 80 skills in `resumematch/text.py`; extend `SKILLS` to cover more.
* The real `open_jobs` data has no descriptions, so results there are title-level and noisy.
* The sample evaluation is easy and synthetic (see above); no human-labelled resume/job pairs are included.
* The MiniLM backend and the Ollama explainer were written to the same interfaces and unit-tested with a stub,
  but they need a one-time model download/install and were not run end to end by the author's test suite.
* Resume parsing is plain text extraction; heavily formatted PDFs may extract poorly.

## Troubleshooting
* `ModuleNotFoundError: resumematch`: run commands from the repository root.
* `job file not found ... open_jobs`: run `python scripts/download_open_jobs.py`.
* `The 'minilm' backend needs sentence-transformers`: `pip install sentence-transformers`, or use `--dense lsa`.
* PDF upload fails: `pip install pypdf`, or paste the text instead.

## License
MIT, see [LICENSE](LICENSE).
