"""Loading job postings from the bundled sample, the open-jobs dataset, or any file."""
from __future__ import annotations

import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CORPORA = {
    "sample": ROOT / "data" / "sample_jobs.jsonl",
    "open_jobs": ROOT / "data" / "open_jobs.json",
}


def _as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (list, tuple)):
        return "; ".join(str(v) for v in value if v is not None)
    s = str(value)
    return "" if s in ("None", "nan", "null") else s


def normalize_job(raw: dict, index: int) -> dict:
    """Map assorted column names onto one schema and build the searchable text."""
    g = lambda *keys: next((_as_text(raw[k]) for k in keys if k in raw and _as_text(raw[k])), "")
    job = {
        "id": g("id", "jobId", "job_id") or f"job-{index:06d}",
        "title": g("title", "job_title", "name"),
        "company": g("company", "company_name", "employer"),
        "department": g("department", "category"),
        "location": g("location", "locations"),
        "description": g("description", "job_description", "summary", "text"),
        "url": g("url", "applyUrl", "apply_url", "link"),
    }
    job["text"] = ". ".join(p for p in (job["title"], job["department"], job["company"],
                                        job["location"], job["description"]) if p)
    return job


def load_jobs(source: str | Path) -> list[dict]:
    """``source`` is a corpus name ('sample', 'open_jobs') or a .jsonl/.json/.csv path."""
    path = CORPORA.get(str(source), Path(source))
    if not path.exists():
        hint = ""
        if str(source) == "open_jobs":
            hint = " Run: python scripts/download_open_jobs.py"
        raise FileNotFoundError(f"job file not found: {path}.{hint}")
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    elif suffix == ".json":
        rows = json.loads(path.read_text(encoding="utf-8"))
    elif suffix == ".csv":
        with path.open(newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
    else:
        raise ValueError(f"unsupported file type {suffix!r} (use .jsonl, .json or .csv)")
    jobs = [normalize_job(r, i) for i, r in enumerate(rows)]
    return [j for j in jobs if j["title"] or j["description"]]


def read_resume(path: str | Path) -> str:
    """Read a resume from .txt/.md or .pdf (PDF needs ``pip install pypdf``)."""
    path = Path(path)
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # imported lazily; optional dependency
        return "\n".join((p.extract_text() or "") for p in PdfReader(str(path)).pages)
    return path.read_text(encoding="utf-8", errors="ignore")
