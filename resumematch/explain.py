"""Match explanations.

Two explainers, both returning an :class:`Explanation`:

* ``explain_extractive`` - no model needed.  Compares skills found in the resume
  and the posting and quotes the posting sentences that best overlap the resume.
* ``explain_ollama``     - Retrieval-Augmented Generation.  A local LLM (via
  Ollama) is given ONLY the resume and the retrieved posting and asked to list
  matched / missing skills.  Every claim is then verified against the two texts
  (``check_grounding``) and unsupported claims are dropped and counted, which gives
  a measurable faithfulness number.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from dataclasses import dataclass, field

from .text import extract_skills, split_sentences, tokenize


@dataclass
class Explanation:
    matched: list[str] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)
    evidence: list[str] = field(default_factory=list)
    summary: str = ""
    source: str = "extractive"          # "extractive" | "llm" | "llm-fallback"
    claims_total: int = 0               # LLM claims before verification
    claims_dropped: int = 0             # LLM claims not supported by the texts

    @property
    def faithfulness(self) -> float:
        """Share of claims that were supported by the resume/posting text."""
        return 1.0 if self.claims_total == 0 else 1 - self.claims_dropped / self.claims_total


def explain_extractive(resume: str, job: dict, max_evidence: int = 2) -> Explanation:
    posting = job["text"]
    r_sk, j_sk = extract_skills(resume), extract_skills(posting)
    matched, missing = sorted(r_sk & j_sk), sorted(j_sk - r_sk)
    r_tokens = set(tokenize(resume))
    scored = []
    for s in split_sentences(job.get("description") or ""):
        toks = set(tokenize(s))
        if toks:
            scored.append((len(toks & r_tokens) / len(toks) ** 0.5, s))
    evidence = [s for sc, s in sorted(scored, reverse=True)[:max_evidence] if sc > 0]
    if not j_sk and not evidence:
        summary = "This posting has little text (title and metadata only), so the match is based on the title."
    else:
        summary = (f"Shares {len(matched)} skill(s) with your resume"
                   + (f" ({', '.join(matched[:5])})" if matched else "")
                   + (f"; the posting also asks for {', '.join(missing[:5])}." if missing else "."))
    return Explanation(matched, missing, evidence, summary, "extractive")


_PROMPT = """You compare a resume with ONE job posting. Use ONLY the text below; do not guess.

RESUME:
{resume}

JOB POSTING ({title}):
{posting}

Answer in exactly this format, with short comma-separated skill names:
MATCHED: <skills or topics that appear in BOTH the resume and the posting>
MISSING: <requirements that appear in the posting but NOT in the resume>
SUMMARY: <one sentence on why this posting does or does not fit the resume>
"""


def check_grounding(matched: list[str], missing: list[str], resume: str, posting: str):
    """Keep only claims supported by the texts. Returns (matched, missing, dropped)."""
    r, p = resume.lower(), posting.lower()
    ok_matched = [m for m in matched if m.lower() in r and m.lower() in p]
    ok_missing = [m for m in missing if m.lower() in p and m.lower() not in r]
    dropped = (len(matched) - len(ok_matched)) + (len(missing) - len(ok_missing))
    return ok_matched, ok_missing, dropped


def _split_list(s: str) -> list[str]:
    items = [x.strip(" .*-\t") for x in re.split(r"[,;]", s)]
    return [x for x in items if x and x.lower() not in ("none", "n/a")]


def parse_llm_answer(answer: str) -> tuple[list[str], list[str], str]:
    def grab(tag):
        m = re.search(rf"{tag}\s*:\s*(.*?)(?=\n[A-Z]+\s*:|\Z)", answer, re.S | re.I)
        return m.group(1).strip() if m else ""
    return _split_list(grab("MATCHED")), _split_list(grab("MISSING")), grab("SUMMARY").replace("\n", " ")


def explain_ollama(resume: str, job: dict, model: str = "llama3.2:3b",
                   host: str = "http://localhost:11434", timeout: float = 120.0,
                   generate=None) -> Explanation:
    """RAG explanation. ``generate`` can be injected for testing (prompt -> text)."""
    posting = job["text"][:4000]
    prompt = _PROMPT.format(resume=resume[:4000], title=job["title"], posting=posting)
    try:
        if generate is not None:
            answer = generate(prompt)
        else:
            body = json.dumps({"model": model, "prompt": prompt, "stream": False,
                               "options": {"temperature": 0}}).encode()
            req = urllib.request.Request(f"{host}/api/generate", data=body,
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                answer = json.loads(resp.read())["response"]
    except (urllib.error.URLError, OSError, KeyError, ValueError):
        exp = explain_extractive(resume, job)
        exp.source = "llm-fallback"
        exp.summary = "(Ollama unavailable, showing the extractive explanation.) " + exp.summary
        return exp
    matched, missing, summary = parse_llm_answer(answer)
    total = len(matched) + len(missing)
    matched, missing, dropped = check_grounding(matched, missing, resume, posting)
    base = explain_extractive(resume, job)
    return Explanation(matched, missing, base.evidence, summary or base.summary, "llm", total, dropped)
