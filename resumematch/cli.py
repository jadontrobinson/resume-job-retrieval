"""Command line interface:  python -m resumematch {search,evaluate} ..."""
from __future__ import annotations

import argparse
import sys

from .data import load_jobs, read_resume
from .search import METHODS, Engine


def _print_hit(h, show_explanation: bool) -> None:
    j = h.job
    where = f" | {j['location']}" if j["location"] else ""
    print(f"{h.rank:>2}. {j['title']}  -  {j['company']}{where}   (score {h.score:.4f})")
    if j["url"]:
        print(f"    {j['url']}")
    e = h.explanation
    if show_explanation and e:
        print(f"    why: {e.summary}")
        if e.matched:
            print(f"    matched: {', '.join(e.matched)}")
        if e.missing:
            print(f"    missing: {', '.join(e.missing)}")
        for s in e.evidence:
            print(f"    evidence: \"{s}\"")
        if e.source == "llm":
            print(f"    (LLM explanation, {e.claims_dropped}/{e.claims_total} unsupported claims removed)")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="resumematch", description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    s = sub.add_parser("search", help="rank job postings for a resume")
    s.add_argument("--resume", required=True, help="resume file (.txt, .md or .pdf)")
    s.add_argument("--corpus", default="sample",
                   help="'sample', 'open_jobs', or a path to .jsonl/.json/.csv (default: sample)")
    s.add_argument("--method", choices=METHODS, default="hybrid")
    s.add_argument("--dense", choices=["lsa", "minilm"], default="lsa", help="dense backend")
    s.add_argument("-k", type=int, default=10, help="number of results")
    s.add_argument("--explain", choices=["none", "extractive", "ollama"], default="extractive")
    s.add_argument("--ollama-model", default="llama3.2:3b")

    e = sub.add_parser("evaluate", help="compare BM25 / dense / hybrid on the bundled labelled sample")
    e.add_argument("--dense", choices=["lsa", "minilm"], default="lsa")

    args = ap.parse_args(argv)
    if args.cmd == "evaluate":
        from .evaluate import run_default
        print(run_default(args.dense))
        return 0

    try:
        jobs = load_jobs(args.corpus)
        resume = read_resume(args.resume)
    except (FileNotFoundError, ValueError) as err:
        print(f"error: {err}", file=sys.stderr)
        return 2
    print(f"Indexing {len(jobs)} postings ...", file=sys.stderr)
    engine = Engine(jobs, dense_backend=args.dense)
    explain = None if args.explain == "none" else args.explain
    for h in engine.search(resume, args.method, args.k, explain, args.ollama_model):
        _print_hit(h, explain is not None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
