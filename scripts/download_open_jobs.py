"""Download the public open-jobs dataset (real postings from ~380 tech companies).

Source: https://github.com/ConorsCode/open-jobs-data  (refreshed daily by its owner).
That dataset has titles and metadata but NO job descriptions, so retrieval over it is
title-level and explanations are limited.  Check the source repo for its license
before redistributing the data.

    python scripts/download_open_jobs.py
"""
import json
import sys
import urllib.request
from pathlib import Path

URL = "https://raw.githubusercontent.com/ConorsCode/open-jobs-data/main/data/jobs.json"
DEST = Path(__file__).resolve().parent.parent / "data" / "open_jobs.json"


def main() -> int:
    print(f"Downloading {URL} ...")
    try:
        with urllib.request.urlopen(URL, timeout=120) as resp:
            raw = resp.read()
    except OSError as err:
        print(f"download failed: {err}", file=sys.stderr)
        return 1
    jobs = json.loads(raw)
    DEST.parent.mkdir(parents=True, exist_ok=True)
    DEST.write_bytes(raw)
    print(f"saved {len(jobs)} postings ({len(raw) / 1e6:.1f} MB) to {DEST}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
