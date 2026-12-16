"""Check that numbers in the README results table come from the committed results JSON.

    python -m evals.check_readme
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

START, END = "<!-- results:start -->", "<!-- results:end -->"
_NUM = re.compile(r"(?<![\w.])-?\d+\.\d+(?![\w.])")


def _numbers(obj: Any, out: set[float]) -> None:
    if isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        out.add(round(float(obj), 4))
    elif isinstance(obj, dict):
        for v in obj.values():
            _numbers(v, out)
    elif isinstance(obj, list):
        for v in obj:
            _numbers(v, out)


def table_numbers(readme: str) -> list[float]:
    if START not in readme or END not in readme:
        return []
    block = readme.split(START, 1)[1].split(END, 1)[0]
    # Only table rows hold results; prose in the block (for example "SQuAD 2.0") is not a measured number.
    rows = [line for line in block.splitlines() if line.lstrip().startswith("|")]
    return [float(m) for line in rows for m in _NUM.findall(line)]


def check(readme: str, results: list[dict[str, Any]], manifest: dict[str, Any] | None = None) -> list[str]:
    """Return a list of problems (empty means OK)."""
    quoted = table_numbers(readme)
    problems: list[str] = []
    if not quoted:
        return problems
    known: set[float] = set()
    for r in results:
        _numbers(r, known)
    for q in quoted:
        if round(q, 4) not in known:
            problems.append(f"README number {q} does not appear in any committed results JSON")
    if manifest is not None:
        for r in results:
            if r["meta"].get("dataset_sha256") != manifest.get("dataset_sha256"):
                problems.append("results dataset checksum does not match the dataset on disk")
    return problems


def main() -> int:
    readme = Path("README.md").read_text(encoding="utf-8")
    files = sorted(Path("evals/results").glob("*-*.json")) if Path("evals/results").is_dir() else []
    results = [json.loads(f.read_text(encoding="utf-8")) for f in files]
    results = [r for r in results if isinstance(r, dict) and "meta" in r]
    mpath = Path("data/eval/manifest.json")
    manifest = json.loads(mpath.read_text(encoding="utf-8")) if mpath.is_file() else None
    problems = check(readme, results, manifest)
    for p in problems:
        print(p, file=sys.stderr)
    if not table_numbers(readme):
        print("README has no results table yet (results are added after the first real run).")
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
