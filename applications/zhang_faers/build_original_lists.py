"""Rebuild runs/original_lists.json (grader-only, gitignored: MedDRA IDs stay out of git, spec.md line 14) from the
saved runs: runs/reference_run.txt (true_significant / true_top100, computed by original.py's own functions,
reference_dp.py lines 124-129) checked against runs/original_run.txt (top100, n_table_significant). Runs no analysis.

Usage: python build_original_lists.py [--force]   (refuses to overwrite a file with other content unless --force)
"""
import hashlib
import json
import sys
from pathlib import Path

RUNS = Path(__file__).resolve().parent / "runs"
OUT = RUNS / "original_lists.json"
SOURCE = ("Grader-only. Built 2026-11-24 from runs/reference_run.txt (true_significant, true_top100: computed by "
          "original.py's load/counts/two_by_two/published/top100, reference_dp.py lines 124-129); Top-100 checked equal to "
          "runs/original_run.txt top100, and 159 = its n_table_significant. No code was run to build it.")


def last_json(path: Path) -> dict:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.startswith("{")]
    return json.loads(lines[-1])


def build() -> bytes:
    ref, orig = last_json(RUNS / "reference_run.txt"), last_json(RUNS / "original_run.txt")
    sig, top = ref["true_significant"], orig["top100"]
    assert ref["true_top100"] == top, "reference_run true_top100 differs from original_run top100"
    assert len(set(sig)) == len(sig) == orig["n_table_significant"], "significant count differs from original_run"
    return json.dumps({"source": SOURCE, "significant": sig, "top100": top}, indent=0).encode("utf-8")


if __name__ == "__main__":
    data = build()
    if OUT.is_file() and OUT.read_bytes() != data and "--force" not in sys.argv:
        sys.exit(f"{OUT} exists with other content; rerun with --force to replace it")
    OUT.write_bytes(data)
    print(f"{OUT}  sha256 {hashlib.sha256(data).hexdigest()}")
