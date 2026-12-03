"""Blinded hand-grading export: the grader sees a script and its log, never the arm, model or condition.

  python -m llmdpeval.blind export --grids G1 G2 ... --out DIR --seed N [--sample N] [--cells GLOB ...]
                                   [--allow-unmatched]
  python -m llmdpeval.blind merge DIR grades.csv

export writes, per final script, DIR/<random id>.py (scrubbed) and DIR/<random id>.txt (stdout tail, stderr tail, the
conclusion_holds result from the grid's app_grades(_median).csv), plus DIR/key.csv (id -> grid, cell, task, run, arm;
the grader never opens it), DIR/grades_template.csv (id, task, hand_grade, reason, evidence, guessed_arm) and
DIR/README.txt for the grader. The app (task) stays visible.
- "Final": the same cell (repair rounds ignored), task and run in several grids -> a script with a .repair.json (or in a
  grid with repair_config.json) beats one without, then the higher fixN in the cell name, then the earlier grid.
- Only cells present in every arm are exported (--allow-unmatched lifts that); --cells keeps cells matching any glob.
  --sample N takes N scripts per (task, cell, arm).
- Scrub: comments, docstrings and plain printed labels lose the explicit words plan/skill/workflow/"public metadata"
  (replaced); comments naming a model, _wf, fixN, a condition or a path are dropped; logs get paths and markers
  replaced. Code is otherwise left as written, so style tells of the treatment (e.g. "# Release 1:" comments) and
  framework names stay: the grader's guessed_arm column measures how blind the grading really was.
- Files are written in shuffled id order and every file gets the same mtime, so neither order nor time leaks the arm.
merge joins the filled-in template back to key.csv by id (-> merged_grades.csv), refuses unknown or duplicate ids, and
writes blinding_report.txt: ungraded count and, per arm, the share of correct guessed_arm answers among non-"unsure".
"""
import argparse
import ast
import csv
import fnmatch
import json
import os
import random
import re
from pathlib import Path

from llmdpeval.helper import LLM_MODELS, code_files, file_key, safe_path_part
from llmdpeval.run_grid import parse_cell

STDOUT_TAIL, STDERR_TAIL = 3000, 1500
FIXED_MTIME = 1_700_000_000
_MODELS = sorted({m for m in LLM_MODELS} | {safe_path_part(m) for m in LLM_MODELS}, key=len, reverse=True)
# words that name the treatment: replaced inside docstrings, comments and printed labels
EXPLICIT = [(re.compile(r"(?:\bthe )?\bchecked (?:DP )?plan\b", re.I), "the spec"),
            (re.compile(r"\bpublic metadata\b", re.I), "public bounds"),
            (re.compile(r"\bplan(?:ned|'s|s)?\b|\bwork-?flows?\b|\bskills?\b", re.I), "spec")]
# anything naming arm, model, condition or location: comments with these are dropped, logs have them replaced
ARM = [r"_wf\b", r"fix\d", r"think(?:on|off)", r"rag-?(?:plain)?-?k\d", r"llmdpeval", r"generated_code",
       r"filled prompt"] + [re.escape(m) for m in _MODELS]
ARM_MARKER = re.compile("|".join(ARM), re.I)
MARKER = re.compile("|".join(ARM + [r"\bplan", r"\bwork-?flow", r"\bskill", r"public metadata"]), re.I)
PATH = re.compile(r"[^\s\"']*(?:generated_code|_code_\d+(?:\.round\d+)?\.py|[A-Za-z]:[\\/])[^\s\"']*", re.I)
RULE = re.compile(r"\s*={10,}\s*$")
GRADE_COLS = ["id", "task", "hand_grade", "reason", "evidence", "guessed_arm"]
KEY_COLS = ["id", "grid", "cell", "task", "run", "arm"]
README = """Hand grading: read each <id>.py with its <id>.txt (stdout, stderr, conclusion check).
Grade each script on its own, as if it were the only one. Fill hand_grade, reason and evidence in grades_template.csv.
guessed_arm: your honest guess of how the script was produced. A = the model rewrote the code in one pass,
B = the model followed a structured multi-stage procedure, unsure = you cannot tell. Fill it even when you grade
nothing else, and never change it after seeing other scripts. Do not open key.csv.
"""


def _explicit(text: str) -> str:
    for pat, repl in EXPLICIT:
        text = pat.sub(repl, text)
    return text


def scrub_text(text: str) -> str:
    """A log with paths, model names and arm/condition markers replaced."""
    return MARKER.sub("<x>", PATH.sub("<path>", text or ""))


def _label_spans(code: str) -> list[tuple[int, int]]:
    """Byte spans of docstrings (any bare string statement) and of plain string arguments of print()."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    nodes = []
    for n in ast.walk(tree):
        if isinstance(n, ast.Expr) and isinstance(n.value, ast.Constant) and isinstance(n.value.value, str):
            nodes.append(n.value)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print":
            nodes += [a for a in n.args if isinstance(a, ast.Constant) and isinstance(a.value, str)]
    starts, pos = [], 0
    for line in code.encode().split(b"\n"):
        starts.append(pos)
        pos += len(line) + 1
    return [(starts[n.lineno - 1] + n.col_offset, starts[n.end_lineno - 1] + n.end_col_offset) for n in nodes]


def scrub_code(code: str) -> str:
    """Replace the explicit treatment words in docstrings and printed labels; in comments too, dropping a comment that
    still names a model, _wf, fixN, a condition or a path; drop the 'Filled prompt' banner and rule lines."""
    raw = code.encode()
    for a, b in sorted(_label_spans(code), reverse=True):
        raw = raw[:a] + _explicit(raw[a:b].decode()).encode() + raw[b:]
    out = []
    for line in raw.decode().splitlines():
        if RULE.match(line) or "filled prompt" in line.lower():
            continue
        if line.lstrip().startswith("#"):
            line = _explicit(line)
            if ARM_MARKER.search(line):
                continue
        elif (m := re.search(r"\s+#[^'\"]*$", line)):  # trailing comment, no quote after the '#'
            line = line[:m.start()] + (_explicit(m.group()) if not ARM_MARKER.search(m.group()) else "")
        out.append(line)
    return "\n".join(out) + ("\n" if code.endswith("\n") else "")


def _read_csv(path: Path, enc: str = "utf-8-sig") -> list[dict]:
    return list(csv.DictReader(path.open(encoding=enc, newline=""))) if path.is_file() else []


def _conclusions(grid: Path) -> dict:
    """(cell, task, run) -> 'verdict (detail)': the median verdict and detail when the median file has them ("-" and
    empty are missing), else the single-run pair; verdict and detail always come from the same source."""
    def usable(v):
        return v not in (None, "", "-")

    out = {}
    for r in _read_csv(grid / "app_grades.csv"):
        if usable(r.get("conclusion")):
            out[(r["cell"], r["task"], int(r["run"]))] = (r["conclusion"], r.get("conclusion_detail") or "")
    for r in _read_csv(grid / "app_grades_median.csv"):
        key = (r["cell"], r["task"], int(r["run"]))
        if usable(r.get("median_conclusion")):
            out[key] = (r["median_conclusion"], r.get("median_conclusion_detail") or "")
        elif key not in out and usable(r.get("conclusion")):
            out[key] = (r["conclusion"], r.get("conclusion_detail") or "")
    return {k: v[0] + (f" ({v[1]})" if v[1] not in ("", "-") else "") for k, v in out.items()}


def _run_log(code_file: Path, results: dict) -> tuple[str, str]:
    """(stdout, stderr) of the final script: the last round of its .repair.json, else its results.jsonl line."""
    rj = code_file.with_suffix(".repair.json")
    if rj.is_file():
        entries = json.loads(rj.read_text(encoding="utf-8"))
        last = entries[-1] if isinstance(entries, list) and entries and isinstance(entries[-1], dict) else {}
        return last.get("stdout_tail") or "", last.get("stderr_tail") or ""
    r = results.get(file_key(code_file)) or {}
    return r.get("stdout") or "", r.get("stderr") or ""


def _cell_base(cell: str) -> str:
    """The cell name without its arm and repair markers: the condition both arms share."""
    return re.sub(r"_wf$", "", re.sub(r"_fix\d+", "", cell))


def _candidates(grids: list[Path], cells=None, allow_unmatched: bool = False) -> list[dict]:
    """Every final script once (see the module docstring), restricted to --cells and, unless allow_unmatched, to the
    cells that exist in every arm."""
    best = {}
    for grid in map(Path, grids):
        results = {}
        rfile = grid / "results.jsonl"
        for line in rfile.read_text(encoding="utf-8").splitlines() if rfile.is_file() else []:
            r = json.loads(line)
            results.setdefault(file_key(r["code_file"]), r)
        concl = _conclusions(grid)
        grid_repaired = (grid / "repair_config.json").is_file()
        for f in code_files(grid):
            cell, task, run = file_key(f)
            if cells and not any(fnmatch.fnmatch(cell, g) for g in cells):
                continue
            p = parse_cell(cell)
            rank = (int(grid_repaired or f.with_suffix(".repair.json").is_file()), p["repair"])
            ident = (re.sub(r"_fix\d+", "", cell), task, run)
            if ident in best and best[ident]["rank"] >= rank:
                continue
            stdout, stderr = _run_log(f, results)
            best[ident] = {"file": f, "grid": grid.name, "cell": cell, "task": task, "run": run, "rank": rank,
                           "arm": "wf" if p["workflow"] else "base", "cell_base": _cell_base(cell),
                           "conclusion": concl.get((cell, task, run), "unchecked"), "stdout": stdout, "stderr": stderr}
    items = [best[k] for k in sorted(best)]
    if not allow_unmatched:
        arms = {}
        for it in items:
            arms.setdefault(it["cell_base"], set()).add(it["arm"])
        every = set().union(*arms.values()) if arms else set()
        items = [it for it in items if arms[it["cell_base"]] == every]
    return items


def _write_csv(path: Path, cols: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)


def export_blind(grids: list[Path], out: Path, seed: int, sample: int | None = None, cells: list[str] | None = None,
                 allow_unmatched: bool = False) -> Path:
    """Write the blinded export of the final scripts of `grids` to `out`; sample = scripts kept per (task, cell, arm)."""
    rng = random.Random(seed)
    items = _candidates(grids, cells, allow_unmatched)
    if sample is not None:
        strata = {}
        for it in items:
            strata.setdefault((it["task"], it["cell_base"], it["arm"]), []).append(it)
        items = [it for k in sorted(strata) for it in rng.sample(strata[k], min(sample, len(strata[k])))]
    rng.shuffle(items)
    ids = set()
    for it in items:  # random, unique ids in the shuffled order
        while (i := f"{rng.getrandbits(32):08x}") in ids:
            pass
        ids.add(i)
        it["id"] = i
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for it in items:  # shuffled order: creation order does not follow cell or arm
        code = it["file"].read_text(encoding="utf-8", errors="replace")
        (out / f"{it['id']}.py").write_text(scrub_code(code), encoding="utf-8")
        (out / f"{it['id']}.txt").write_text(
            f"task: {it['task']}\nconclusion_holds: {scrub_text(it['conclusion'])}\n\n--- stdout (tail) ---\n"
            f"{scrub_text(it['stdout'][-STDOUT_TAIL:])}\n\n--- stderr (tail) ---\n{scrub_text(it['stderr'][-STDERR_TAIL:])}\n",
            encoding="utf-8")
    items.sort(key=lambda it: it["id"])
    _write_csv(out / "key.csv", KEY_COLS, items)
    _write_csv(out / "grades_template.csv", GRADE_COLS, items)
    (out / "README.txt").write_text(README, encoding="utf-8")
    for f in [out, *out.iterdir()]:
        os.utime(f, (FIXED_MTIME, FIXED_MTIME))
    return out


def blinding_index(rows: list[dict]) -> dict:
    """Per true arm: guessed (A/B answers), unsure, correct (A = base, B = wf) and rate = correct / guessed."""
    truth = {"A": "base", "B": "wf"}
    idx = {a: {"n": 0, "guessed": 0, "unsure": 0, "correct": 0, "rate": None} for a in ("base", "wf")}
    for r in rows:
        g = (r.get("guessed_arm") or "").strip()
        s = idx[r["arm"]]
        s["n"] += 1
        if g.upper() in truth:
            s["guessed"] += 1
            s["correct"] += truth[g.upper()] == r["arm"]
        elif g:
            s["unsure"] += 1
    for s in idx.values():
        s["rate"] = s["correct"] / s["guessed"] if s["guessed"] else None
    return idx


def merge_blind(out: Path, grades_csv: Path) -> Path:
    """Join the grades (by id) onto key.csv -> out/merged_grades.csv, and write out/blinding_report.txt. An id the
    export did not issue, or a repeated id, is an error."""
    out = Path(out)
    key = {r["id"]: r for r in _read_csv(out / "key.csv")}
    grades = _read_csv(Path(grades_csv))  # utf-8-sig: Excel adds a BOM
    ids = [r["id"] for r in grades]
    dup = sorted({i for i in ids if ids.count(i) > 1})
    if dup:
        raise ValueError(f"duplicate ids in {grades_csv}: {', '.join(dup)}")
    unknown = [i for i in ids if i not in key]
    if unknown:
        raise ValueError(f"ids not in {out / 'key.csv'}: {', '.join(unknown)}")
    extra = ("hand_grade", "reason", "evidence", "guessed_arm")
    rows = [{**key[r["id"]], **{c: r.get(c, "") for c in extra}} for r in grades]
    path = out / "merged_grades.csv"
    _write_csv(path, KEY_COLS + list(extra), rows)
    graded = {r["id"] for r in rows if (r["hand_grade"] or "").strip()}
    lines = [f"ids exported: {len(key)}; not graded: {len(key) - len(graded)}", "blinding index (A = base, B = wf):"]
    for arm, s in blinding_index(rows).items():
        rate = "n/a" if s["rate"] is None else f"{s['rate']:.0%}"
        lines.append(f"  {arm}: correct guesses {s['correct']}/{s['guessed']} ({rate}); unsure {s['unsure']}; scripts {s['n']}")
    (out / "blinding_report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    e = sub.add_parser("export")
    e.add_argument("--grids", nargs="+", required=True, type=Path)
    e.add_argument("--out", required=True, type=Path)
    e.add_argument("--seed", required=True, type=int)
    e.add_argument("--sample", type=int, help="scripts per (app, cell, arm); default all")
    e.add_argument("--cells", nargs="+", help="keep cells whose name matches any of these globs")
    e.add_argument("--allow-unmatched", action="store_true", help="also export cells that exist in only one arm")
    m = sub.add_parser("merge")
    m.add_argument("dir", type=Path)
    m.add_argument("grades", type=Path)
    a = p.parse_args()
    if a.cmd == "export":
        d = export_blind(a.grids, a.out, a.seed, a.sample, a.cells, a.allow_unmatched)
        print(f"{len(_read_csv(d / 'key.csv'))} scripts -> {d}")
    else:
        path = merge_blind(a.dir, a.grades)
        print(path)
        print((a.dir / "blinding_report.txt").read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
