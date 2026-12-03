"""Blinded hand-grading export (llmdpeval.blind): no LLM, no network, no generated code is run.

  PYTHONPATH=src python -m pytest tests/test_blind.py
"""
import csv
import json
import re
import tempfile
from pathlib import Path

import pytest

from llmdpeval import blind

MODEL = "gemini-3.5-flash-lite"
APPS = ["app-gopher-sqf", "app-frymer-cces"]
CODE = '''"""Fairness debugging on SQF, following the checked DP plan with public metadata."""
# plan: follow the skill workflow for this app
# Filled prompt
import json
x = 1  # fix2 repaired this
print("Executing the plan's releases as planned")
print(json.dumps({"dp": x}))  # explanation of the output
'''
LEAKS = re.compile(r"_wf|" + re.escape(MODEL) + r"|thinkon|rag-?k\d|fix2|\bplan|\bskill|\bwork-?flow|public metadata"
                   r"|generated_code", re.I)


def make_grid(root: Path, name: str, cell: str, runs=(1, 2, 3), apps=APPS, repaired=False) -> Path:
    """A grid with one cell: a script per app and run, results.jsonl, app_grades.csv."""
    grid = root / name
    (grid / cell).mkdir(parents=True)
    results, grades = [], []
    for app in apps:
        for run in runs:
            f = grid / cell / f"{app}_code_{run}.py"
            f.write_text(CODE, encoding="utf-8")
            results.append({"code_file": f"generated_code/{name}/{cell}/{f.name}", "runnable": "True",
                            "stdout": f"model {MODEL} done\n{{\"dp\": 1}}\n",
                            "stderr": f'File "D:\\x\\generated_code\\{name}\\{cell}\\{f.name}", line 3 in thinkon'})
            grades.append({"cell": cell, "task": app, "run": run, "conclusion": "holds",
                           "conclusion_detail": "ok dp_x.y 1.0"})
            if repaired:
                f.with_suffix(".repair.json").write_text(
                    json.dumps([{"stdout_tail": "repaired out", "stderr_tail": ""}]), encoding="utf-8")
    (grid / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    with (grid / "app_grades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grades[0]))
        w.writeheader()
        w.writerows(grades)
    if repaired:
        (grid / "repair_config.json").write_text("{}", encoding="utf-8")
    return grid


def two_arm_grids(root: Path, runs=(1, 2, 3)) -> list[Path]:
    return [make_grid(root, "t7_wf_gemini_v2", f"{MODEL}__OpenDP_thinkon_wf", runs),
            make_grid(root, "t7_base_gemini_r0", f"{MODEL}__OpenDP_thinkon", runs)]


def read_key(out: Path) -> list[dict]:
    return list(csv.DictReader((out / "key.csv").open(encoding="utf-8")))


def write_grades(path: Path, rows: list[dict], bom=False) -> Path:
    cols = ["id", "task", "hand_grade", "reason", "evidence", "guessed_arm"]
    with path.open("w", newline="", encoding="utf-8-sig" if bom else "utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore", restval="")
        w.writeheader()
        w.writerows(rows)
    return path


def test_export_hides_arm():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = blind.export_blind(two_arm_grids(root), root / "out", seed=1)
        files = [f for f in out.iterdir() if f.name != "key.csv"]
        assert len(read_key(out)) == 12 and len([f for f in files if f.suffix == ".py"]) == 12
        assert "README.txt" in {f.name for f in files}
        for f in files:
            text = f.name + "\n" + f.read_text(encoding="utf-8")
            assert not LEAKS.search(text), (f.name, LEAKS.search(text).group())
        assert {r["arm"] for r in read_key(out)} == {"wf", "base"}
        # the grader still sees which app it is, and the conclusion result
        txt = next(f for f in files if f.suffix == ".txt" and f.name != "README.txt").read_text(encoding="utf-8")
        assert "conclusion_holds: holds" in txt
        template = list(csv.DictReader((out / "grades_template.csv").open(encoding="utf-8")))
        assert set(template[0]) == {"id", "task", "hand_grade", "reason", "evidence", "guessed_arm"}
        assert {r["task"] for r in template} == set(APPS)


def test_file_times_do_not_leak_order():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = blind.export_blind(two_arm_grids(root), root / "out", seed=1)
        assert len({f.stat().st_mtime for f in out.iterdir()}) == 1


def test_strips_banner_and_comments():
    code = blind.scrub_code(CODE + "# an ordinary note\n")
    assert "Filled prompt" not in code and "fix2" not in code and not LEAKS.search(code), LEAKS.search(code)
    assert "# an ordinary note" in code and "x = 1" in code and "import json" in code
    assert "explanation of the output" in code  # \bplan does not hit "explanation"
    assert "json.dumps" in code
    compile(code, "s", "exec")  # scrubbing strings and comments leaves valid Python
    log = blind.scrub_text(f'File "D:\\a\\b\\generated_code\\g\\{MODEL}__OpenDP_wf\\app_code_1.py" {MODEL} fix2')
    assert "generated_code" not in log and MODEL not in log and "fix2" not in log and "_wf" not in log


def test_scrub_leaves_code_identifiers_alone():
    code = 'plan = 1\nprint(plan)\nprint(f"{plan}")\n'
    assert blind.scrub_code(code) == code  # only docstrings, comments and plain printed labels change


def test_repaired_grid_replaces_round_zero():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        cell = f"{MODEL}__OpenDP_thinkon"  # repair_grid keeps the cell name
        g0 = make_grid(root, "r0", cell, runs=(1,), apps=APPS[:1])
        g2 = make_grid(root, "r2", cell, runs=(1,), apps=APPS[:1], repaired=True)
        (g2 / cell / "app-gopher-sqf_code_1.py").write_text("print(2)\n", encoding="utf-8")
        for n, order in enumerate(([g0, g2], [g2, g0])):
            out = blind.export_blind(order, root / f"out{n}", seed=1)
            key = read_key(out)
            assert len(key) == 1 and key[0]["grid"] == "r2"
            assert (out / f"{key[0]['id']}.py").read_text(encoding="utf-8") == "print(2)\n"
            assert "repaired out" in (out / f"{key[0]['id']}.txt").read_text(encoding="utf-8")


def test_conclusion_dash_is_missing():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        cell = f"{MODEL}__OpenDP_thinkon"
        g = make_grid(root, "g", cell, runs=(1,), apps=APPS[:1])
        with (g / "app_grades_median.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["cell", "task", "run", "conclusion", "conclusion_detail", "median_conclusion",
                        "median_conclusion_detail"])
            w.writerow([cell, APPS[0], 1, "holds", "ok dp_x.y 1.0", "-", "-"])
        out = blind.export_blind([g], root / "out", seed=1)
        assert "conclusion_holds: holds (ok dp_x.y 1.0)" in next(out.glob("*.txt")).read_text(encoding="utf-8")
        with (g / "app_grades_median.csv").open("w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["cell", "task", "run", "conclusion", "conclusion_detail", "median_conclusion",
                        "median_conclusion_detail"])
            w.writerow([cell, APPS[0], 1, "holds", "ok", "fails", "median FAIL"])
        out = blind.export_blind([g], root / "out2", seed=1)
        assert "conclusion_holds: fails (median FAIL)" in next(out.glob("*.txt")).read_text(encoding="utf-8")


def test_merge_roundtrip_and_blinding_index():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        out = blind.export_blind(two_arm_grids(root), root / "out", seed=2)
        key = {r["id"]: r for r in read_key(out)}
        # a grader who is right on every wf script and wrong on base, except two base scripts marked unsure
        rows, unsure = [], 0
        for i, k in key.items():
            guess = "B" if k["arm"] == "wf" or unsure >= 2 else "unsure"  # A = base, B = wf
            unsure += guess == "unsure"
            rows.append({"id": i, "task": k["task"], "hand_grade": "G", "reason": f"r-{i}", "evidence": "e",
                         "guessed_arm": guess})
        grades = write_grades(root / "grades.csv", rows[:-1] + [{**rows[-1], "hand_grade": ""}], bom=True)
        merged = list(csv.DictReader(blind.merge_blind(out, grades).open(encoding="utf-8")))
        assert len(merged) == 12
        for r in merged:
            k = key[r["id"]]
            assert (r["arm"], r["grid"], r["cell"], r["task"], r["run"]) == (k["arm"], k["grid"], k["cell"],
                                                                            k["task"], k["run"])
            assert r["reason"] == f"r-{r['id']}"
        idx = blind.blinding_index(merged)
        assert idx["wf"]["guessed"] == 6 and idx["wf"]["correct"] == 6 and idx["wf"]["rate"] == 1.0
        assert idx["base"]["unsure"] == 2 and idx["base"]["guessed"] == 4 and idx["base"]["correct"] == 0
        report = (out / "blinding_report.txt").read_text(encoding="utf-8")
        assert "not graded: 1" in report and "6/6" in report and "0/4" in report
        write_grades(root / "dup.csv", rows[:2] + rows[:1])
        with pytest.raises(ValueError, match="duplicate"):
            blind.merge_blind(out, root / "dup.csv")
        write_grades(root / "bad.csv", rows + [{"id": "deadbeef", "hand_grade": "G"}])
        with pytest.raises(ValueError, match="deadbeef"):
            blind.merge_blind(out, root / "bad.csv")


def test_sample_stratified():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        grids = two_arm_grids(root, runs=(1, 2, 3, 4))
        out = blind.export_blind(grids, root / "out", seed=3, sample=2)
        key = read_key(out)
        counts = {}
        for r in key:
            counts[(r["task"], r["arm"])] = counts.get((r["task"], r["arm"]), 0) + 1
        assert len(key) == 8 and set(counts.values()) == {2} and len(counts) == 4
        again = blind.export_blind(grids, root / "out2", seed=3, sample=2)
        assert [(r["cell"], r["task"], r["run"]) for r in read_key(again)] == \
               [(r["cell"], r["task"], r["run"]) for r in key]
        assert all(re.fullmatch(r"[0-9a-f]{8}", r["id"]) for r in key)


def add_cell(grid: Path, cell: str, runs=(1, 2)) -> None:
    (grid / cell).mkdir()
    for run in runs:
        (grid / cell / f"{APPS[0]}_code_{run}.py").write_text("x = 1\n", encoding="utf-8")


def test_sample_strata_are_per_cell():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        grids = [make_grid(root, "w", f"{MODEL}__OpenDP_thinkon_wf", (1, 2), APPS[:1]),
                 make_grid(root, "b", f"{MODEL}__OpenDP_thinkon", (1, 2), APPS[:1])]
        add_cell(grids[0], f"{MODEL}_ragk3_OpenDP_th_code_thinkon_wf")
        add_cell(grids[1], f"{MODEL}_ragk3_OpenDP_th_code_thinkon")
        out = blind.export_blind(grids, root / "out", seed=1, sample=1)
        counts = {}
        for r in read_key(out):
            k = (r["cell"].removesuffix("_wf"), r["arm"])
            counts[k] = counts.get(k, 0) + 1
        assert len(counts) == 4 and set(counts.values()) == {1}


def test_unmatched_cells_and_cells_filter():
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        grids = two_arm_grids(root, runs=(1,))
        add_cell(grids[0], f"{MODEL}_ragk3_OpenDP_th_code_thinkon_wf", runs=(1,))  # only the wf arm has this cell
        assert len(read_key(blind.export_blind(grids, root / "o1", seed=1))) == 4  # matched cells only
        assert len(read_key(blind.export_blind(grids, root / "o2", seed=1, allow_unmatched=True))) == 5
        only = blind.export_blind(grids, root / "o3", seed=1, allow_unmatched=True, cells=["*__OpenDP_*"])
        assert len(read_key(only)) == 4
