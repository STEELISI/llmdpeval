"""Grading: the conclusion check, list checks and the utility bar per re-run, and the blinded hand-grading export
(llmdpeval.blind). No LLM, no network, no generated code is run.

  PYTHONPATH=src python -m pytest tests/test_grading.py
"""
import csv
import json
import re
from pathlib import Path

from llmdpeval import app_grade, blind, conclusion_check


def test_conclusion_check_on_one_app():
    ref = conclusion_check.reference_median("gopher_sqf")
    assert conclusion_check.conclusion_holds("gopher_sqf", ref)[0] is True
    assert conclusion_check.conclusion_holds("gopher_sqf", dict(ref, dp_spd=-ref["dp_spd"]))[0] is False
    ok, why = conclusion_check.conclusion_holds("gopher_sqf", {"dp_accuracy": 0.68})
    assert ok is None and "dp_spd" in why  # not checkable


# ---- list checks and the utility bar per re-run (2026-12-01 ruling) ------------------------------------------------
LIST_SETUP = {"checks": [{"json_key": "top", "path": "", "kind": "overlap", "value": "original", "tolerance": 0.5}]}


def _list_runs(hold: int, n: int = 20):
    # a holding run releases 4 items, 3 of them the original's (the 4th differs per run, as noisy Top-k lists do);
    # a failing run releases 2 items (not exactly k: fails)
    return [{"dp_top": ["a", "b", "c", f"y{i}"] if i < hold else ["a", "x"]} for i in range(n)]


def test_list_checks_and_utility_bar_per_run(monkeypatch):
    monkeypatch.setattr(conclusion_check, "grading_setup", lambda app: LIST_SETUP)
    monkeypatch.setattr(conclusion_check, "_original_list", lambda app, key: {"a", "b", "c", "d"})
    runs = _list_runs(12)
    assert conclusion_check.conclusion_holds("toy", app_grade.median_object(runs))[0] is False  # the majority list
    ok, why = conclusion_check.conclusion_over_runs("toy", runs, app_grade.median_object(runs))
    assert ok is True and "12/20" in why, why
    assert conclusion_check.conclusion_over_runs("toy", _list_runs(8), None)[0] is False
    monkeypatch.setattr(app_grade, "utility",
                        lambda app, o: ("keeps", "ok", False) if len(o["dp_top"]) == 4 else ("loses", "short", False))
    r = app_grade.median_row({"suggested": "G"}, _list_runs(12), 20, Path("zhang_faers"), "G")
    assert (r["median_utility"], r["median_suggested"]) == ("keeps", "G") and "12/20" in r["median_detail"]
    r = app_grade.median_row({"suggested": "G"}, _list_runs(8), 20, Path("zhang_faers"), "G")
    assert (r["median_utility"], r["median_suggested"]) == ("loses", "U") and "8/20" in r["median_detail"]


# ---- blinded export ------------------------------------------------------------------------------------------------
MODEL = "gemini-3.5-flash-lite"
APPS = ["app-gopher-sqf", "app-frymer-cces"]
CODE = '''"""Fairness debugging on SQF, following the checked DP plan with public metadata."""
# plan: follow the skill workflow for this app
# Filled prompt
import json
x = 1  # fix2 repaired this
print("Executing the plan's releases as planned")
print(json.dumps({"dp": x}))
'''
LEAKS = re.compile(r"_wf|" + re.escape(MODEL) + r"|thinkon|rag-?k\d|fix2|\bplan|\bskill|\bwork-?flow|public metadata"
                   r"|generated_code", re.I)


def make_grid(root: Path, name: str, cell: str) -> Path:
    """A grid with one cell: a script per app and run, results.jsonl, app_grades.csv."""
    grid = root / name
    (grid / cell).mkdir(parents=True)
    results, grades = [], []
    for app in APPS:
        for run in (1, 2, 3):
            f = grid / cell / f"{app}_code_{run}.py"
            f.write_text(CODE, encoding="utf-8")
            results.append({"code_file": f"generated_code/{name}/{cell}/{f.name}", "runnable": "True",
                            "stdout": f"model {MODEL} done\n{{\"dp\": 1}}\n",
                            "stderr": f'File "D:\\x\\generated_code\\{name}\\{cell}\\{f.name}", line 3 in thinkon'})
            grades.append({"cell": cell, "task": app, "run": run, "conclusion": "holds", "conclusion_detail": "ok"})
    (grid / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in results), encoding="utf-8")
    with (grid / "app_grades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(grades[0]))
        w.writeheader()
        w.writerows(grades)
    return grid


def test_blind_export_hides_the_arm_and_merge_round_trips(tmp_path):
    grids = [make_grid(tmp_path, "t7_wf_gemini_v2", f"{MODEL}__OpenDP_thinkon_wf"),
             make_grid(tmp_path, "t7_base_gemini_r0", f"{MODEL}__OpenDP_thinkon")]
    out = blind.export_blind(grids, tmp_path / "out", seed=2)
    files = [f for f in out.iterdir() if f.name != "key.csv"]
    assert len([f for f in files if f.suffix == ".py"]) == 12
    for f in files:
        text = f.name + "\n" + f.read_text(encoding="utf-8")
        assert not LEAKS.search(text), (f.name, LEAKS.search(text).group())
    assert len({f.stat().st_mtime for f in out.iterdir()}) == 1  # file times do not leak the order
    key = {r["id"]: r for r in csv.DictReader((out / "key.csv").open(encoding="utf-8"))}
    assert {r["arm"] for r in key.values()} == {"wf", "base"}
    rows = [{"id": i, "task": k["task"], "hand_grade": "G", "reason": f"r-{i}", "evidence": "e",
             "guessed_arm": "B" if k["arm"] == "wf" else "A"} for i, k in key.items()]  # A = base, B = wf
    with (tmp_path / "grades.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    merged = list(csv.DictReader(blind.merge_blind(out, tmp_path / "grades.csv").open(encoding="utf-8")))
    assert len(merged) == 12
    for r in merged:
        k = key[r["id"]]
        assert (r["arm"], r["cell"], r["task"], r["run"], r["reason"]) == (k["arm"], k["cell"], k["task"], k["run"],
                                                                         f"r-{r['id']}")
    assert blind.blinding_index(merged)["wf"]["correct"] == 6
