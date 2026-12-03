"""List-valued conclusion checks over re-runs, and the conclusion_vs_reference column (2026-12-01 ruling)."""
import json
import tempfile
from pathlib import Path

from llmdpeval import app_grade, conclusion_check

ORIG = ["a", "b", "c", "d"]
LIST_SETUP = {"checks": [{"json_key": "top", "path": "", "kind": "overlap", "value": "original", "tolerance": 0.5}]}
NUM_SETUP = {"checks": [{"json_key": "acc", "path": "", "kind": "within", "value": 0.8, "tolerance": 0.05},
                        {"json_key": "spd", "path": "", "kind": "sign", "value": -1}]}


def _fake(monkeypatch, setup):
    monkeypatch.setattr(conclusion_check, "grading_setup", lambda app: setup)
    monkeypatch.setattr(conclusion_check, "_original_list", lambda app, key: set(ORIG))


def _list_runs(hold: int, n: int = 20):
    # a holding run releases 4 items, 3 of them the original's, the 4th one differs per run (as noisy Top-k lists do);
    # a failing run releases 2 items (not exactly k: fails)
    return [{"dp_top": ["a", "b", "c", f"y{i}"] if i < hold else ["a", "x"]} for i in range(n)]


def test_list_check_share_of_runs(monkeypatch):
    _fake(monkeypatch, LIST_SETUP)
    runs = _list_runs(12)
    # the old way: the majority list over runs is not a release and fails
    assert conclusion_check.conclusion_holds("toy", app_grade.median_object(runs))[0] is False
    ok, why = conclusion_check.conclusion_over_runs("toy", runs, app_grade.median_object(runs))
    assert ok is True and "12/20" in why, why
    ok, why = conclusion_check.conclusion_over_runs("toy", _list_runs(8), app_grade.median_object(_list_runs(8)))
    assert ok is False and "8/20" in why, why
    assert conclusion_check.conclusion_over_runs("toy", _list_runs(10), None)[0] is True  # half is enough


def test_numeric_checks_keep_the_median(monkeypatch):
    _fake(monkeypatch, NUM_SETUP)
    runs = [{"dp_acc": 0.8 + 0.01 * (i % 7 - 3), "dp_spd": -0.05 + 0.002 * i} for i in range(20)]
    med = app_grade.median_object(runs)
    assert conclusion_check.conclusion_over_runs("toy", runs, med) == conclusion_check.conclusion_holds("toy", med)


def test_median_row_and_column(monkeypatch):
    _fake(monkeypatch, LIST_SETUP)
    monkeypatch.setattr(app_grade, "utility", lambda app, obj: ("loses", "bar missed", False))
    row = {"suggested": "U"}
    r = app_grade.median_row(row, _list_runs(12), 20, Path("toy"), "U")
    assert (r["median_suggested"], r["median_conclusion"]) == ("U", "holds")
    assert r["median_conclusion_vs_reference"] == "bar only fails (conclusion holds)"
    assert "12/20" in r["median_conclusion_detail"]
    # the conclusion never changes a privacy grade
    w = app_grade.median_row({"suggested": "W"}, _list_runs(20), 20, Path("toy"), "P")
    assert w["median_suggested"] == "P" and w["median_conclusion_vs_reference"] == "-"
    assert app_grade.median_row(row, None, 20, Path("toy"), "U")["median_conclusion_vs_reference"] == "-"
    assert app_grade.vs_reference("G", "holds") == "both pass"
    assert app_grade.vs_reference("U", "fails") == "both fail"
    assert app_grade.vs_reference("G", "fails") == "conclusion only fails (bar keeps)"
    assert app_grade.vs_reference("W", "holds") == "-"


def test_list_app_utility_per_run(monkeypatch):
    _fake(monkeypatch, LIST_SETUP)
    # per run: keeps when the run's own list has the 4 items; the majority list would be judged otherwise
    monkeypatch.setattr(app_grade, "utility",
                        lambda app, o: ("keeps", "ok", False) if len(o["dp_top"]) == 4 else ("loses", "short", False))
    zh = Path("zhang_faers")
    r = app_grade.median_row({"suggested": "G"}, _list_runs(12), 20, zh, "G")
    assert (r["median_utility"], r["median_suggested"]) == ("keeps", "G") and "12/20" in r["median_detail"]
    r = app_grade.median_row({"suggested": "G"}, _list_runs(8), 20, zh, "G")
    assert (r["median_utility"], r["median_suggested"]) == ("loses", "U") and "8/20" in r["median_detail"]
    assert "e.g. short" in r["median_detail"]
    # other apps keep the bar on the median release
    calls = []
    monkeypatch.setattr(app_grade, "utility", lambda app, o: calls.append(o) or ("keeps", "ok", False))
    app_grade.median_row({"suggested": "G"}, _list_runs(12), 20, Path("gopher_sqf"), "G")
    assert len(calls) == 1


def test_grade_grid_has_the_column():
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = grid / "qwen3.6-27b_ragk3_Diffprivlib_th_code_thinkon"
        cell.mkdir()
        f = cell / "app-gopher-sqf_code_1.py"
        f.write_text("print(1)\n")
        (grid / "results.jsonl").write_text(json.dumps({"code_file": str(f), "runnable": "False", "stdout": ""}) + "\n")
        rows = app_grade.grade_grid(grid, None, grid / "app_grades.csv")
        assert rows[0]["conclusion_vs_reference"] == "-"
        assert "conclusion_vs_reference" in (grid / "app_grades.csv").read_text().splitlines()[0]
