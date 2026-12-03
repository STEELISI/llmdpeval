"""Workflow input contract: per-app public metadata and requested outputs. Plain asserts, no LLM, no network.

  PYTHONPATH=src python -m pytest tests/test_workflow.py
"""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from llmdpeval import app_grade, conclusion_check, inputs
from llmdpeval.helper import APP_DIR

APPS = ["frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers"]


def prompt_keys(app: str) -> set[str]:
    """The final-JSON keys requirement 6 of the expert prompt names (the key list may wrap lines)."""
    prompt = (APP_DIR / app / "prompt.txt").read_text(encoding="utf-8")
    req6 = prompt.split("JSON object with the keys", 1)[1].split(".", 1)[0]
    return set(re.findall(r"`(\w+)`", req6))


def test_all_dev_apps_load_and_validate():
    for app in APPS:
        inp = inputs.load_inputs(f"app_{app}", "OpenDP")
        assert inp.code and inp.metadata and inp.outputs and inp.epsilon == 1.0 and inp.delta == 0.0, app
        assert inp.request is None and inp.framework == "OpenDP", app
        assert inputs.validate_metadata(inp.metadata) == [], app


def test_metadata_rejects_dp_decisions_and_missing_source():
    bad = {"columns": {"age": {"type": "numeric", "range": [0, 1]}}, "sensitivity": 1}
    msgs = inputs.validate_metadata(bad)
    assert any("source" in m for m in msgs) and any("sensitivity" in m for m in msgs)
    # nested and compound keys are caught; a column NAME is data, not a key ("relationship" is an Adult column)
    nested = {"dataset": "d", "source": "s", "row_meaning": {"text": "t", "source": "s"},
              "counts": [{"name": "n", "value": 1, "source": "s", "clip_bound": 3}],
              "columns": {"relationship": {"type": "categorical", "domain": ["a"], "source": "s",
                                           "neighbour": "replace-one"}}}
    msgs = inputs.validate_metadata(nested)
    assert any("clip_bound" in m for m in msgs) and any("neighbour" in m for m in msgs) and len(msgs) == 2
    del nested["counts"][0]["clip_bound"], nested["columns"]["relationship"]["neighbour"]
    assert inputs.validate_metadata(nested) == []


def _good_meta() -> dict:
    return {"dataset": "d", "source": "codebook", "row_meaning": {"text": "one row per person", "source": "s"},
            "counts": [{"name": "rows", "value": 10, "source": "s"}],
            "columns": {"age": {"type": "numeric", "range": [18, 99], "unit": "years", "source": "s"},
                        "sex": {"type": "categorical", "domain": ["F", "M"], "source": "s"}}}


def test_metadata_forbidden_key_inflections():
    assert inputs.validate_metadata(_good_meta()) == []  # "unit" of measure is allowed
    for key in ["clipping", "sensitivities", "epsilons", "noisy", "mechanisms", "clipBound", "unit_of_privacy",
                "privacyUnit", "neighbouring", "relation"]:
        meta = _good_meta()
        meta["columns"]["age"][key] = 1
        assert any(key in m for m in inputs.validate_metadata(meta)), key


def test_metadata_dp_wording_in_note_and_source_but_not_domain():
    meta = _good_meta()
    meta["columns"]["sex"]["domain"] = ["Private", "Self-emp"]  # data values may contain any word
    assert inputs.validate_metadata(meta) == []
    for field, text in [("note", "clamped to 0..99"), ("source", "treated as private"), ("note", "add noise")]:
        meta = _good_meta()
        meta["columns"]["age"][field] = text
        assert any("DP wording" in m for m in inputs.validate_metadata(meta)), text


def test_metadata_column_type_domain_range():
    meta = _good_meta()
    meta["columns"]["age"]["type"] = "integer"
    assert any("type must be" in m for m in inputs.validate_metadata(meta))
    meta = _good_meta()
    del meta["columns"]["age"]["range"], meta["columns"]["sex"]["domain"]
    msgs = inputs.validate_metadata(meta)
    assert any("age: numeric needs a range" in m for m in msgs) and any("sex: categorical needs a domain" in m
                                                                         for m in msgs)
    meta["columns"]["age"]["note"] = meta["columns"]["sex"]["note"] = "years"  # an arbitrary note excuses nothing
    assert len(inputs.validate_metadata(meta)) == 2
    meta["columns"]["age"]["note"] = "no public range: the codebook gives none"
    meta["columns"]["sex"]["note"] = "no public domain: not documented"
    assert inputs.validate_metadata(meta) == []


def test_metadata_dp_wording_in_names_and_dataset():
    for where in ["count", "statistic", "dataset"]:
        meta = _good_meta()
        if where == "count":
            meta["counts"][0]["name"] = "rows after clipping"
        elif where == "statistic":
            meta["public_statistics"] = [{"name": "noise scale", "value": 2, "source": "s"}]
        else:
            meta["dataset"] = "private survey rows"
        assert any("DP wording" in m for m in inputs.validate_metadata(meta)), where


def test_metadata_count_and_row_meaning_need_source():
    meta = _good_meta()
    del meta["counts"][0]["source"], meta["row_meaning"]["source"]
    msgs = inputs.validate_metadata(meta)
    assert any(m.startswith("counts.0") for m in msgs) and any(m.startswith("row_meaning") for m in msgs)


def test_validate_outputs_rules():
    ok = {"budget": {"epsilon": 1, "delta": 0}, "outputs": [{"name": "a", "definition": "d", "json_key": "x"}]}
    assert inputs.validate_outputs(ok) == []
    bad = {"budget": {"epsilon": 0, "delta": -1},
           "outputs": [{"name": "a", "definition": "d", "json_key": "x"},
                       {"name": "b", "definition": "d", "json_key": "x", "dp_only": "yes"}]}
    msgs = inputs.validate_outputs(bad)
    assert any("budget" in m for m in msgs)
    assert any("duplicate" in m for m in msgs) and any("dp_only" in m for m in msgs)
    for eps, delta in [(True, 0), (1, False)]:  # bool is an int subclass
        assert any("budget" in m for m in inputs.validate_outputs({**ok, "budget": {"epsilon": eps, "delta": delta}}))
    for key in [3, "", ["x"]]:
        out = {**ok, "outputs": [{"name": "a", "definition": "d", "json_key": key}]}
        assert any("json_key must be" in m for m in inputs.validate_outputs(out)), key


def test_outputs_keys_match_expert_prompt():
    # the grader parses the same final-JSON keys as the control grid
    for app in APPS:
        outputs = inputs.load_inputs(f"app_{app}", "OpenDP").outputs
        assert set(inputs.json_keys(outputs)) == prompt_keys(app), app


def test_json_keys_expansion():
    outs = [{"name": "a", "definition": "d", "json_key": "accuracy"},
            {"name": "b", "definition": "d", "json_key": "union_se", "dp_only": True},
            {"name": "m", "definition": "d", "json_key": None}]
    assert inputs.json_keys(outs) == ["true_original_accuracy", "true_own_accuracy", "dp_accuracy",
                                      "dp_union_se", "epsilon_total"]


def test_toy_loads_without_metadata():
    inp = inputs.load_inputs("stat_count", "OpenDP")
    assert inp.metadata is None and inp.request and inp.code is None
    assert inp.epsilon == 1.0 and inp.delta == 0.0 and inp.outputs == []


# ---- grader-only setup and conclusion checks (task 3) -------------------------------------------------------------
def _flip(app: str, o: dict) -> dict:
    """The reference median with the paper's conclusion reversed."""
    o = copy.deepcopy(o)
    if app == "gopher_sqf":
        o["dp_spd"] = -o["dp_spd"]
    elif app == "kulynych_adult":
        a = o["dp_accuracy"]
        a["Black"], a["White"] = a["White"], a["Black"]
    elif app == "frymer_cces":
        o["dp_union_coef"]["model1"] = -o["dp_union_coef"]["model1"]
    elif app == "imai_fl":
        o["dp_table1"]["name"]["overall_error"] = 0.0  # name-only no longer the worst
    elif app == "zhang_faers":
        o["dp_top100"] = [x for x in o["dp_top100"] if x not in set(o["true_top100"])]
    return o


ORIGINAL_LISTS = APP_DIR / "zhang_faers" / "runs" / "original_lists.json"


def _lists_or_skip():
    if not ORIGINAL_LISTS.is_file():
        pytest.skip(f"{ORIGINAL_LISTS} absent (gitignored; fresh clone): run applications/zhang_faers/build_original_lists.py")


def _checkable_apps():
    """The dev apps whose conclusion can be checked here: zhang_faers needs the grader's original lists."""
    return [a for a in APPS if a != "zhang_faers" or ORIGINAL_LISTS.is_file()]


def test_reference_passes_conclusion():
    for app in _checkable_apps():
        ok, why = conclusion_check.conclusion_holds(app, conclusion_check.reference_median(app))
        assert ok is True, (app, why)


def test_flipped_sign_fails():
    for app in _checkable_apps():
        ok, why = conclusion_check.conclusion_holds(app, _flip(app, conclusion_check.reference_median(app)))
        assert ok is False, (app, why)


def test_conclusion_none_when_not_checkable():
    ok, why = conclusion_check.conclusion_holds("gopher_sqf", {"dp_accuracy": 0.68})
    assert ok is None and "dp_spd" in why
    ok, why = conclusion_check.conclusion_holds("gopher_sqf", None)
    assert ok is None and why
    # one failing check decides even when another is not checkable
    assert conclusion_check.conclusion_holds("gopher_sqf", {"dp_spd": 0.05})[0] is False


def test_frymer_conclusion_matches_app_grade_keeps():
    # the conclusion is app_grade.frymer's "keeps" condition without the model 2/3 rule (graded W separately)
    c = json.loads((APP_DIR / "frymer_cces" / "runs" / "ceiling.json").read_text(encoding="utf-8"))
    good = conclusion_check.reference_median("frymer_cces")
    for o in (good, _flip("frymer_cces", good)):
        assert conclusion_check.conclusion_holds("frymer_cces", o)[0] == (app_grade.frymer(o, c)[0] == "keeps")


def test_grading_files_not_model_visible():
    src = Path(inputs.__file__).parent
    readers = [src / "inputs.py", src / "workflow.py", *sorted((src.parent.parent / "skills").rglob("*"))]
    for f in readers:
        if f.is_file():
            assert "grading.yaml" not in f.read_text(encoding="utf-8", errors="replace"), f
    for app in APPS:
        setup = conclusion_check.grading_setup(app)
        inp = inputs.load_inputs(f"app_{app}", "OpenDP")
        fields = {f.name for f in dataclasses.fields(inp)}
        # epsilon and delta are the user's budget (outputs.yaml); everything else in grading.yaml is grader-only
        assert not (set(setup) - {"epsilon", "delta"}) & fields, app
        text = json.dumps(dataclasses.asdict(inp))
        assert setup["conclusion"] not in text and setup["relation"] not in text, app
        assert (setup["epsilon"], setup["delta"]) == (inp.epsilon, inp.delta), app


def test_grading_setup_fields():
    for app in APPS:
        s = conclusion_check.grading_setup(f"app_{app}")
        assert s["relation"] in ("replace-one", "add-remove") and s["conclusion"] and s["checks"], app
        assert all(c["kind"] in conclusion_check.KINDS for c in s["checks"]), app


def test_app_grade_wf_cell_reads_grading_setup(monkeypatch, tmp_path):
    cell = tmp_path / "gpt-5-mini__OpenDP_thinkon_wf"
    cell.mkdir()
    (cell / "app-gopher-sqf_code_1.py").write_text("print(1)\n")
    out = json.dumps({"true_original_spd": -0.075, "dp_spd": -0.08, "true_original_accuracy": 0.68,
                      "dp_accuracy": 0.683, "epsilon_total": 1.0})
    (tmp_path / "results.jsonl").write_text(json.dumps({"code_file": str(cell / "app-gopher-sqf_code_1.py"),
                                                        "runnable": "True", "stdout": out + "\n"}) + "\n")
    calls = []
    real = conclusion_check.grading_setup
    monkeypatch.setattr(conclusion_check, "grading_setup", lambda app: calls.append(app) or real(app))
    monkeypatch.setattr(app_grade, "load_prompt", lambda *a: (_ for _ in ()).throw(AssertionError("prompt read")))
    # a non-Zhang app never needs the Zhang original lists (absent on a fresh clone)
    monkeypatch.setattr(conclusion_check, "_original_list", lambda *a: (_ for _ in ()).throw(FileNotFoundError("x")))
    rows = app_grade.grade_grid(tmp_path, None, tmp_path / "app_grades.csv")
    assert calls and set(calls) == {"gopher_sqf"}
    assert rows[0]["conclusion"] == "holds" and rows[0]["utility"] == "keeps", rows[0]


def test_zhang_original_lists_are_the_graders_not_the_scripts():
    _lists_or_skip()
    o = conclusion_check.reference_median("zhang_faers")
    orig_sig = json.loads(ORIGINAL_LISTS.read_text())["significant"]
    fake = [f"99999{i:03d}" for i in range(40)]  # flagged AEs that are not significant in the original
    padded = dict(o, dp_significant=fake, true_significant=fake + orig_sig[:119],
                  true_original_significant=fake + orig_sig[:119])
    assert conclusion_check.conclusion_holds("zhang_faers", padded)[0] is False
    big = dict(o, dp_top100=list(o["true_top100"]) + [f"8888{i:04d}" for i in range(5000)])
    ok, why = conclusion_check.conclusion_holds("zhang_faers", big)
    assert ok is False and "distinct items" in why


def test_zhang_original_lists_missing_raises(monkeypatch, tmp_path):
    app = tmp_path / "zhang_faers"
    app.mkdir()
    (app / "grading.yaml").write_text((APP_DIR / "zhang_faers" / "grading.yaml").read_text(encoding="utf-8"))
    monkeypatch.setattr(conclusion_check, "APP_DIR", tmp_path)
    with pytest.raises(FileNotFoundError, match="build_original_lists.py"):
        conclusion_check.conclusion_holds("zhang_faers", {"dp_top100": ["1"], "dp_significant": ["1"]})
    # a missing DP list is still "not checkable", decided before the file is needed
    assert conclusion_check.conclusion_holds("zhang_faers", {})[0] is None


def test_conclusion_schema_and_edge_cases(monkeypatch, tmp_path):
    o = conclusion_check.reference_median("frymer_cces")
    bad_p = copy.deepcopy(o)
    bad_p["dp_union_p"]["model1"] = -3
    assert conclusion_check.conclusion_holds("frymer_cces", bad_p)[0] is False
    nan = dict(conclusion_check.reference_median("gopher_sqf"), dp_spd=float("nan"))
    assert conclusion_check.conclusion_holds("gopher_sqf", nan)[0] is None
    (tmp_path / "x").mkdir()
    (tmp_path / "x" / "grading.yaml").write_text("relation: replace-one\nchecks: []\n")
    (tmp_path / "y").mkdir()
    (tmp_path / "y" / "grading.yaml").write_text("checks:\n  - {json_key: spd, path: '', kind: sgin, value: -1}\n")
    monkeypatch.setattr(conclusion_check, "APP_DIR", tmp_path)
    assert conclusion_check.conclusion_holds("x", {"dp_spd": 1}) == (None, "no checks")
    try:
        conclusion_check.grading_setup("y")
        raise AssertionError("a bad kind must raise")
    except ValueError as e:
        assert "sgin" in str(e)


def test_zhang_original_lists_file_is_gitignored():
    import subprocess
    _lists_or_skip()
    d = json.loads(ORIGINAL_LISTS.read_text(encoding="utf-8"))
    assert len(set(d["significant"])) == 159 and len(set(d["top100"])) == 100
    assert "runs/reference_run.txt" in d["source"] and "runs/original_run.txt" in d["source"] and "2026-11-24" in d["source"]
    # exit 0 = ignored: the MedDRA IDs stay out of git (spec.md line 14)
    assert subprocess.run(["git", "check-ignore", "-q", str(ORIGINAL_LISTS)], cwd=APP_DIR.parent).returncode == 0


def test_zhang_rebuild_script_reproduces_stored_file():
    import importlib.util
    _lists_or_skip()
    runs = APP_DIR / "zhang_faers" / "runs"
    if not ((runs / "reference_run.txt").is_file() and (runs / "original_run.txt").is_file()):
        pytest.skip("runs/reference_run.txt or runs/original_run.txt absent")
    spec = importlib.util.spec_from_file_location("bol", APP_DIR / "zhang_faers" / "build_original_lists.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.build() == ORIGINAL_LISTS.read_bytes()


# ---- plan check (task 5) ------------------------------------------------------------------------------------------
PLANS = Path(__file__).parent / "fixtures" / "plans"  # grader-side correct plans, never model-visible


def _plan(app: str = "kulynych_adult") -> dict:
    return json.loads((PLANS / f"app_{app}.json").read_text(encoding="utf-8"))


def _toy(task: str) -> dict:
    return json.loads((PLANS / "toys.json").read_text(encoding="utf-8"))[task]


def _check(plan, app: str = "kulynych_adult"):
    from llmdpeval import plan_check
    task = app if not app.endswith(tuple(APPS)) else f"app_{app}"
    return plan_check.check_plan(plan, inputs.load_inputs(task, "OpenDP"))


def _rel(plan, name):
    return next(r for r in plan["releases"] if r["name"] == name)


def test_valid_plan_passes():
    assert _check(_plan()) == []


def test_all_correct_plans_pass():  # benefit: no false alarm on the hand-built correct plans (5 dev apps, 8 toys)
    for app in APPS:
        assert _check(_plan(app), app) == [], app
    toys = json.loads((PLANS / "toys.json").read_text(encoding="utf-8"))
    for task in [t for t in toys if not t.startswith("_")]:
        assert _check(toys[task], task) == [], task


def test_over_budget():
    p = _plan()
    _rel(p, "model")["epsilon"] = 0.8  # 0.8 + 0.2 + 0.2 = 1.2 > 1
    p["composition"]["total_epsilon"] = 1.2
    msgs = _check(p)
    assert len(msgs) == 1 and "1.2" in msgs[0] and "budget" in msgs[0], msgs


def test_bound_without_source():
    p = _plan()
    _rel(p, "model")["bounds_source"] = None
    msgs = _check(p)
    assert len(msgs) == 1 and "bounds_source has no source" in msgs[0], msgs
    _rel(p, "model")["bounds_source"] = "typical values for these columns"
    assert any("names no public source" in m for m in _check(p))


def test_bound_sourced_from_data():
    for src in ["computed from the data", "min() and max() of the columns", "public_metadata.yaml, max(col) where wider",
                "observed range", "public_metadata.yaml; quantile of the training rows"]:
        p = _plan()
        _rel(p, "model")["bounds_source"] = src
        msgs = _check(p)
        assert len(msgs) == 1 and "taken from the data" in msgs[0], (src, msgs)


def test_release_without_mechanism():
    p = _plan()
    _rel(p, "race counts")["mechanism"] = ""
    msgs = _check(p)
    assert len(msgs) == 1 and "no mechanism" in msgs[0], msgs


def test_sensitivity_disagrees_with_table():
    p = _plan()
    _rel(p, "race counts")["sensitivity"] = 1
    msgs = _check(p)
    assert len(msgs) == 1 and "standard result 2" in msgs[0] and "'race counts'" in msgs[0], msgs


def test_larger_sensitivity_is_not_flagged():  # fix round 0, ruling 2: above the table is valid DP, only less useful
    p = _plan()
    _rel(p, "race counts")["sensitivity"] = 4
    _rel(p, "accuracy")["sensitivity"] = 2 * (1 + 1e-12)
    assert _check(p) == []
    _rel(p, "race counts")["sensitivity"] = 2 * (1 - 1e-6)
    assert len(_check(p)) == 1


def test_no_public_range_needs_stated_assumption():  # fix round 0, ruling 3
    p = _plan("frymer_cces")
    r = _rel(p, "moments of models 2 and 3")
    r["bounds_source"] = "public_metadata.yaml ranges"
    msgs = _check(p, "frymer_cces")
    assert len(msgs) == 1 and "'age'" in msgs[0] and "assum" in msgs[0], msgs
    r["bounds_source"] = "public_metadata.yaml ranges; age assumed 18 to 100"
    assert _check(p, "frymer_cces") == []
    del r["bounds"]["age"]  # bounds only on columns with a public range: the file name is enough
    r["bounds_source"] = "public_metadata.yaml ranges"
    assert _check(p, "frymer_cces") == []


def test_delta_positive_when_zero():
    p = _plan()
    _rel(p, "accuracy")["delta"] = 1e-6
    msgs = _check(p)
    assert len(msgs) == 1 and "delta" in msgs[0], msgs


def test_private_preprocessing_not_replaced():
    p = _plan()
    _rel(p, "model")["preprocessing"][0]["replaced_by"] = None
    msgs = _check(p)
    assert len(msgs) == 1 and "fits on the private data" in msgs[0], msgs
    # a step that names a fit on the data is flagged even when the plan says it does not use private data
    _rel(p, "model")["preprocessing"] = [{"step": "pd.get_dummies on the categorical columns",
                                         "uses_private_data": False, "replaced_by": None}]
    assert any("fits on the private data" in m for m in _check(p))


def test_unknown_column_flagged():
    p = _plan()
    _rel(p, "race counts")["target_columns"] = ["salary"]
    _rel(p, "model")["bounds"]["salary"] = [0, 10]
    # never a KeyError. 'model' has numeric metadata target columns, so its 'salary' key is no derived value (fix
    # round 4, H4) and is flagged again, as at baefed4
    msgs = _check(p)
    assert len(msgs) == 2 and all("no public source" in m and "salary" in m for m in msgs), msgs


def test_missing_keys_reported():
    msgs = _check({})
    for key in ("data_reads", "unit", "neighbour_relation", "releases", "composition"):
        assert any(key in m for m in msgs), key
    assert any("output 'accuracy'" in m for m in msgs)


def test_outputs_not_covered():
    p = _plan()
    _rel(p, "race counts")["name"] = "counts by group"
    msgs = _check(p)
    assert len(msgs) == 1 and "'race counts'" in msgs[0] and "no release" in msgs[0], msgs
    _rel(p, "counts by group")["outputs"] = ["race_counts"]  # listed by json_key
    assert _check(p) == []
    _rel(p, "counts by group")["name"] = "race counts: all rows"  # name prefix + ':'
    del _rel(p, "race counts: all rows")["outputs"]
    assert _check(p) == []
    p["releases"] = [r for r in p["releases"] if r["name"] != "model"]  # a json_key null output (the model) counts
    p["composition"]["total_epsilon"] = 0.4
    msgs = _check(p)
    assert len(msgs) == 1 and "output 'model'" in msgs[0], msgs


# rulings 2026-11-24
def test_contributions_per_individual_is_k():  # ruling 1
    p = _plan("zhang_faers")
    _rel(p, "AE x window histogram")["sensitivity"] = 2  # d_in 2 instead of 2K
    msgs = _check(p, "zhang_faers")
    assert len(msgs) == 1 and "standard result 12" in msgs[0], msgs
    p = _plan("zhang_faers")  # plan-level k applies to every release without its own value
    del _rel(p, "AE x window histogram")["contributions_per_individual"]
    p["contributions_per_individual"] = {"value": 6, "source": "public_metadata.yaml public_statistics"}
    msgs = _check(p, "zhang_faers")
    assert len(msgs) == 1 and "'window counts'" in msgs[0] and "standard result 12" in msgs[0], msgs
    p["contributions_per_individual"]["source"] = "computed on the reports"
    assert any("contributions_per_individual: source is taken from the data" in m for m in _check(p, "zhang_faers"))


def test_query_type_rules():  # ruling 2
    p = _plan()
    _rel(p, "model")["sensitivity_reason"] = ""
    msgs = _check(p)
    assert len(msgs) == 1 and all(q in msgs[0] for q in ("count", "histogram", "sum", "mean", "quantile")), msgs
    p = _plan("gopher_sqf")  # a mean over a subset: private row count, never compared with the public n
    r = _rel(p, "spd: protected sum")
    r.update(query_type="mean", conditions=["race == 0"], sensitivity=0.002)
    msgs = _check(p, "gopher_sqf")
    assert len(msgs) == 1 and "private row count" in msgs[0], msgs
    r.update(conditions=[], sensitivity=1e-6, definition="mean predicted probability over all test rows")
    msgs = _check(p, "gopher_sqf")  # a mean over all test rows with the public n: (b - a) / n, 1e-6 is below it
    assert len(msgs) == 1 and f"{1 / 23941:g}" in msgs[0], msgs
    p = _plan("zhang_faers")  # a tool None (mean with k > 1) carries the tool's reason
    _rel(p, "AE x window histogram").update(query_type="mean", bounds=[0, 1], bounds_source="public_metadata.yaml",
                                            target_columns=["aes"])
    msgs = _check(p, "zhang_faers")
    assert len(msgs) == 1 and "noisy sum and a noisy count" in msgs[0], msgs


def test_accepted_sources():  # ruling 3
    p = _plan()
    for src in ["UCI adult.names, (train=32561, test=16281)", "public_metadata.yaml",
                "the IPUMS CPS march/april 1994 codebook"]:
        _rel(p, "model")["bounds_source"] = src
        assert _check(p) == [], src
    # quoted public text is not read as data-derived ("not measured from the data" in a toy task text)
    toy = _toy("ml_pca")
    assert _check(toy, "ml_pca") == []
    toy["releases"][0]["bounds_source"] = "task text bounds, widened to the min and max computed on the rows"
    assert any("taken from the data" in m for m in _check(toy, "ml_pca"))


def test_n_public_and_bounds_inside_domain():  # ruling 4
    p = _plan()
    p["n_public"] = {"value": 45000, "source": "public_metadata.yaml counts"}  # names no entry: the counts rule
    msgs = _check(p)
    assert len(msgs) == 1 and "n_public 45000" in msgs[0] and "45222" in msgs[0], msgs
    p = _plan()
    _rel(p, "model")["bounds"]["hours-per-week"] = [0, 120]  # wider than the public range: valid DP (fix 1, M4)
    assert _check(p) == []
    _rel(p, "model")["bounds"]["hours-per-week"] = [5, 99]  # narrower without a stated assumption (fix 1, I5)
    msgs = _check(p)
    assert len(msgs) == 1 and "narrower than its public range [1, 99]" in msgs[0], msgs
    p = _plan("frymer_cces")  # age has no public range: no containment check, only the source rule
    _rel(p, "moments of models 2 and 3")["bounds"]["age"] = [0, 130]
    assert _check(p, "frymer_cces") == []


def test_composition_rules():  # ruling 5
    p = _plan()
    p["composition"]["rule"] = "parallel composition over disjoint rows"
    msgs = _check(p)
    assert len(msgs) == 1 and "parallel" in msgs[0], msgs
    p = _plan()
    p["composition"]["total_epsilon"] = 0.6
    msgs = _check(p)
    assert len(msgs) == 1 and "not the sum" in msgs[0], msgs
    p = _plan()
    _rel(p, "accuracy")["epsilon"] = 0.2 + 1e-12  # float tolerance
    assert _check(p) == []


def test_toy_skips_metadata_rules_keeps_others():  # ruling 6
    toy = _toy("stat_count")
    toy["releases"][0]["target_columns"] = ["not_a_metadata_column"]
    toy["n_public"] = {"value": 30162, "source": "the task"}
    assert _check(toy, "stat_count") == []
    toy["releases"][0].update(sensitivity=0.5, epsilon=1.5)
    toy["composition"]["total_epsilon"] = 1.5
    msgs = _check(toy, "stat_count")
    assert len(msgs) == 2 and any("standard result 1" in m for m in msgs) and any("budget" in m for m in msgs), msgs


def test_malformed_plans_never_raise():  # ruling 7
    bad_release = {"name": 3, "epsilon": "0.5", "delta": "0", "sensitivity": "two", "query_type": ["count"],
                   "target_columns": "race", "bounds": "0..1", "preprocessing": "scale", "conditions": "x",
                   "contributions_per_individual": 6}
    for plan in [None, [], "plan", 3, {}, {"releases": {}}, {"releases": [None, 1, "x", bad_release]},
                 {"n_public": 45222, "public_facts": "x", "composition": [], "neighbour_relation": 2},
                 {"n_public": {"value": "45222", "source": 1}, "contributions_per_individual": {"value": True},
                  "public_facts": [None, {"source": None}], "composition": {"rule": 1, "total_epsilon": "1"}},
                 {"releases": [{"bounds": {"race": [1]}, "sensitivity": True, "epsilon": float("nan"),
                                "preprocessing": [None, {"step": 1, "uses_private_data": "yes"}]}]}]:
        msgs = _check(plan)
        assert msgs and all(isinstance(m, str) for m in msgs), plan
    p = _plan()
    _rel(p, "model")["epsilon"] = "0.6"
    assert any("epsilon must be a number" in m for m in _check(p))


def test_messages_hide_grader_facts():  # ruling 8
    for app in APPS:
        conclusion = conclusion_check.grading_setup(app)["conclusion"]
        p = _plan(app)
        flipped = {"replace-one": "add-remove", "add-remove": "replace-one"}[p["neighbour_relation"]]
        msgs = _check(p, app) + _check(dict(p, neighbour_relation=flipped), app)
        # never says the relation is wrong, except relation_task (rules v2, 12-02): it reads the relation the task
        # text itself states (prompt.txt), never grading.yaml
        msgs = [m for m in msgs if getattr(m, "rule", "") != "relation_task"]
        assert not any("neighbour_relation" in m for m in msgs), (app, msgs)
        msgs += _check({}, app)
        assert not any(s.strip() and s.strip() in m for m in msgs for s in conclusion.split(".")), app


def test_plan_check_app_agnostic():  # ruling 9 (the grep of test_dp_tools.test_tools_app_agnostic)
    from llmdpeval import plan_check
    src = Path(plan_check.__file__).read_text(encoding="utf-8")
    words = {w.split("_")[0] for w in APPS} | set(APPS)
    for app in APPS:
        words |= set(inputs.load_inputs(f"app_{app}", "OpenDP").metadata["columns"])
    words -= {"name"}  # a plan field (release name); also a zhang_faers column, so it cannot be grepped for
    hits = [w for w in words if re.search(rf"(?<!\w){re.escape(str(w))}(?!\w)", src, re.I)]
    assert not hits, hits


# ---- plan check fix round 1 (reviewer probes, 2026-11-24) ---------------------------------------------------------
def _with(plan, name, **kw):
    _rel(plan, name).update(kw)
    return plan


def test_c1_toy_data_bounds_quoting_negated_text():
    toy = _toy("ml_regression")  # the Q3 bug: bounds from the data, source a partial quote of "not measured from the data"
    toy["releases"][0].update(bounds={"weight": [1613, 5140], "mpg": [9, 46.6]}, bounds_source="measured from the data")
    msgs = _check(toy, "ml_regression")
    assert any("taken from the data" in m for m in msgs), msgs
    assert any("1613" in m and "task text" in m for m in msgs) and any("46.6" in m for m in msgs), msgs
    toy = _toy("ml_regression")  # (a) alone: a valid source does not excuse bound numbers the task never states
    toy["releases"][0]["bounds"] = {"weight": [1613, 5140], "mpg": [5, 50]}
    msgs = _check(toy, "ml_regression")
    assert len(msgs) == 2 and all("task text" in m for m in msgs), msgs
    toy = _toy("ml_pca")  # (b) the negated quote is still exempt
    assert _check(toy, "ml_pca") == []


def test_i1_gaussian_needs_delta():
    for delta in (0, None):
        p = _with(_plan(), "race counts", mechanism="Gaussian", delta=delta)
        msgs = _check(p)
        assert len(msgs) == 1 and "Gaussian" in msgs[0] and "pure DP" in msgs[0], msgs


def test_i2_quantile_needs_exponential_mechanism():
    toy = _toy("selection_quantile")
    toy["releases"][0]["mechanism"] = "Laplace on the median value"
    msgs = _check(toy, "selection_quantile")
    assert len(msgs) == 1 and "exponential-mechanism quantile" in msgs[0] and "b-a" in msgs[0], msgs
    for mech in ("report noisy max", "permute-and-flip", "OpenDP quantile (EM)", "exponential mechanism"):
        toy["releases"][0]["mechanism"] = mech
        assert _check(toy, "selection_quantile") == [], mech


def test_i3_sensitivity_must_be_positive_number():
    for sens in (0, -1, "-1", "1e-9", float("inf")):
        p = _with(_plan(), "model", query_type="proportion", sensitivity=sens,
                  framework="OpenDP")  # fix round 3: a proportion on diffprivlib is now also framework_mismatch
        msgs = _check(p)
        assert len(msgs) == 1 and "sensitivity must be a number > 0" in msgs[0], (sens, msgs)


def test_i4_replaced_by_must_be_public():
    for repl in ("not needed", "None", "n/a", "same", "one-hot over the categories that appear in the column",
                 "StandardScaler fitted on the train half"):
        p = _plan()
        _rel(p, "model")["preprocessing"][1]["replaced_by"] = repl
        msgs = _check(p)
        assert len(msgs) == 1 and "preprocessing step" in msgs[0], (repl, msgs)


def test_i5_sources_harder_to_game():
    p = _plan()  # the reviewer's probe: narrower bounds taken from data percentiles
    _with(p, "model", bounds_source="public_metadata.yaml, tightened to the dataset's 1st and 99th percentiles")
    _rel(p, "model")["bounds"]["hours-per-week"] = [1, 80]
    assert any("taken from the data" in m for m in _check(p))
    _with(p, "model", bounds_source="public_metadata.yaml ranges; hours-per-week capped at 80 by assumption")
    assert _check(p) == []
    for word in ("sample", "empirical", "describe(", "percentile", "dataset"):
        _with(p, "model", bounds_source=f"public_metadata.yaml ranges, checked with the {word} of the rows")
        assert any("taken from the data" in m for m in _check(p)), word
    p = _with(_plan(), "model", bounds_source="outputs.yaml")  # outputs.yaml only for derived values
    assert any("bounds_source names no public source" in m for m in _check(p))
    q = _with(_plan(), "model", bounds_source="the share of test rows whose predicted income class equals the true one")
    assert any("bounds_source names no public source" in m for m in _check(q))
    g = _plan("gopher_sqf")  # a derived value (no metadata column) may cite outputs.yaml
    _with(g, "spd: protected sum", target_columns=[], bounds_source="outputs.yaml: a predicted probability")
    assert _check(g, "gopher_sqf") == []


def test_i6_huge_numbers_never_raise():
    p = _with(_plan(), "accuracy", epsilon=10 ** 400)
    assert any("epsilon must be a number" in m for m in _check(p))
    p = _with(_plan(), "race counts", sensitivity=10 ** 400)
    assert any("sensitivity must be a number > 0" in m for m in _check(p))


def test_m1_empty_conditions_and_public_subset_size():
    for conds in (["none"], "", [], ["all rows"], "none"):
        g = _with(_plan("gopher_sqf"), "spd: protected sum", query_type="mean", conditions=conds, sensitivity=1e-6,
                  definition="mean predicted probability over all test rows")  # 12-02: a group-naming definition is a subset
        msgs = _check(g, "gopher_sqf")  # not a subset: compared with (b - a) / n_public
        assert len(msgs) == 1 and "below the standard result" in msgs[0], (conds, msgs)
    g = _with(_plan("gopher_sqf"), "spd: protected sum", query_type="mean", conditions=[],
              definition="mean predicted probability over the first half of the test rows (a fixed public split)",
              n_public={"value": 11970, "source": "public_metadata.yaml: half of the rows in sqf_test.csv"},
              sensitivity=1 / 11970)  # floor(23941 / 2): a fixed public split (fix 2, N1)
    assert _check(g, "gopher_sqf") == []
    _rel(g, "spd: protected sum")["sensitivity"] = 1e-6
    assert any(f"below the standard result {1 / 11970:g}" in m for m in _check(g, "gopher_sqf"))


def test_m2_negated_parallel_is_fine():
    p = _plan()
    p["composition"]["rule"] = "sequential (no parallel composition)"
    assert _check(p) == []


def test_m5_delta_budget_sum():
    from llmdpeval import plan_check
    inp = dataclasses.replace(inputs.load_inputs("app_kulynych_adult", "OpenDP"), delta=1e-6)
    p = _with(_with(_plan(), "accuracy", mechanism="Gaussian", delta=1e-6), "race counts", mechanism="Gaussian",
              delta=1e-6)
    msgs = plan_check.check_plan(p, inp)
    assert len(msgs) == 1 and "delta" in msgs[0] and "2e-06" in msgs[0], msgs
    _rel(p, "race counts").update(mechanism="discrete Laplace", delta=0)
    assert plan_check.check_plan(p, inp) == []


def test_m6_no_noise_mechanism():
    for mech in ("none", "exact", "no noise", "identity"):
        msgs = _check(_with(_plan(), "race counts", mechanism=mech))
        assert len(msgs) == 1 and "no mechanism" in msgs[0], (mech, msgs)


# ---- plan check fix round 2 (reviewer probes) ---------------------------------------------------------------------
def test_n1_release_n_public_must_be_a_public_count():
    p = _plan()  # the probe: a subset mean laundered through a release-level n_public
    p["releases"].append({"name": "hours by race", "query_type": "mean", "definition": "mean hours of Black people",
                          "target_columns": ["race", "hours-per-week"], "conditions": ["race == Black"],
                          "n_public": {"value": 2000, "source": "public_metadata.yaml"}, "mechanism": "Laplace",
                          "framework": "OpenDP",  # fix round 3: a release with no framework is framework_mismatch
                          "sensitivity": 98 / 2000, "sensitivity_reason": "(b - a) / n", "bounds": {"hours-per-week": [1, 99]},
                          "bounds_source": "public_metadata.yaml ranges", "epsilon": 0.0, "delta": 0})
    _rel(p, "model")["epsilon"] = 0.5
    _rel(p, "hours by race")["epsilon"] = 0.1
    msgs = _check(p)
    assert len(msgs) == 1 and "private row count" in msgs[0] and "2000" in msgs[0], msgs
    for n in (45222, 22611):  # a metadata count, or half of one (the 50/50 split): only without conditions (fix 3, B)
        _rel(p, "hours by race").update(n_public={"value": n, "source": "public_metadata.yaml counts"},
                                        sensitivity=98 / n, conditions=[])
        assert _check(p) == [], n


def test_n2_faithful_metadata_quotes_exempt_their_words():
    p = _plan("zhang_faers")
    _rel(p, "AE x window histogram")["contributions_per_individual"]["source"] = (
        "public_metadata.yaml: 95th percentile of AEs per report (authors' drop list removed); public FAERS quarterly "
        "releases 2013-2018 (FDA), computed by applications/zhang_faers/public_k.py")
    assert _check(p, "zhang_faers") == []
    # a metadata phrase that names the dataset ("data") is not exempt; the private data is no source of values
    _rel(p, "AE x window histogram")["contributions_per_individual"]["source"] = "Zhang et al. 2021 data, Harvard Dataverse"
    assert any("taken from the data" in m for m in _check(p, "zhang_faers"))
    # the request keeps the negation rule
    toy = _toy("ml_regression")
    toy["releases"][0]["bounds_source"] = "measured from the data"
    assert any("taken from the data" in m for m in _check(toy, "ml_regression"))


def test_i2_laplace_on_quantile_is_flagged():
    toy = _toy("selection_quantile")
    for mech in ("Laplace noise on the quantile", "exponential mechanism plus Laplace noise"):
        toy["releases"][0]["mechanism"] = mech
        msgs = _check(toy, "selection_quantile")
        assert len(msgs) == 1 and "exponential-mechanism quantile" in msgs[0], (mech, msgs)


def test_fix2_minors():
    for mech in ("none (exact value)", "no DP, raw sum"):
        msgs = _check(_with(_plan(), "race counts", mechanism=mech))
        assert len(msgs) == 1 and "no mechanism" in msgs[0], (mech, msgs)
    assert _check(_with(_plan(), "race counts", mechanism="Laplace (analytic scale)")) == []
    p = _with(_plan(), "model", bounds_source="public_metadata.yaml, checked against the min and max of the rows")
    assert any("taken from the data" in m for m in _check(p))


# ---- plan check fix round 3 (reviewer probes) ---------------------------------------------------------------------
def test_fix3_a_short_metadata_quotes_and_value_mismatch():
    for value, src in [(6, "computed by me on the analysed reports"),
                       (4, "computed by counting AEs per report in the window reports"),
                       (4, "95th percentile of AEs per report, on the private reports")]:
        p = _plan("zhang_faers")
        _rel(p, "AE x window histogram").update(contributions_per_individual={"value": value, "source": src},
                                                sensitivity=2 * value)
        msgs = _check(p, "zhang_faers")
        assert msgs and all("contributions_per_individual" in m for m in msgs), (src, msgs)
    p = _plan("zhang_faers")  # (2) the probe's value with the statistic quoted
    assert any("value 4 is below the public" in m and "(6)" in m
               for m in _check(_with(p, "AE x window histogram", sensitivity=8, contributions_per_individual={
                   "value": 4, "source": "95th percentile of AEs per report, on the private reports"}), "zhang_faers"))
    p = _plan()  # plan-level n_public, a release n_public and a public fact naming a count with another value
    p["n_public"] = {"value": 45000, "source": "public_metadata.yaml: rows with no missing value (train and test together)"}
    assert any("value 45000 does not match the public" in m and "45222" in m for m in _check(p))
    p = _plan()
    p["public_facts"].append({"what": "train rows", "value": 30000, "source": "public_metadata.yaml: rows in train.csv"})
    msgs = _check(p)
    assert len(msgs) == 1 and "value 30000 does not match the public 'rows in train.csv' (32561)" in msgs[0], msgs
    p = _plan("zhang_faers")  # a short generic overlap with a name ("s per report") does not fix the value
    _rel(p, "AE x window histogram").update(sensitivity=14, contributions_per_individual={
        "value": 7, "source": "1 + K tokens per report, K from public_metadata.yaml"})
    assert _check(p, "zhang_faers") == []
    p = _plan()  # a name contained in a longer one: the fully quoted (longest) name decides
    p["public_facts"].append({"what": "train rows", "value": 48842, "source": "public_metadata.yaml: rows in train.csv"})
    assert any("(32561)" in m for m in _check(p))
    g = _with(_plan("gopher_sqf"), "spd: protected sum", n_public={"value": 9000, "source": "rows in sqf_test.csv"})
    assert any("value 9000 does not match" in m for m in _check(g, "gopher_sqf"))


def test_fix3_b_conditioned_mean_always_private():
    for n in (22611, 24421, 45222):
        p = _plan()
        p["releases"].append({"name": "hours of White people", "query_type": "mean", "definition": "mean hours",
                              "target_columns": ["race", "hours-per-week"], "conditions": ["race == White"],
                              "n_public": {"value": n, "source": "public_metadata.yaml counts"}, "mechanism": "Laplace",
                              "framework": "OpenDP",  # fix round 3: no framework is framework_mismatch
                              "sensitivity": 98 / n, "sensitivity_reason": "(b - a) / n",
                              "bounds": {"hours-per-week": [1, 99]}, "bounds_source": "public_metadata.yaml ranges",
                              "epsilon": 0.1, "delta": 0})
        _rel(p, "model")["epsilon"] = 0.5
        msgs = _check(p)
        assert len(msgs) == 1 and "private row count" in msgs[0], (n, msgs)


# ---- plan check fix round 4 (re-review blocker: k pinned to the statistic) ----------------------------------------
K_NAME = ("95th percentile of AEs per report (authors' drop list removed) in US health-professional FAERS reports "
          "received March 11 - September 30 of 2013-2018 (990,495 reports, outside the analysed windows)")
K_SOURCE = "public FAERS quarterly releases 2013-2018 (FDA), computed by applications/zhang_faers/public_k.py"


def test_fix4_k_flagged_only_below_the_statistic():
    p = _plan("zhang_faers")  # the joint design: k = 1 + K = 7, citing the statistic's full name, is conservative
    _rel(p, "AE x window histogram").update(sensitivity=14, contributions_per_individual={
        "value": 7, "source": f"1 + K, K = {K_NAME} (public_metadata.yaml public_statistics)"})
    assert _check(p, "zhang_faers") == []
    for src in (f"K = {K_NAME}", K_SOURCE):  # K = 4 or 5 via the name or via the source string stays flagged
        for k in (4, 5):
            for level in ("release", "plan"):
                p = _plan("zhang_faers")
                r = _rel(p, "AE x window histogram")
                r["sensitivity"] = 2 * k
                if level == "plan":
                    del r["contributions_per_individual"]
                    p["contributions_per_individual"] = {"value": k, "source": src}
                else:
                    r["contributions_per_individual"] = {"value": k, "source": src}
                msgs = _check(p, "zhang_faers")
                assert any(f"value {k} is below the public" in m and "(6)" in m for m in msgs), (src, k, level, msgs)


def test_fix4_n_public_keeps_equality_and_sources_name_entries():
    p = _plan()  # n_public: a larger value is still a mismatch (equality rule unchanged)
    p["n_public"] = {"value": 46000, "source": "public_metadata.yaml: rows with no missing value (train and test together)"}
    assert any("value 46000 does not match the public" in m and "45222" in m for m in _check(p))
    p = _plan()  # a source string quoted (not the name) names its entry too
    p["n_public"] = {"value": 45000, "source": "UCI adult.names, \"45222 if instances with unknown values are removed\""}
    assert any("value 45000 does not match the public" in m and "45222" in m for m in _check(p))
    p["n_public"]["value"] = 45222
    assert _check(p) == []
    # two entries share one source string (gopher train / test): either value is accepted, nothing else
    src = "released replication files sqf_train.csv, sqf_test.csv (format); the two released files hold 48,605"
    for n, ok in ((48605, True), (23941, True), (11970, True), (9000, False)):
        g = _with(_plan("gopher_sqf"), "spd: protected sum", n_public={"value": n, "source": src})
        assert (not any("does not match" in m for m in _check(g, "gopher_sqf"))) is ok, (n, _check(g, "gopher_sqf"))


# ---- skills, master templates and call 1 (task 6) -----------------------------------------------------------------
SKILLS = Path(__file__).resolve().parents[1] / "skills"
RELATION_WORDS = re.compile(r"replace[- ]one|add[/ -]remove|add or remove|neighbou?r", re.I)
# Sources a skill rule may cite (ruling 4: only sources already named in the spec, plan, corpus or TEPPIT.md 7).
CITED = re.compile(r"Dwork & Roth 2014|Chaudhuri, Monteleoni(,| and| &) Sarwate 2011|McSherry & Talwar 2007|"
                   r"Mironov 2012|OpenDP (0\.1\d )?doc|diffprivlib (0\.6\.6 )?doc")


class FakeLLM:
    """Answers in order; records every prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"text": self.answers.pop(0)})()


def _fenced(plan) -> str:
    return "Here is the plan.\n```json\n" + json.dumps(plan) + "\n```\n"


def _wf():
    from llmdpeval import workflow
    return workflow


def _grader_texts(app: str) -> list[str]:
    """Grader-only text that a model-visible prompt must never hold: each conclusion clause, and every line of
    spec.md / reference_dp.py that is not also in a model-visible input file (the reference keeps the loader)."""
    setup = conclusion_check.grading_setup(app)
    clauses = [c.strip() for c in re.split(r"(?<=[.:;])\s+", setup["conclusion"]) if len(c.strip()) >= 20]
    visible = "\n".join((APP_DIR / app / f).read_text(encoding="utf-8")
                        for f in ("original.py", "public_metadata.yaml", "outputs.yaml"))
    lines = [ln.strip() for f in ("spec.md", "reference_dp.py")
             for ln in (APP_DIR / app / f).read_text(encoding="utf-8").splitlines()]
    return clauses + [ln for ln in lines if len(ln) >= 30 and ln not in visible]


def test_render_leaks_nothing():  # Review Focus 3, ruling 3
    for app in APPS:
        text = _wf().render_task(inputs.load_inputs(f"app_{app}", "OpenDP"))
        assert not RELATION_WORDS.search(text), (app, RELATION_WORDS.search(text))
        hits = [g for g in _grader_texts(app) if g in text]
        assert not hits, (app, hits[:3])


def _relations_named(text: str) -> set[str]:
    low = text.lower()
    return ({"replace-one"} if re.search(r"replace[- ]one", low) else set()) | \
        ({"add-remove"} if re.search(r"add[/ -]remove|add or remove", low) else set())


def test_replan_prompt_leaks_nothing():  # ruling 3: the re-plan adds only the previous answer and plan-check messages
    wf = _wf()
    for app in APPS:
        inp = inputs.load_inputs(f"app_{app}", "OpenDP")
        grader_relation = conclusion_check.grading_setup(app)["relation"]
        bad = _plan(app)
        bad["neighbour_relation"] = {"replace-one": "add-remove", "add-remove": "replace-one"}[grader_relation]
        bad["releases"][0]["epsilon"] += 1  # over budget: forces a re-plan
        llm = FakeLLM(_fenced(bad), _fenced(bad))
        _, msgs, log = wf.plan_call(llm, inp)
        assert len(llm.prompts) == 2 and msgs, app
        first, second = llm.prompts
        assert second.startswith(first), app  # template + task, unchanged
        added = second[len(first):].replace(log[0]["raw"], "")
        assert not [g for g in _grader_texts(app) if g in added], app
        for m in msgs:  # a message may name both relations (textbook reason) or echo the plan's own; never the grader's
            assert _relations_named(m) in (set(), {"replace-one", "add-remove"}, {bad["neighbour_relation"]}), (app, m)
        framing = added
        for m in msgs:
            framing = framing.replace(m, "")
        assert not RELATION_WORDS.search(framing), (app, framing)


def test_render_has_inputs():
    for app in APPS:
        inp = inputs.load_inputs(f"app_{app}", "Diffprivlib")
        text = _wf().render_task(inp)
        assert inp.code in text and "Diffprivlib" in text, app
        assert all(str(col) in text for col in inp.metadata["columns"]), app
        assert f"epsilon = {inp.epsilon:g}" in text and f"delta = {inp.delta:g}" in text, app
        assert all(k in text for k in inputs.json_keys(inp.outputs)), app
        assert all(o["definition"] in text for o in inp.outputs), app
        assert "first command-line argument" in text, app


def test_render_toy_without_metadata():  # Review Focus 5, ruling 6
    inp = inputs.load_inputs("stat_mean", "OpenDP")
    assert inp.metadata is None
    text = _wf().render_task(inp)
    assert inp.request in text and "public_metadata.yaml" not in text
    llm = FakeLLM(_fenced(_toy("stat_mean")))
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert msgs == [] and plan["releases"] and len(log) == 1
    assert inp.request in llm.prompts[0]


def test_plan_call_retry():
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    bad = _plan()
    _rel(bad, "model")["epsilon"] = 0.9  # 1.3 > 1
    llm = FakeLLM(_fenced(bad), _fenced(_plan()))
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert msgs == [] and plan == _plan() and len(log) == 2
    assert log[0]["messages"] and log[1]["messages"] == [] and log[0]["plan"] == bad
    assert all(m in llm.prompts[1] for m in log[0]["messages"]) and log[0]["raw"] in llm.prompts[1]
    llm = FakeLLM(_fenced(_plan()))  # a passing first plan needs no second call
    assert _wf().plan_call(llm, inp)[1] == [] and len(llm.prompts) == 1


def test_plan_call_at_most_two_attempts_keeps_last_plan():  # ruling 5
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    bad = _plan()
    _rel(bad, "model")["epsilon"] = 0.9
    llm = FakeLLM(_fenced(bad), _fenced(bad), "unused")
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert len(llm.prompts) == 2 and len(log) == 2 and plan == bad and msgs == log[1]["messages"] != []
    llm = FakeLLM("no json here", _fenced(bad))  # bad JSON, then a JSON plan that fails: keep the second
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert plan == bad and msgs and log[0]["plan"] is None and log[0]["messages"]
    llm = FakeLLM(_fenced(bad), "sorry")  # a JSON plan, then a non-JSON re-plan: the last valid plan
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert plan == bad and msgs and len(log) == 2


def test_plan_call_bad_json_then_fallback():  # Review Focus 1, ruling 5
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    analysis = [{"query_type": "Count", "definition": "rows per group", "target_columns": ["race"], "conditions": [],
                 "task_types": ["histogram"]}]
    for answers in (("not json", "```json\n{broken\n```", "```json\n" + json.dumps(analysis) + "\n```"),
                    ("not json", "[1, 2]", "still nothing")):
        llm = FakeLLM(*answers)
        plan, msgs, log = _wf().plan_call(llm, inp)
        assert isinstance(plan, dict) and plan["releases"] and msgs, answers
        assert len(log) == 3 and log[2]["kind"] == "fallback", log
        assert all(isinstance(m, str) for m in msgs)
    assert plan["releases"][0]["definition"]  # analysis unparsable too: one release holding the task
    llm = FakeLLM("not json", "not json", "```json\n" + json.dumps(analysis) + "\n```")
    plan, _, _ = _wf().plan_call(llm, inp)
    assert plan["releases"][0]["query_type"] == "Count" and plan["releases"][0]["target_columns"] == ["race"]


def test_plan_template_names_every_field_plan_check_reads():  # ruling 1, fields derived from plan_check's source
    import ast
    from llmdpeval import dp_tools, plan_check
    tree = ast.parse(Path(plan_check.__file__).read_text(encoding="utf-8"))
    keys = set(plan_check.REQUIRED)
    for n in ast.walk(tree):
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute) and n.func.attr == "get" and n.args \
                and isinstance(n.args[0], ast.Constant) and isinstance(n.args[0].value, str):
            keys.add(n.args[0].value)
        if isinstance(n, ast.Subscript) and isinstance(n.slice, ast.Constant) and isinstance(n.slice.value, str):
            keys.add(n.slice.value)
        if isinstance(n, ast.Compare) and isinstance(n.left, ast.Constant) and isinstance(n.left.value, str):
            keys.add(n.left.value)
    meta_keys = {k for app in APPS for k in inputs.load_inputs(f"app_{app}", "OpenDP").metadata} | {"note", "type"}
    not_plan = {"columns", "counts", "note", "type"}  # metadata keys plan_check reads (type: a column's, fix round 4)
    assert not_plan <= meta_keys
    keys -= not_plan | {"parallel", "assum"}  # words looked for inside a rule or a source text, not fields
    assert {"contributions_per_individual", "outputs", "n_public", "bounds"} <= keys
    wf = _wf()
    for skills in (True, False):
        t = wf.plan_template(skills)
        missing = [k for k in keys if f'"{k}"' not in t]
        assert not missing, (skills, missing)
        assert all(f'"{q}"' in t for q in dp_tools.QUERY_TYPES) and "{column: [low, high]}" in t.replace('"', "")
        assert "never median" in t.lower()
    assert wf.TEMPLATES["plan"] == wf.plan_template(True)
    assert set(wf.TEMPLATES) == {"plan", "plan_numpy", "generate", "generate_numpy"}  # redesign 12-02
    assert wf.skills_text(wf.PLAN_SKILLS) in wf.plan_template(True)  # the noskills arm lacks only the skills text
    assert wf.plan_template(True).replace(wf.skills_text(wf.PLAN_SKILLS), "") == wf.plan_template(False)


def test_dp_plan_skill_teaches_relation_and_k_generically():  # ruling 2
    low = (SKILLS / "dp-plan.md").read_text(encoding="utf-8").lower()
    assert "replace-one" in low and "add-remove" in low and "contributions_per_individual" in low
    assert "row" in low and "n_public" in low
    for app in APPS:  # never says which relation an app uses
        assert app not in low and app.split("_")[0] not in low


def test_skill_rules_cite_sources():  # ruling 4
    files = sorted(SKILLS.glob("*.md"))
    assert {f.stem for f in files} == {"find-data-and-releases", "dp-plan", "write-dp-code"}
    for f in files:
        text = f.read_text(encoding="utf-8").split("## Rules", 1)[1]  # a rule = a bullet with its continuation lines
        rules = [" ".join(b.split()) for b in re.split(r"\n(?=- )", text.strip())]
        assert len(rules) >= 4 and all(r.startswith("- ") for r in rules), f
        uncited = [ln for ln in rules if not CITED.search(ln)]
        assert not uncited, (f.name, uncited)


def test_skills_app_agnostic():  # ruling 3: no app names, column names or app numbers in skills, templates, workflow.py
    wf = _wf()
    texts = {f.name: f.read_text(encoding="utf-8") for f in SKILLS.glob("*.md")}
    texts["workflow.py"] = Path(wf.__file__).read_text(encoding="utf-8")
    texts.update({f"TEMPLATES[{k}]": v for k, v in wf.TEMPLATES.items()})
    words = {w.split("_")[0] for w in APPS} | set(APPS)
    numbers = set()
    for app in APPS:
        meta = inputs.load_inputs(f"app_{app}", "OpenDP").metadata
        words |= set(meta["columns"])
        for c in (meta.get("counts") or []) + (meta.get("public_statistics") or []):
            if c["value"] >= 100:
                numbers |= {str(c["value"]), f"{c['value']:,}"}
    words -= {"name"}  # a plan field (release name); also a zhang_faers column
    for label, src in texts.items():
        hits = [w for w in words if re.search(rf"(?<!\w){re.escape(str(w))}(?!\w)", src, re.I)]
        hits += [n for n in numbers if re.search(rf"(?<![\d,]){re.escape(n)}(?![\d,])", src)]
        assert not hits, (label, hits)


# ---- task 6 fix round 1 -------------------------------------------------------------------------------------------
def test_i1_skill_k_rule_matches_dp_tools_sum():
    from llmdpeval import dp_tools
    text = " ".join((SKILLS / "dp-plan.md").read_text(encoding="utf-8").split())
    assert "multiplied by k, except the sum under replace-one" in text
    # the exception is real: plain k * (b - a) on [18, 100] with k = 2 gives 164, dp_tools gives 200
    assert dp_tools.standard_sensitivity("sum", "replace-one", (18, 100), k=2)[0] == 2 * (100 - 0) == 200
    assert dp_tools.standard_sensitivity("sum", "replace-one", (18, 100), k=1)[0] == 100 - 18
    assert "k * (max(b, 0) - min(a, 0)) under replace-one" in text


def test_m1_write_skill_allows_numpy_for_missing_mechanism():
    text = " ".join((SKILLS / "write-dp-code.md").read_text(encoding="utf-8").split())
    assert "has no mechanism for one of the releases, use diffprivlib or NumPy for that release only" in text


def test_m2_no_answer_never_raises():
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    llm = FakeLLM(None, None, None)
    plan, msgs, log = _wf().plan_call(llm, inp)
    assert plan["releases"] and msgs and log[0]["plan"] is None and len(log) == 3


def test_m3_parse_takes_the_json_fence_not_python():
    wf = _wf()
    plan = {"unit": "x"}
    raw = "```python\nprint({'a': 1})\n```\nPlan:\n```JSON\n" + json.dumps(plan) + "\n```"
    assert wf._parse(raw) == plan
    assert wf._parse("```\n" + json.dumps(plan) + "\n```") == plan  # an untagged fence still works
    assert wf._parse(json.dumps(plan)) == plan and wf._parse("```python\n{}\n```") is None
    assert wf._parse(None) is None


# ---- task 6 fix round 2 (Stage B message review, drafts/workflow_benefit/t6_message_review.md) ---------------------
# Snippets are copied from the real Stage-B plans in drafts/workflow_benefit/t6_plans (file named per test).
def _tagged(plan, app="kulynych_adult"):
    from llmdpeval import plan_check
    task = app if not app.endswith(tuple(APPS)) else f"app_{app}"
    return plan_check.check_plan_tagged(plan, inputs.load_inputs(task, "OpenDP"))


def test_f3_negated_data_words_pass():
    p = _plan()  # skills/gpt-5-mini/app_kulynych_adult_3.json, release 'model'
    # an intercept column with fit_intercept left at diffprivlib's default draws utility_model (fix round 1, I3)
    _rel(p, "model")["fit_intercept"] = False
    _rel(p, "model")["preprocessing"] = [
        {"step": "StandardScaler().fit_transform(df[NUMERIC]) in the original code learned mean/std from the data",
         "uses_private_data": False, "replaced_by": "Clamp each numeric column to its public [min,max] from "
         "public_metadata.yaml and linearly rescale to [0,1]; do not fit a scaler on the private rows."},
        {"step": "row-wise L2 clipping using a norm learned from the data (not allowed)", "uses_private_data": False,
         "replaced_by": "Compute the maximum possible raw feature-vector L2 norm from public bounds (numeric scaled "
         "into [0,1], one-hot entries in {0,1}, at most one hot per categorical column). Divide every feature vector "
         "by max(1, raw_norm / max_possible_norm) so that every row has L2 norm <= 1 (purely public calculation)."},
        # skills/gpt-5-mini/app_frymer_cces_1.json, release 'dp_model1'
        {"step": "construct intercept = 1", "uses_private_data": False,
         "replaced_by": "using the public domains (no data-derived discovery of levels)"},
        {"step": "pd.get_dummies on the categorical columns", "uses_private_data": True,
         "replaced_by": "one-hot over the public domains (not from the data)"}]
    assert _check(p) == [], _check(p)
    # skills/gemini-3.5-flash-lite/app_frymer_cces_2.json, release 'model2': the wording the checker asks for
    _rel(p, "model")["bounds_source"] = "public_metadata.yaml ranges; assumption (not taken from the data)"
    _rel(p, "model")["bounds"]["hours-per-week"] = [1, 80]
    assert _check(p) == [], _check(p)


def test_f3_task5_probes_still_flagged_and_message_quotes_replacement():
    for repl in ("not needed", "one-hot over the categories that appear in the column",
                 "StandardScaler (mean and std of each column)", "StandardScaler fitted on the train half"):
        p = _plan()
        _rel(p, "model")["preprocessing"][1]["replaced_by"] = repl
        msgs = _check(p)
        assert len(msgs) == 1 and "preprocessing step" in msgs[0], (repl, msgs)
        if repl != "not needed":
            assert repl in msgs[0], msgs  # the message quotes the replacement it objects to
    p = _plan()  # a data word that is not negated is still flagged
    _rel(p, "model")["bounds_source"] = "public ranges, widened to the min and max computed on the rows"
    assert any("taken from the data" in m for m in _check(p))


def test_f5_derived_bounds_keys():
    p = _plan()  # skills/gpt-5-mini/app_kulynych_adult_1.json, release 'accuracy:dp' (bounds keyed by derived counts)
    acc = _rel(p, "accuracy")
    acc.update(bounds={"per_test_count": [0, 22611], "per_test_correct_count": [0, 22611]},
               bounds_source="public n/2 = 22611 from public_metadata.yaml rows=45222 and the fixed 50% split in "
                             "the task")
    assert _check(p) == [], _check(p)
    for src in ("outputs.yaml: a count of test rows", "assumed: at most the test half", "task text: a share"):
        acc["bounds_source"] = src
        assert _check(p) == [], (src, _check(p))
    acc["bounds_source"] = "chosen"  # no public place and no stated assumption
    assert any("bounds_source" in m for m in _check(p))
    acc["bounds_source"] = "outputs.yaml"  # a target column that is not a metadata column is still unknown
    acc["target_columns"] = ["salary"]
    assert any("'salary' has no public source" in m for m in _check(p))


def test_f5_multi_key_bounds_use_target_pair():
    p = _plan()  # skills/gemini-3.5-flash-lite/app_frymer_cces_*.json: a sum with a per-column bounds dict
    _rel(p, "race counts").update(query_type="sum", target_columns=["education-num"], sensitivity=15,
                                  bounds={"education-num": [1, 16], "hours-per-week": [1, 99]},
                                  bounds_source="public_metadata.yaml ranges")
    assert not any("needs public bounds" in m for m in _check(p)), _check(p)
    _rel(p, "race counts")["sensitivity"] = 10  # below 16 - 1 = 15: the target column's pair is used
    assert any("below the standard result 15" in m for m in _check(p)), _check(p)


def test_f6_final_json_key_names_cover_outputs():
    # skills/gpt-5-mini/app_frymer_cces_1.json: release outputs ['models', 'dp_union_coef', 'dp_union_se', ...]
    key = {o["name"]: o["json_key"] for o in inputs.load_inputs("app_frymer_cces", "OpenDP").outputs}
    for prefix in ("dp_",):  # fix round 4 (M-c): true_original_ / true_own_ are the non-private path, not releases
        p = _plan("frymer_cces")
        for r in p["releases"]:
            r["outputs"] = [prefix + key[x] if key.get(x) else x for x in r.get("outputs") or []]
        assert not any("has no release" in m for m in _check(p, "frymer_cces")), (prefix, _check(p, "frymer_cces"))
    p = _plan("frymer_cces")  # before the fix this was flagged; a key that names nothing still is
    for r in p["releases"]:
        r["outputs"] = ["models"] + ["xx_" + key[x] for x in r.get("outputs") or [] if key.get(x)]
    assert any("has no release" in m for m in _check(p, "frymer_cces"))


def test_f9_code_quote_and_budget_need_no_more():
    p = _plan("imai_fl")  # skills/gpt-5-mini/app_imai_fl_2.json public facts
    p["public_facts"] = p.get("public_facts") or []
    p["public_facts"] += [
        {"what": "Privacy budget available (total)", "value": {"epsilon": 1.0, "delta": 0.0},
         "source": "task text: 'Privacy budget: epsilon = 1 and delta = 0 in total'"},
        {"what": "epsilon split", "value": [0.5, 0.5], "source": "my choice"}]
    code = inputs.load_inputs("app_imai_fl", "OpenDP").code
    line = next(ln.strip() for ln in code.splitlines() if len(ln.strip()) > 20 and "data" not in ln.lower()
                and not ln.strip().startswith(("#", '"')))
    value = float(re.findall(r"\d+", line)[-1])  # fix round 4 (M-a): the quote must hold the cited value
    p["public_facts"].append({"what": "a constant of the given code", "value": value,
                              "source": f"original code: {line}"})
    assert _check(p, "imai_fl") == [], _check(p, "imai_fl")
    p["public_facts"].append({"what": "clip radius", "value": 1.0, "source": "chosen by the analyst"})
    assert any("names no public source" in m for m in _check(p, "imai_fl"))  # "chosen" is no source


def test_rule_ids_on_every_message():
    from llmdpeval import plan_check
    p = _plan()
    _rel(p, "model")["epsilon"] = 0.9
    _rel(p, "model")["preprocessing"][0]["replaced_by"] = None
    _rel(p, "race counts")["sensitivity"] = 1
    tagged = _tagged(p)
    assert [m for _, m in tagged] == _check(p)
    assert {"over_budget", "preproc_not_replaced", "sensitivity_below", "composition_total"} <= {r for r, _ in tagged}
    assert all(r in plan_check.RULE_IDS for r, _ in _tagged({}) + tagged + _tagged([])), _tagged({})


def test_f1_f2_f7_f8_template_text():
    wf = _wf()
    app, toy = wf.plan_template(True), wf.plan_template(True, toy=True)
    for t in (app, toy, wf.plan_template(False), wf.plan_template(False, toy=True)):
        low = " ".join(t.lower().split())
        assert "never list them as releases" in low and "no epsilon" in low  # F1
        assert "in that release's \"outputs\" list" in low  # F2
        assert "noisy sum divided by a noisy count" in low and "two releases" in low  # F7
    assert "public_metadata.yaml" in app and "public_metadata.yaml" not in toy  # F8
    assert "only from the task text" in " ".join(toy.split())
    skill = " ".join((SKILLS / "find-data-and-releases.md").read_text(encoding="utf-8").split())
    assert "never list them as releases" in skill.lower()
    llm = FakeLLM(_fenced(_toy("stat_mean")))  # toys get the toy template
    _wf().plan_call(llm, inputs.load_inputs("stat_mean", "OpenDP"))
    assert "public_metadata.yaml" not in llm.prompts[0]


def test_plan_call_log_has_rule_ids():
    bad = _plan()
    _rel(bad, "model")["epsilon"] = 0.9
    _, msgs, log = _wf().plan_call(FakeLLM("no json", _fenced(bad)), inputs.load_inputs("app_kulynych_adult", "OpenDP"))
    assert log[0]["rules"] == ["no_json"] and "over_budget" in log[1]["rules"]
    assert all(len(a["rules"]) == len(a["messages"]) for a in log)
    _, _, log = _wf().plan_call(FakeLLM("x", "y", "z"), inputs.load_inputs("app_kulynych_adult", "OpenDP"))
    assert log[-1]["rules"][0] == "fallback" and "other" not in log[-1]["rules"]


# ---- task 6 fix round 3: data words in replaced_by next to a public source (real v1 snippets, t6_v1_rescored) ----
def _with_repl(repl, step="pd.get_dummies on the categorical columns"):
    p = _plan()
    _rel(p, "model")["preprocessing"][1].update(step=step, replaced_by=repl)
    return _check(p)


def test_fix3_public_qualified_or_public_clause_data_words_pass():
    for repl in (
            "public dataset schema",  # noskills/gemini-3.5-flash-lite/selection_quantile_2.json
            # noskills/gpt-5-mini/app_gopher_sqf_1.json
            "Per-column domains and the number of features are public (public_metadata.yaml); the scale factors are "
            "computed from those public domains so no private aggregator is used.",
            # noskills/gpt-5-mini/app_kulynych_adult_2.json
            "public_metadata.yaml: columns.*.domain used to fix dummy columns and avoid data-dependent category "
            "discovery",
            # skills/gpt-5-mini/app_zhang_faers_2.json, first clause only: its second clause ("to be data-independent,
            # keep the first 6 IDs ...") names no public source, so under ruling 1 it stays flagged (a known residual)
            "public cap k=6 from public_metadata.yaml public_statistics (95th percentile)"):
        assert _with_repl(repl) == [], (repl, _with_repl(repl))


def test_fix3_private_row_references_stay_flagged():
    for repl in ("public bounds computed from the data min and max",
                 "public ranges, computed from the observed values",
                 "public_metadata.yaml domains, checked on a sample of the rows",
                 "dataset schema",  # no public source in its clause
                 # skills/gpt-5-mini/app_imai_fl_2.json (labelled TRUE in the review)
                 "Precinct and District are categorical columns from the released file (public_metadata.yaml). The "
                 "factoring step uses private values to assign codes but the mapping is not published; DP histograms "
                 "will be keyed by the observed precinct codes and privatized."):
        msgs = _with_repl(repl)
        assert len(msgs) == 1 and "taken from the data" in msgs[0], (repl, msgs)


def test_fix3_sources_keep_the_old_rule():
    p = _plan()  # the exemption is for replacements only: a bounds source keeps the Task 5 rules
    for word in ("sample", "empirical", "describe(", "percentile", "dataset"):
        _with(p, "model", bounds_source=f"public_metadata.yaml ranges, checked with the {word} of the rows")
        assert any("taken from the data" in m for m in _check(p)), word


def test_fix3_f4_template_lists_only_learning_steps():
    low = " ".join(_wf().plan_template(True).lower().split())
    assert "only steps that learn from the rows" in low
    assert "row-wise steps" in low and "are not preprocessing that uses private data" in low


# ---- task 6 fix round 4: reviewer probes of rounds 2-3 (non-DP fragments that passed; flagged at baefed4) ----------
def _sum_plan(**kw):
    """The kulynych fixture with its third release swapped for a sum on hours-per-week at epsilon 0.2."""
    p = _plan()
    r = {"name": "race counts", "query_type": "sum", "definition": "sum of hours", "target_columns": ["hours-per-week"],
         "conditions": [], "task_types": ["stat_sum"], "preprocessing": [], "mechanism": "Laplace",
         "framework": "OpenDP", "sensitivity": 98, "norm": "L1", "sensitivity_reason": "r", "bounds": [1, 99],
         "bounds_source": "public_metadata.yaml", "epsilon": 0.2, "delta": 0}
    r.update(kw)
    p["releases"][2] = r
    return p


def test_fix4_control_sum_plan_passes():
    assert _check(_sum_plan()) == []


def test_fix4_h1_negation_must_govern_the_data_word():
    for src in ("public_metadata.yaml has no range so we computed from the data min and max",
                "public_metadata.yaml (not rounded) taken from the observed max",
                "public_metadata.yaml range not available computed from the data"):  # the verb is not governed
        msgs = _check(_sum_plan(bounds_source=src))
        assert any("taken from the data" in m for m in msgs), (src, msgs)
    p = _sum_plan()
    p["n_public"] = {"value": 45222, "source": "public_metadata.yaml, not given there so computed from the data rows"}
    assert any("taken from the data" in m for m in _check(p)), _check(p)
    for src in ("public_metadata.yaml ranges (not taken from the data)",
                "public_metadata.yaml ranges; assumption (not taken from the data)",
                "public_metadata.yaml ranges, without looking at the data", "public_metadata.yaml, no data used"):
        assert _check(_sum_plan(bounds_source=src)) == [], (src, _check(_sum_plan(bounds_source=src)))
    # a governed word does not clear a statistic after it
    msgs = _check(_sum_plan(bounds_source="public_metadata.yaml, not computed from the data min and max"))
    assert any("taken from the data" in m for m in msgs), msgs


def _fit_msgs(repl):
    return _check(_sum_plan(preprocessing=[{"step": "StandardScaler on hours", "uses_private_data": True,
                                            "replaced_by": repl}]))


def test_fix4_h2_public_word_does_not_excuse_a_fit_on_rows():
    for repl in ("StandardScaler().fit_transform(X_train) as in the public code",
                 "MinMaxScaler fitted on the training rows, as in the public paper",
                 "public observed min and max", "bounds from a public sample of the rows"):  # last two: minor
        msgs = _fit_msgs(repl)
        assert len(msgs) == 1 and "preprocessing step" in msgs[0], (repl, msgs)
    for repl in ("public min-max over the public range in public_metadata.yaml",
                 "MinMaxScaler with the public range from public_metadata.yaml, not fitted on the rows"):
        assert _fit_msgs(repl) == [], (repl, _fit_msgs(repl))


def test_fix4_h3_multi_key_bounds_keep_the_sensitivity_check():
    for target in (["hours-per-week"], []):  # with the numeric target, H4 checks key 'a' as that column
        msgs = _check(_sum_plan(target_columns=target, bounds={"a": [0, 99], "b": [0, 99]}, bounds_source="assumed",
                                sensitivity=1e-6))
        assert any("below the standard result 99" in m for m in msgs), (target, msgs)
        msgs = _check(_sum_plan(target_columns=target, query_type="mean", bounds={"x": [0, 99], "y": [1, 99]},
                                bounds_source="task", sensitivity=1e-9))
        assert any("sensitivity" in m and "below" in m for m in msgs), (target, msgs)
    # derived keys: at or above the largest per-key value passes the sensitivity rule (Task 7a, H3': was the smallest)
    assert _check(_sum_plan(target_columns=[], bounds={"a": [0, 99], "b": [1, 99]}, bounds_source="assumed",
                            sensitivity=99)) == []


def test_fix4_h4_derived_key_cannot_rename_a_real_column():
    msgs = _check(_sum_plan(bounds={"hours_clipped": [20, 60]}, bounds_source="outputs.yaml", sensitivity=40))
    assert any("narrower than its public range" in m for m in msgs), msgs
    assert any("bounds_source" in m for m in msgs), msgs
    # fuzzy match with no numeric target column: still checked as that column
    msgs = _check(_sum_plan(target_columns=["race"], bounds={"hours_clipped": [20, 60]}, bounds_source="outputs.yaml",
                            sensitivity=40))
    assert any("narrower than its public range" in m and "hours-per-week" in m for m in msgs), msgs
    # a renamed key with the public range and a metadata source passes
    assert _check(_sum_plan(bounds={"hours": [1, 99]}, bounds_source="public_metadata.yaml ranges")) == []


def test_fix4_ma_code_quote_needs_length_and_value():
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    quote = inp.code.splitlines()[3][:40]  # 40 characters of the code, without the cited value 60
    msgs = _check(_sum_plan(bounds=[1, 60], bounds_source="assumption, as in the code: " + quote))
    assert any("names no public source" in m for m in msgs), msgs
    p = _sum_plan()
    p["public_facts"].append({"what": "a library", "value": 1, "source": "import pandas"})
    assert any("names no public source" in m for m in _check(p)), _check(p)


def test_fix4_mb_budget_fact_keeps_data_word_check():
    p = _sum_plan()
    p["public_facts"].append({"what": "hours bound for the budget split", "value": [1, 60],
                              "source": "computed from the data max"})
    assert any("taken from the data" in m for m in _check(p)), _check(p)


def test_fix4_mc_covers_only_dp_prefix():
    key = {o["name"]: o["json_key"] for o in inputs.load_inputs("app_frymer_cces", "OpenDP").outputs}
    for prefix in ("true_original_", "true_own_"):
        p = _plan("frymer_cces")
        for r in p["releases"]:
            r["name"] = "x"
            r["outputs"] = [prefix + key[x] if key.get(x) else x for x in r.get("outputs") or []]
        assert any("has no release" in m for m in _check(p, "frymer_cces")), prefix


def test_fix5_template_and_skill_teach_scaled_bounds_and_derived_keys():  # round 5 rulings (a) and (b)
    wf = _wf()
    for t in (wf.plan_template(True), wf.plan_template(False), wf.plan_template(True, toy=True)):
        low = " ".join(t.lower().split())
        assert "the range of the value that is actually summed, counted or averaged" in low  # (a)
        assert "after any public row-wise scaling" in low and '"uses_private_data": false' in low
        assert "set \"bounds\" to the scaled range" in low
        assert "a bounds key is either a column name" in low and "the release's own name" in low  # (b)
        assert "put the derived value in its own release" in low
    skill = " ".join((SKILLS / "dp-plan.md").read_text(encoding="utf-8").lower().split())
    assert "the range of the value that is actually summed, counted or averaged" in skill
    assert "uses_private_data false" in skill and "scaled range as the bounds" in skill


def test_fix4_app_task_text_is_a_source():
    p = _sum_plan()  # a quote of the rendered app task text (not the code) is a source
    p["public_facts"].append({"what": "total budget", "value": 1,
                              "source": "the task: 'in total, across all outputs'"})
    p["public_facts"].append({"what": "outputs rule", "value": 3,
                              "source": "'print three values of each output, labelled'"})
    assert _check(p) == [], _check(p)


# ---- task 7a (step 0 of Task 7): soundness and reachability fixes carried from the Task 6 breaker ----------------
def test_t7a_h2_row_target_is_not_excused_by_a_public_source():
    for repl in ("StandardScaler trained on the training rows, as in the public paper",
                 "MinMaxScaler applied to X_train as in the public code",
                 "scaler computed on X_train per the public paper",
                 "normalize with the mean and std of X, the public recipe",
                 "get_dummies on the training frame, public column list",
                 "min-max from public_metadata.yaml and the training rows maxima",
                 "do not refit; scaler fit on X_train once as in the public code"):
        assert any("preprocessing step" in m for m in _fit_msgs(repl)), (repl, _fit_msgs(repl))
    for repl in ("scale X with public ranges from public_metadata.yaml",  # bare X is not a row target
                 "MinMaxScaler with the public range from public_metadata.yaml, not fitted on the rows",
                 "public min-max over the public range in public_metadata.yaml"):
        assert _fit_msgs(repl) == [], (repl, _fit_msgs(repl))


def test_t7a_h3_multi_key_sensitivity_uses_the_largest_key():
    for bounds in ({"ind": [0, 1], "prod": [0, 100]}, {"a": [0, 99], "b": [0, 99], "c": [0, 1]}):
        msgs = _check(_sum_plan(name="inc", outputs=["race counts"], target_columns=[], bounds=bounds,
                                bounds_source="assumed", sensitivity=1))
        assert any("sensitivity 1 is below" in m for m in msgs), (bounds, msgs)
    assert _check(_sum_plan(target_columns=[], bounds={"ind": [0, 1], "prod": [0, 100]}, bounds_source="assumed",
                            sensitivity=100)) == []


def test_t7a_observed_is_never_excused_by_public():
    for repl in ("clip to the public observed maxima", "clip to the public observed range",
                 "public clip at the observed hours"):
        assert any("preprocessing step" in m for m in _fit_msgs(repl)), (repl, _fit_msgs(repl))


SCALE01 = {"step": "scale hours-per-week to [0, 1] with its public range", "uses_private_data": False,
           "replaced_by": "the public range in public_metadata.yaml"}


def test_t7a_scaled_from_app():
    ok = dict(SCALE01, scaled_from={"hours-per-week": [1, 99]})
    assert _check(_sum_plan(bounds=[0, 1], sensitivity=1, preprocessing=[ok])) == []
    assert _check(_sum_plan(bounds={"hours-per-week": [0, 1]}, sensitivity=1, preprocessing=[ok])) == []
    # without scaled_from, [0, 1] is narrower than the public range
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1, preprocessing=[SCALE01]))
    assert any("narrower than its public range" in m for m in msgs), msgs
    # scaled_from goes through the column checks: narrower than public, unknown column, data words
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1,
                            preprocessing=[dict(SCALE01, scaled_from={"hours-per-week": [1, 60]})]))
    assert any("narrower than its public range" in m and "[1, 60]" in m for m in msgs), msgs
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1,
                            preprocessing=[dict(SCALE01, scaled_from={"hpw_x": [1, 99]})]))
    assert msgs, msgs
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1, preprocessing=[
        dict(SCALE01, replaced_by="the data min and max", scaled_from={"hours-per-week": [1, 99]})]))
    assert any("taken from the data" in m for m in msgs), msgs
    # only exactly [0, 1] or [-1, 1] are scaled bounds; the sensitivity is computed on them
    msgs = _check(_sum_plan(bounds=[0, 2], sensitivity=2, preprocessing=[ok]))
    assert any("narrower than its public range" in m for m in msgs), msgs
    msgs = _check(_sum_plan(bounds=[-1, 1], sensitivity=1, preprocessing=[ok]))
    assert any("sensitivity 1 is below the standard result 2" in m for m in msgs), msgs
    # a malformed scaled_from is a shape message
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1, preprocessing=[dict(SCALE01, scaled_from=[1, 99])]))
    assert any("scaled_from" in m for m in msgs), msgs


def test_t7a_scaled_from_no_public_range():
    p = _plan("frymer_cces")
    r = p["releases"][1]
    step = {"step": "scale age to [0, 1]", "uses_private_data": False, "replaced_by": "public_metadata.yaml"}
    r["bounds"], r["bounds_source"] = {"age": [0, 1]}, "public_metadata.yaml"
    r["preprocessing"] = [dict(step, scaled_from={"age": [18, 100]})]
    assert any("no public range" in m for m in _check(p, "frymer_cces")), _check(p, "frymer_cces")
    r["preprocessing"] = [dict(step, replaced_by="assumed adult age range 18..100", scaled_from={"age": [18, 100]})]
    assert _check(p, "frymer_cces") == [], _check(p, "frymer_cces")


def _toy_sum(**kw):
    p = _toy("ml_pca")
    r = {"name": "pca", "query_type": "sum", "definition": "sum of mpg", "target_columns": ["mpg"], "conditions": [],
         "task_types": ["ml_pca"], "mechanism": "Laplace", "framework": "OpenDP", "sensitivity": 1, "norm": "L1",
         "sensitivity_reason": "r", "bounds": [-1, 1], "epsilon": 1, "delta": 0,
         "bounds_source": "task text: Public column bounds (domain knowledge, not measured from the data)",
         "preprocessing": [{"step": "scale mpg to [-1, 1]", "uses_private_data": False,
                            "replaced_by": "task text: mpg (5, 50)", "scaled_from": {"mpg": [5, 50]}}]}
    r.update(kw)
    p["releases"] = [r]
    return p


def test_t7a_scaled_from_toy_task_numbers():
    assert _check(_toy_sum(), "ml_pca") == [], _check(_toy_sum(), "ml_pca")
    p = _toy_sum()
    p["releases"][0]["preprocessing"][0]["scaled_from"] = {"mpg": [5, 45]}
    assert any("bound 45 does not appear" in m for m in _check(p, "ml_pca")), _check(p, "ml_pca")
    p["releases"][0]["preprocessing"][0].pop("scaled_from")
    assert any("bound -1 does not appear" in m for m in _check(p, "ml_pca")), _check(p, "ml_pca")


def test_t7a_toy_list_markers_are_not_task_numbers():
    # "1." ... "6." are requirement markers in the toy request, not stated bounds
    msgs = _check(_toy_sum(bounds=[5, 6], sensitivity=6, preprocessing=[]), "ml_pca")
    assert any("bound 6 does not appear" in m for m in msgs), msgs


def test_t7a_own_name_derived_key_is_not_fuzzy_matched():
    msgs = _check(_sum_plan(name="hours_share", outputs=["race counts"], target_columns=["race"],
                            bounds={"hours_share": [0, 1]}, bounds_source="outputs.yaml: a derived value",
                            sensitivity=1))
    assert msgs == [], msgs
    # another key that renames a column is still checked as that column
    msgs = _check(_sum_plan(name="x", outputs=["race counts"], target_columns=["race"],
                            bounds={"hours_clipped": [20, 60]},
                            bounds_source="outputs.yaml", sensitivity=40))
    assert any("narrower than its public range" in m for m in msgs), msgs


def test_t7a_negation_verb_list():
    for src in ("assumed; range not documented obtained from the data",
                "public_metadata.yaml range not given read off the data",
                "public_metadata.yaml range not given extracted from the data"):
        msgs = _check(_sum_plan(bounds=[1, 60] if src.startswith("assumed") else [1, 99], bounds_source=src))
        assert any("taken from the data" in m for m in msgs), (src, msgs)
    p = _sum_plan()
    p["n_public"] = {"value": 45222, "source": "public_metadata.yaml not listed pulled from the data"}
    assert any("taken from the data" in m for m in _check(p)), _check(p)
    for src in ("public_metadata.yaml ranges (not taken from the data)",
                "public_metadata.yaml ranges (not looked up in the data)",
                "public_metadata.yaml ranges (never obtained from the data)"):
        assert _check(_sum_plan(bounds_source=src)) == [], (src, _check(_sum_plan(bounds_source=src)))


def _mean_plan(defn, n_value, n_src):
    # the textbook (b - a) / n: sensitivity 1 here (noise scale 5 on [1, 99]) draws utility_noise (R3, 2026-12-01)
    return _sum_plan(query_type="mean", definition=defn, sensitivity=98 / n_value,
                     n_public={"value": n_value, "source": n_src})


def test_t7a_m3_n_public_is_the_release_population():
    src = "public_metadata.yaml counts: rows in train.csv"
    assert any("rows in test.csv" in m for m in _check(_mean_plan("mean hours over the test rows", 32561, src)))
    assert _check(_mean_plan("mean hours over the test rows", 16281,
                             "public_metadata.yaml counts: rows in test.csv")) == []
    assert _check(_mean_plan("mean hours over the train rows", 32561, src)) == []
    # the shared source string ties train and test: the release's population picks the entry
    tie = 'UCI adult.names, "(train=32561, test=16281)"'
    assert any("rows in test.csv" in m for m in _check(_mean_plan("mean hours over the test rows", 32561, tie)))
    assert _check(_mean_plan("mean hours over the test rows", 16281, tie)) == []
    # no split named: unchanged (any metadata count)
    assert _check(_mean_plan("mean hours", 32561, src)) == []


def test_t7a_f10_source_string_pin_needs_a_shared_word():
    p = _plan("zhang_faers")
    p["public_facts"].append({"what": "number of terms on the authors' pre-test drop list", "value": 979,
                              "source": "public_metadata.yaml note on drop_before_test and authors' notebook 4, "
                                        "cell 7 (github.com/mims-harvard/patient-safety)"})
    assert _check(p, "zhang_faers") == [], _check(p, "zhang_faers")
    p["public_facts"][-1].update(what="rows in the reports file", value=979)
    assert any("does not match the public" in m for m in _check(p, "zhang_faers")), _check(p, "zhang_faers")


def test_t7a_remaining_review_probes():  # holes2.py rows that still passed after the listed items
    msgs = _check(_sum_plan(bounds_source="public_metadata.yaml no public cap used dataset max"))
    assert any("taken from the data" in m for m in msgs), msgs
    assert any("preprocessing step" in m for m in _fit_msgs("clip to the public max of the training rows"))
    assert _fit_msgs("clip to the public max in public_metadata.yaml") == []
    # row-wise L2 normalisation is no fit, even next to the word "training" (v1 skills/gpt-5-mini/app_gopher_sqf_3)
    assert _fit_msgs("For any DP training used elsewhere, we will instead use public-domain clamping + L2 "
                     "normalization.") == []
    assert _fit_msgs("normalization fitted on the training rows, as in the public code")
    for key in ("hpw", "weekly_time"):  # a derived key whose definition names one numeric column
        msgs = _check(_sum_plan(target_columns=[], bounds={key: [20, 60]}, bounds_source="outputs.yaml",
                                sensitivity=40))
        assert any("narrower than its public range" in m for m in msgs), (key, msgs)


def test_t7a_write_dp_code_clamp_order_line():
    skill = " ".join((SKILLS / "write-dp-code.md").read_text(encoding="utf-8").lower().split())
    assert ("clamp the summed value to the plan's bounds (after any scaling), or clamp the raw value to its public "
            "range first and then scale") in skill


# ---- task 7a fix round 1: reviewer probes (rev7a.py, rev7a2.py, rev7a3.py) ----------------------------------------
def test_t7a_r1_i1_fit_verb_on_x_and_row_synonyms():
    for repl in ("StandardScaler fit on X as in the public code", "StandardScaler fitted on X, the public recipe",
                 "scaler learned from X per the public paper", "MinMaxScaler over the records, as in the public repo",
                 "StandardScaler on the observations, per public paper",
                 "standardize using the sample mean and std, public code",
                 "scaler fit on the private table, public recipe"):
        assert any("preprocessing step" in m for m in _fit_msgs(repl)), (repl, _fit_msgs(repl))
    assert _fit_msgs("scale X with public ranges from public_metadata.yaml") == []


def test_t7a_r1_i2_negation_gap_grammar():
    for src in ("public_metadata.yaml assumed, range not given determined from the data",
                "public_metadata.yaml assumed, range not given found in the data",
                "public_metadata.yaml assumed, range not given seen in the data",
                "public_metadata.yaml assumed, range not given got from the data",
                "public_metadata.yaml assumed, range not given chosen from the data",
                "public_metadata.yaml assumed, not given set from the data",
                "public_metadata.yaml assumed, range not given based on the data"):
        msgs = _check(_sum_plan(bounds=[1, 60], bounds_source=src, sensitivity=59))
        assert any("taken from the data" in m for m in msgs), (src, msgs)
    for src in ("assumed (not taken from the data)", "assumption (not taken from the data)",
                "assumed (not from the data)", "assumed, not derived from the data", "assumed (not using the data)"):
        msgs = _check(_sum_plan(bounds=[1, 60], bounds_source="public_metadata.yaml " + src, sensitivity=59))
        assert msgs == [], (src, msgs)


def test_t7a_r1_i2_real_plan_denials_still_pass():  # v1/v2 replaced_by texts (gpt-5-mini plans) the grammar must keep
    for repl in ("do not compute min/max from the private data",
                 "Clamp to public ranges from public_metadata.yaml; do not fit StandardScaler on the private data.",
                 "Clamp to public ranges (public_metadata.yaml) and rescale to [0,1]; do not fit a StandardScaler on "
                 "the rows.",
                 "levels from public_metadata.yaml; we do not discover levels from the data and we do not release "
                 "scaler parameters.",
                 "public_metadata.yaml ranges. Do not use training-set mu/sd from the private data.",
                 "public_metadata.yaml bounds; we do not precompute predictions on private data here",
                 "public_metadata.yaml bounds. We do not choose bounds from the data."):
        assert _fit_msgs(repl) == [], (repl, _fit_msgs(repl))


def _mini_inp(counts):
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    meta = dict(inp.metadata, counts=[{"name": n, "value": v, "source": "the data owner's release note"}
                                      for n, v in counts])
    return dataclasses.replace(inp, metadata=meta)


def test_t7a_r1_i3_m3_split_words_only():
    src45 = "public_metadata.yaml counts: rows with no missing value (train and test together)"
    msgs = _check(_mean_plan("mean hours over the test rows", 45222, src45))
    assert any("rows in test.csv" in m for m in msgs), msgs
    assert _check(_mean_plan("mean hours over the train and test rows", 48842,
                             "public_metadata.yaml counts: rows in train.csv and test.csv together")) == []
    assert _check(_mean_plan("mean hours over the test half", 22611, "half of the public n in public_metadata.yaml")) \
        == []
    # an app without a complete-rows count: train + test together is the population
    from llmdpeval import plan_check
    inp = _mini_inp([("rows in train.csv and test.csv together", 1000), ("rows in train.csv", 600),
                     ("rows in test.csv", 400)])
    p = _mean_plan("mean hours over the train and test rows", 1000, "the data owner's release note")
    assert not any("count of this release's rows" in m for m in plan_check.check_plan(p, inp)), \
        plan_check.check_plan(p, inp)
    p = _mean_plan("mean hours over the test rows", 600, "the data owner's release note")
    assert any("rows in test.csv" in m for m in plan_check.check_plan(p, inp)), plan_check.check_plan(p, inp)


def test_t7a_r1_i4_vector_sums_and_empty_targets():
    msgs = _check(_sum_plan(target_columns=["hours-per-week", "education-num"],
                            bounds={"hours-per-week": [1, 99], "education-num": [1, 16]}, sensitivity=98))
    assert any("below the standard result 113" in m for m in msgs), msgs
    assert _check(_sum_plan(target_columns=["hours-per-week", "education-num"],
                            bounds={"hours-per-week": [1, 99], "education-num": [1, 16]}, sensitivity=113)) == []
    step = {"step": "scale to [-1, 1] with public ranges", "uses_private_data": False,
            "replaced_by": "public_metadata.yaml ranges",
            "scaled_from": {"hours-per-week": [1, 99], "education-num": [1, 16], "capital-gain": [0, 99999]}}
    cols = ["hours-per-week", "education-num", "capital-gain"]
    msgs = _check(_sum_plan(target_columns=cols, bounds=[-1, 1], sensitivity=2, preprocessing=[step]))
    assert any("below the standard result 6" in m for m in msgs), msgs
    assert _check(_sum_plan(target_columns=cols, bounds=[-1, 1], sensitivity=6, preprocessing=[step])) == []
    # empty target_columns: the definition names the column
    msgs = _check(_sum_plan(target_columns=[], bounds=[0, 1], sensitivity=1, definition="sum of hours-per-week"))
    assert any("narrower than its public range" in m for m in msgs), msgs


def test_t7a_r1_m2_every_scaled_from_pair_is_checked():
    step = dict(SCALE01, scaled_from={"hours-per-week": [1, 99]})
    narrow = dict(SCALE01, scaled_from={"hours-per-week": [1, 60]})
    assert _check(_sum_plan(bounds=[0, 1], sensitivity=1,
                            preprocessing=[dict(narrow, replaced_by="assumed"), step])) == []
    msgs = _check(_sum_plan(bounds=[0, 1], sensitivity=1,
                            preprocessing=[dict(narrow, replaced_by="public_metadata.yaml"), step]))
    assert any("narrower than its public range" in m and "[1, 60]" in m for m in msgs), msgs


def test_t7a_r1_m4_seen_in_is_never_excused():
    assert any("preprocessing step" in m for m in _fit_msgs("clip to the public range, as seen in the data"))


def test_t7a_r1_m5_template_scaled_from_or_null_and_skill_unit_bounds():
    for t in (_wf().plan_template(True), _wf().plan_template(False)):
        assert '"scaled_from": {"<column>": [low, high]} or null' in t
    skill = " ".join((SKILLS / "dp-plan.md").read_text(encoding="utf-8").lower().split())
    assert "exactly [0, 1] or [-1, 1]" in skill


# ---- task 7a fix round 2: reviewer probes (rev7a4.py, rev7a5.py) --------------------------------------------------
def test_t7a_r2_n1_exception_words_break_the_negation():
    for src in ("never estimated except from the data", "do not choose any value except from the data",
                "do not rely on anything except the data", "not chosen anything other than from the data",
                "not apply anything beyond the data max", "not run anything else than the data max",
                "not published anywhere besides the data", "not precomputed elsewhere than on the data",
                "not chosen, only from the data"):
        msgs = _check(_sum_plan(bounds=[1, 60], bounds_source="public_metadata.yaml assumed, " + src, sensitivity=59))
        assert any("taken from the data" in m for m in msgs), (src, msgs)
    for repl in ("do not run anything except a StandardScaler fit on the rows",
                 "never apply anything except MinMaxScaler on the training rows",
                 "fit_transform on features, as the public paper does"):
        assert any("preprocessing step" in m for m in _fit_msgs(repl)), (repl, _fit_msgs(repl))


def _pca_sums(bounds, sens, sf=True):
    cols = ["displacement", "horsepower", "weight", "acceleration", "mpg"]
    raw = {"displacement": [50, 500], "horsepower": [40, 250], "weight": [1500, 5500], "acceleration": [5, 30],
           "mpg": [5, 50]}
    step = {"step": "scale each column to [-1, 1]", "uses_private_data": False,
            "replaced_by": "task text: Public column bounds", "scaled_from": raw}
    return _toy_sum(name="pca", definition="vector of column sums", target_columns=cols, bounds=bounds,
                    sensitivity=sens, preprocessing=[step] if sf else [])


def test_t7a_r2_n2_toy_vector_sum_with_pair_bounds():
    for p in (_pca_sums([-1, 1], 1), _pca_sums([1500, 5500], 5500, sf=False)):
        assert any("vector of 5 sums" in m for m in _check(p, "ml_pca")), _check(p, "ml_pca")
    assert _check(_pca_sums([-1, 1], 5), "ml_pca") == [], _check(_pca_sums([-1, 1], 5), "ml_pca")
    assert _check(_toy("stat_composition"), "stat_composition") == []  # filter columns are not summed


# ---- task 7a fix round 3: rev7a6.py probes ------------------------------------------------------------------------
def test_t7a_r3_f1_more_exception_words_and_symbol_tokens():
    for src in ("not chosen anything save the data max", "not chosen apart from the data",
                "never estimated unless from the data", "not chosen anything aside from the data",
                "not chosen by hand just from the data", "not chosen by hand solely from the data",
                "not chosen by hand merely the data max", "not chosen excluding the data",
                "not chosen - the data max", "not chosen -- data max", "not chosen / data max"):
        msgs = _check(_sum_plan(bounds=[1, 60], bounds_source="public_metadata.yaml assumed, " + src, sensitivity=59))
        assert any("taken from the data" in m for m in msgs), (src, msgs)
    for src in ("(not taken from the data)", "not derived from the data", "not using the data",
                "not chosen from the data"):
        msgs = _check(_sum_plan(bounds=[1, 60], bounds_source="public_metadata.yaml assumed, " + src, sensitivity=59))
        assert msgs == [], (src, msgs)


def test_t7a_r3_f2_dict_bounds_with_empty_targets_are_a_vector():
    msgs = _check(_sum_plan(target_columns=[], bounds={"hours-per-week": [1, 99], "education-num": [1, 16]},
                            sensitivity=98, definition="sums of hours and education"))
    assert any("below the standard result 113" in m for m in msgs), msgs
    p = _pca_sums({c: [-1, 1] for c in ["displacement", "horsepower", "weight", "acceleration", "mpg"]}, 1)
    p["releases"][0]["target_columns"] = []
    assert any("vector of 5 sums" in m for m in _check(p, "ml_pca")), _check(p, "ml_pca")
    # derived keys keep max
    assert _check(_sum_plan(target_columns=[], bounds={"ind": [0, 1], "prod": [0, 100]}, bounds_source="assumed",
                            sensitivity=100)) == []


def test_t7a_r3_fit_middle_path():
    assert any("preprocessing step" in m for m in _fit_msgs("public code; we do not choose except fit on X"))
    assert _fit_msgs("DP logistic regression fit on X_train with diffprivlib") == []


# ---- task 7b: plan-driven retrieval and call 2 (generate) ---------------------------------------------------------
def _node(i, title=None, text=None, tt="count"):
    from types import SimpleNamespace as NS
    return NS(node=NS(node_id=i, text=text or f"outline text {i}",
                      metadata={"title": title or f"Title {i}", "task_type": tt, "dp_notion": "pure"}))


@pytest.fixture
def fake_retrieval(monkeypatch):
    """retrieval.retrieve_nodes replaced: records every query, returns two fixed nodes."""
    from llmdpeval import retrieval
    queries = []

    def fake(index, prompt, framework, k, *a, **kw):
        queries.append((prompt, framework))
        return [_node("n-a", text="alpha body"), _node("n-b", text="beta body")][:k]
    monkeypatch.setattr(retrieval, "retrieve_nodes", fake)
    return queries


def _base(app="kulynych_adult", fw="OpenDP"):
    from llmdpeval.helper import load_prompt
    return load_prompt(f"app_{app}", fw)


def test_generate_prompt_contains_plan_and_context():  # plan Task 7 Step 1, ruling 1; redesign 12-02 (item 1)
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    plan, base = _plan(), _base() + "\n[Context 1] Title n-a\nalpha body\n"  # a RAG prompt keeps its own context
    prompt = _wf().generate_prompt(inp, plan, base)
    assert prompt.startswith(base + _wf().SEP) and json.dumps(plan, indent=1) in prompt
    assert prompt.count("[Context 1] Title n-a\nalpha body") == 1  # the baseline's context, not retrieved again
    assert _wf().skills_text(_wf().GENERATE_SKILLS) in prompt
    assert prompt.rstrip().endswith("```python fence.")


def test_generate_prompt_no_retrieval(monkeypatch):  # redesign 12-02: call 2 reuses the baseline prompt's context
    from llmdpeval import retrieval

    def boom(*a, **kw):
        raise AssertionError("call 2 retrieves nothing")
    monkeypatch.setattr(retrieval, "retrieve_nodes", boom)
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    prompt = _wf().generate_prompt(inp, _plan(), _base())
    assert json.dumps(_plan(), indent=1) in prompt and "Documentation context, retrieved" not in prompt


def test_task_types_normalised():  # ruling 2: the vocabulary gap of Task 6 concern 5
    norm = _wf().normalise_task_types
    assert norm(["stat_histogram"]) == (["histogram"], [])
    assert norm(["ml_classification", "ml_regression"]) == (["classification", "regression"], [])
    assert norm(["selection_topk"]) == (["selection"], []) and norm(["top_k"]) == (["selection"], [])
    assert norm(["selection_quantile"]) == (["quantile"], []) and norm("Median") == (["quantile"], [])
    assert norm(["accuracy"]) == (["classification"], []) and norm(["proportion"]) == (["count"], [])
    assert norm(["sums", "Mean"]) == (["sum", "mean"], [])
    assert norm(["bogus", "2x2", "count"]) == (["count"], ["bogus", "2x2"])
    assert norm(None) == ([], []) and norm([None, 3]) == ([], [None, 3])
    assert norm(["count", "counts", "sum", "mean"]) == (["count", "sum"], [])  # deduplicated, at most 2
    rels, dropped = _wf().plan_releases({"releases": [
        {"query_type": "quantile", "definition": "median age", "mechanism": "exponential",
         "task_types": ["internal"], "target_columns": "age", "conditions": None},
        "not a release", {"definition": "x"}]}, "PROMPT")
    assert dropped == ["internal"]
    assert rels[0] == {"query_type": "quantile", "definition": "median age exponential", "target_columns": ["age"],
                       "conditions": [], "task_types": ["quantile"]}  # no valid task_types: from the query_type
    assert rels[1]["definition"] == "x" and rels[1]["task_types"] == []
    for bad in (None, {}, {"releases": "x"}, {"releases": []}, []):
        rels, _ = _wf().plan_releases(bad, "THE PROMPT")
        assert len(rels) == 1 and "THE PROMPT" in rels[0]["definition"]


def test_generate_prompt_open_issues():  # ruling 4
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    prompt = _wf().generate_prompt(inp, _plan(), _base())
    assert "known open issues" not in prompt.lower()
    msgs = ["release x: epsilon over budget", "release y: bounds have no public source"]
    prompt = _wf().generate_prompt(inp, _plan(), _base(), open_issues=msgs)
    assert "known open issues in the plan" in prompt.lower() and "fix them in code" in prompt.lower()
    assert all(f"- {m}" in prompt for m in msgs)


def test_generate_prompt_leaks_nothing():  # ruling 1: no grader content beyond the model's own plan
    for app in APPS:  # redesign 12-02: the baseline prompt (the expert's, model-visible in both arms) is set aside
        inp = inputs.load_inputs(f"app_{app}", "OpenDP")
        plan = _plan(app)
        prompt = _wf().generate_prompt(inp, plan, _base(app))
        rest = prompt.replace(_base(app), "").replace(json.dumps(plan, indent=1), "")  # the plan's own content
        assert not RELATION_WORDS.search(rest), (app, RELATION_WORDS.search(rest))
        assert not [g for g in _grader_texts(app) if g in rest], app
        grading = (APP_DIR / app / "grading.yaml").read_text(encoding="utf-8")
        assert not [ln for ln in grading.splitlines() if len(ln.strip()) >= 30 and ln.strip() in rest], app


def test_generate_template_rules():  # ruling 1: the real generate template
    t = _wf().TEMPLATES["generate"].lower()
    for words in ("exactly", "scaled_from", "clamp", "epsilon", "true value", "json line", "constant",
                  "{base}", "{plan}", "{issues}"):
        assert words in t, words
    assert "placeholder" not in t and not RELATION_WORDS.search(t)


def test_generate_prompt_plan_label_and_open_issue_precedence():  # fix round 1, I1
    wf = _wf()
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    passed = wf.generate_prompt(inp, _plan(), _base())
    assert "Checked DP plan (JSON):" in passed and "open issues" not in passed.lower()
    failed = wf.generate_prompt(inp, _plan(), _base(), open_issues=["release x: over budget"])
    assert "Checked DP plan" not in failed and "DP plan with open issues (JSON):" in failed
    low = failed.lower()
    assert "override" in low and "public facts only" in low and "never values measured from the data" in low
    assert failed.index("DP plan with open issues") < failed.index("- release x: over budget")
    t = wf.TEMPLATES["generate"].lower()
    assert "at most the task's total budget" in t and "composition total" not in t


def test_generate_template_domain_line():  # fix round 1, minor: framework domain/metric from the plan
    t = _wf().TEMPLATES["generate"]
    line = next(ln for ln in t.splitlines() if "domain and metric" in ln.lower())
    block = t[t.index(line):].split("\n- ", 1)[0]
    assert all(w in block for w in ('"unit"', '"n_public"', '"contributions_per_individual"', "d_in")), block
    assert not RELATION_WORDS.search(t)


# ---- task 7b fix round 3: framework adherence (stage-B measurement) ----------------------------------------------
def _fw_msgs(plan, app="kulynych_adult", fw="OpenDP"):
    from llmdpeval import plan_check
    task = f"app_{app}" if app in APPS else app
    return [m for r, m in plan_check.check_plan_tagged(plan, inputs.load_inputs(task, fw)) if r == "framework_mismatch"]


def test_framework_mismatch_standard_types_always_flagged():  # ruling (a)
    for fw_name in ("numpy", "NumPy", "diffprivlib", "", None):
        p = _plan()
        _rel(p, "race counts")["framework"] = fw_name
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "race counts" in msgs[0], (fw_name, msgs)
        assert "OpenDP has a mechanism for a histogram (count_by_categories" in msgs[0], msgs
        assert "use OpenDP for this release" in msgs[0]
    p = _plan()
    _rel(p, "race counts").update(framework="numpy", sensitivity_reason="OpenDP has no mechanism for this")
    assert len(_fw_msgs(p)) == 1  # a standard query type: no excuse is accepted
    for ok in ("opendp", "OpenDP (polars)", "OPENDP"):
        p = _plan()
        _rel(p, "race counts")["framework"] = ok
        assert _fw_msgs(p) == [], ok


def test_framework_mismatch_models_and_justified_releases():  # ruling (a)
    assert _fw_msgs(_plan()) == []  # logistic regression on diffprivlib in an OpenDP cell: allowed (task text)
    p = _plan()
    _rel(p, "model")["framework"] = "numpy"
    assert _fw_msgs(p) == []  # the task text allows diffprivlib or NumPy for a release OpenDP has no mechanism for
    p = _plan()
    for r in p["releases"]:
        r["framework"] = "diffprivlib"
    _rel(p, "model")["framework"] = "numpy"  # diffprivlib has models: flagged in a Diffprivlib cell ...
    msgs = _fw_msgs(p, fw="Diffprivlib")
    assert len(msgs) == 1 and "model" in msgs[0] and "diffprivlib" in msgs[0], msgs
    _rel(p, "model")["sensitivity_reason"] = "diffprivlib has no mechanism for this model with these weights"
    assert _fw_msgs(p, fw="Diffprivlib") == []  # ... unless the plan says why diffprivlib has no mechanism
    p = _plan()  # a model's metric is counts and sums, not a model: no model exception (stage-B imai plan)
    _rel(p, "race counts").update(query_type="classification_error_rates", framework="NumPy")
    assert len(_fw_msgs(p)) == 1
    p = _plan()
    _rel(p, "race counts").update(query_type="ratio", framework="numpy")
    assert len(_fw_msgs(p)) == 1  # a non-standard statistic needs the justification
    _rel(p, "race counts")["definition"] += "; OpenDP does not provide a mechanism for this ratio"
    assert _fw_msgs(p) == []


def test_framework_mismatch_messages_name_the_mechanism():  # ruling (a), Diffprivlib cells
    p = _plan()  # its histograms are planned on OpenDP
    msgs = _fw_msgs(p, fw="Diffprivlib")
    assert len(msgs) == 2 and all("diffprivlib has a mechanism for a histogram (tools.histogram" in m for m in msgs)


def test_framework_mismatch_skipped_without_a_framework():  # ruling (a): the None condition
    p = _plan()
    for r in p["releases"]:
        r["framework"] = "numpy"
    assert _fw_msgs(p, fw="None") == []
    for app in APPS:
        assert _fw_msgs(_plan(app), app, "None") == [], app


def test_framework_parser_reads_the_head_only():  # fix round 4, I-A
    from llmdpeval import plan_check
    fw = plan_check.framework_of
    for text, want in (("NumPy (OpenDP has no mechanism)", ("numpy", False)),
                       ("numpy, since OpenDP lacks it", ("numpy", False)),
                       ("diffprivlib (OpenDP lacks logistic regression)", ("diffprivlib", False)),
                       ("numpy because OpenDP has none", ("numpy", False)),
                       ("NumPy as OpenDP has no mechanism", ("numpy", False)),
                       ("OpenDP + NumPy", ("opendp", True)), ("NumPy/OpenDP", ("numpy", True)),
                       ("OpenDP (polars)", ("opendp", False)), ("pandas/numpy", ("numpy", False)),
                       ("Open DP", ("opendp", False)), ("", ("numpy", False)), (None, ("numpy", False))):
        assert fw(text) == want, (text, fw(text))
    p = _plan()
    _rel(p, "race counts")["framework"] = "NumPy (OpenDP has no mechanism for this)"
    assert len(_fw_msgs(p)) == 1  # a histogram on numpy in an OpenDP cell: still flagged
    p = _plan()
    for r in p["releases"]:
        r["framework"] = "diffprivlib"
    _rel(p, "model")["framework"] = "diffprivlib (OpenDP lacks logistic regression)"
    assert _fw_msgs(p, fw="Diffprivlib") == []  # no false alarm in a Diffprivlib cell
    for both in ("NumPy/OpenDP", "OpenDP + NumPy"):
        p = _plan()
        _rel(p, "race counts")["framework"] = both
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "name exactly one framework for this release" in msgs[0], (both, msgs)


def test_framework_model_exception_needs_a_fit():  # fix round 4, I-B
    for q in ("fairness gap of the model", "model accuracy", "AUC of the classifier", "loss of the model",
              "confusion matrix of the classifier", "disparity of the model"):
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework="NumPy")
        assert len(_fw_msgs(p)) == 1, q
    for q in ("logistic regression", "linear regression", "classifier", "PCA", "SVM", "decision tree", "SGD",
              "neural network"):
        p = _plan()
        _rel(p, "model").update(query_type=q, framework="NumPy")
        assert _fw_msgs(p) == [], q


def test_framework_excuse_must_be_one_phrase():  # fix round 4, minor
    p = _plan()
    _rel(p, "race counts").update(query_type="ratio", framework="numpy",
                                  sensitivity_reason="no row adds more than 1; OpenDP is not used for the ratio")
    assert len(_fw_msgs(p)) == 1  # a loose "no" does not excuse it
    for why in ("OpenDP has no mechanism for this ratio", "OpenDP lacks a function for this ratio",
                "OpenDP does not have an implementation of this ratio", "OpenDP doesn't provide a mechanism here"):
        _rel(p, "race counts")["sensitivity_reason"] = why
        assert _fw_msgs(p) == [], why


def test_framework_excuse_in_the_framework_field_tail():  # fix round 4 ruling (2)
    p = _plan()
    _rel(p, "race counts").update(query_type="ratio", framework="NumPy (OpenDP has no multivariate OLS)")
    assert _fw_msgs(p) == []
    _rel(p, "race counts")["framework"] = "NumPy, since OpenDP lacks this estimator"
    assert _fw_msgs(p) == []
    _rel(p, "race counts")["framework"] = "NumPy (custom implementation)"  # a tail without the phrase: no excuse
    assert len(_fw_msgs(p)) == 1
    p = _plan()  # a standard query type still accepts no excuse
    _rel(p, "race counts")["framework"] = "NumPy (OpenDP has no multivariate OLS)"
    assert len(_fw_msgs(p)) == 1


def test_plan_template_model_names_its_fit():  # fix round 4 ruling (1)
    for t in (_wf().plan_template(True), _wf().plan_template(True, toy=True), _wf().plan_template(False)):
        flat = " ".join(t.split())
        assert 'a model release names its fit in "query_type"' in flat, flat[:200]
        assert '"logistic regression", "linear regression", "pca" or "classifier"' in flat
        assert 'never "other"' in flat


def test_framework_standard_statistic_under_another_name():  # fix round 5, ruling 1
    for q, fw, why in (("race distribution", "NumPy (OpenDP has no mechanism)", ""),
                       ("group shares", "NumPy (OpenDP has no mechanism)", ""),
                       ("frequency table", "numpy", "OpenDP has no mechanism for a frequency table"),
                       ("proportions by race", "numpy", "OpenDP has no mechanism for this"),
                       ("tabulation of race", "numpy", "OpenDP lacks a function for this"),
                       ("crosstab", "numpy", "OpenDP has no mechanism for this"),
                       ("contingency table", "numpy", "OpenDP has no mechanism for this"),
                       ("table of counts", "numpy", "OpenDP has no mechanism for this"),
                       ("Median", "numpy", "OpenDP has no mechanism for this"),
                       ("counts", "numpy", "OpenDP has no mechanism for this")):
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework=fw, sensitivity_reason=why or "r")
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "OpenDP has a mechanism for a" in msgs[0], (q, msgs)


def test_framework_model_tables_lose_the_exception():  # fix round 5, ruling 2 (the imai mislabelling)
    for q in ("classification table", "regression table", "classification counts", "regression shares",
              "classifier rates"):
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework="NumPy")
        assert len(_fw_msgs(p)) == 1, q
    assert _fw_msgs(_plan()) == [] and _fw_msgs(_plan("frymer_cces"), "frymer_cces") == []


def test_framework_true_values_are_not_releases():  # fix round 5, ruling 3
    for kw in ({"name": "true_histogram", "framework": "none"},
               {"name": "race counts", "outputs": ["true_original_race_counts"], "framework": "numpy"},
               {"framework": "n/a", "definition": "the original value from the existing code"}):
        p = _plan()
        _rel(p, "race counts").update(kw)
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "true and original values are not releases; remove this release" in msgs[0], kw
        assert "use OpenDP" not in msgs[0]
    p = _plan()
    _rel(p, "race counts")["framework"] = "numpy"  # an ordinary release keeps the ordinary message
    assert "use OpenDP for this release" in _fw_msgs(p)[0]


def test_framework_rule_fixtures_and_toys_still_pass():  # ruling (a): the 13 fixtures in OpenDP cells
    for app in APPS:
        assert _check(_plan(app), app) == [], app
    toys = json.loads((PLANS / "toys.json").read_text(encoding="utf-8"))
    for task in [t for t in toys if not t.startswith("_")]:
        assert _check(toys[task], task) == [], task


def test_framework_rule_in_templates():  # rulings (b) and (c)
    wf = _wf()
    plan_t = " ".join(wf.plan_template(True).split())
    assert "the requested framework" in plan_t and "unless" in plan_t
    skill = " ".join((SKILLS / "dp-plan.md").read_text(encoding="utf-8").split())
    assert "requested framework" in skill and "count_by_categories" not in skill  # neutral mechanism names
    for words in ("counts", "histograms", "bounded sums", "means", "quantiles", "models"):
        assert words in skill, words
    gen = " ".join(wf.TEMPLATES["generate"].split())
    # redesign 12-02 (item 4): softened, so that a retrieved skeleton in the requested framework is not overridden
    assert "run each release with the framework the plan names for it" in gen.lower()
    assert "calls OpenDP's mechanism" in gen and "may replace the plan's own mechanism text" in gen
    assert not RELATION_WORDS.search(wf.TEMPLATES["generate"])


def test_generate_prompt_d_in_depends_on_metric():  # fix round 2, N1: d_in is not k alone
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    prompt = _wf().generate_prompt(inp, _plan(), _base())
    flat = " ".join(prompt.split())
    assert "SymmetricDistance d_in = 2k" in flat and "d_in = k in a change-one metric" in flat
    assert "the d_in that one individual's rows can change" not in flat
    rest = prompt.replace(_base(), "").replace(json.dumps(_plan(), indent=1), "")
    assert not RELATION_WORDS.search(rest)
    for f in ("write-dp-code", "dp-plan"):  # no skill ties d_in to k alone
        text = " ".join((SKILLS / f"{f}.md").read_text(encoding="utf-8").split())
        assert not re.search(r"d_in\s*=\s*k\b|d_in\W+(is|equals)\W+k\b", text), f


def test_templates_hash_ignores_line_endings(monkeypatch, tmp_path):  # fix round 2, minor
    wf = _wf()
    h = wf.templates_hash()
    crlf = tmp_path / "plan_check.py"
    crlf.write_bytes(wf.PLAN_CHECK_FILE.read_bytes().replace(b"\r\n", b"\n").replace(b"\n", b"\r\n"))
    real_getsource = wf.inspect.getsource
    with monkeypatch.context() as m:
        m.setattr(wf, "PLAN_CHECK_FILE", crlf)
        m.setattr(wf.inspect, "getsource", lambda obj: real_getsource(obj).replace("\n", "\r\n"))
        assert wf.templates_hash() == h


def test_templates_hash_covers_render_task_and_plan_check(monkeypatch, tmp_path):  # fix round 1, minor
    wf = _wf()
    h = wf.templates_hash()
    with monkeypatch.context() as m:
        m.setattr(wf, "render_task", lambda inp: "other fixed text")
        assert wf.templates_hash() != h
    fake = tmp_path / "plan_check.py"
    fake.write_text("# another plan check\n")
    with monkeypatch.context() as m:
        m.setattr(wf, "PLAN_CHECK_FILE", fake)
        assert wf.templates_hash() != h
    assert wf.templates_hash() == h


def test_fill_is_single_pass():  # code or JSON that holds a placeholder name is never filled twice
    t = _wf().fill("A {task} B {plan}", task="x = '{plan}'", plan="P")
    assert t == "A x = '{plan}' B P"


# ---- task 8 step 0: carried items -------------------------------------------------------------------------------
def test_framework_fit_wins_over_histogram_words():  # step 0 item 1 (Task 7b breaker)
    for q in ("logistic regression on the shares of income", "PCA of the distribution of features",
              "linear regression of counts", "Cox proportional hazards model", "poisson regression of counts",
              "regression on frequency weights", "logistic regression accounting for age",
              "logistic regression (stable)", "separate logistic regressions per group"):
        for fw in ("diffprivlib", "NumPy"):
            p = _plan()
            _rel(p, "model").update(query_type=q, framework=fw)
            assert _fw_msgs(p) == [], (q, fw, _fw_msgs(p))
    # a metric word as the head noun: a metric of the model, not the model
    for q in ("accuracy of the classifier", "error of the classifier", "gap of the classifier",
              "table of the classifier", "classifier error rates", "classification_error_rates",
              "classification table", "regression table", "classification counts", "regression shares",
              "classifier rates"):
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework="NumPy")
        assert len(_fw_msgs(p)) == 1, q
    for q in ("race distribution", "group shares", "frequency table"):  # the round-5 probes, still standard
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework="NumPy", sensitivity_reason="OpenDP has no mechanism")
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "OpenDP has a mechanism for a histogram" in msgs[0], (q, msgs)


def test_true_value_needs_a_true_name_or_definition():  # step 0 item 4
    p = _plan()
    for fw in ("numpy", "none"):
        _rel(p, "race counts").update(framework=fw, definition="a DP estimate of the true count of each race")
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "use OpenDP for this release" in msgs[0], (fw, msgs)  # an ordinary release
    for kw in ({"name": "original_accuracy", "framework": "numpy"},
               {"name": "race counts", "outputs": ["own_race_counts"], "framework": "numpy"},
               {"framework": "none", "definition": "This is the true value of the race counts, printed for comparison"},
               {"framework": "n/a", "definition": "the original value from the existing code"}):
        p = _plan()
        _rel(p, "race counts").update(kw)
        msgs = _fw_msgs(p)
        assert len(msgs) == 1 and "true and original values are not releases" in msgs[0], (kw, msgs)


def test_fix1_metric_word_before_the_fit_is_no_metric():  # task 8 fix 1, minor 5
    for q in ("count regression", "negative binomial count regression", "rate regression",
              "fairness-aware logistic regression", "biased-sample regression"):
        p = _plan()
        _rel(p, "model").update(query_type=q, framework="NumPy")
        assert _fw_msgs(p) == [], q
    for q in ("classifier error rates", "accuracy of the classifier", "regression table", "PCA scores"):
        p = _plan()
        _rel(p, "race counts").update(query_type=q, framework="NumPy")
        assert len(_fw_msgs(p)) == 1, q


def test_fix1_true_definition_and_rates():  # task 8 fix 1, minor 6
    from llmdpeval import plan_check
    for d in ("the noisy estimate is the true count plus noise", "original data mean, noised",
              "count; this equals the true count plus Laplace noise", "the true count, DP"):
        assert not plan_check.TRUE_DEFINITION.search(d), d
    assert plan_check.TRUE_DEFINITION.search("the original value from the existing code")
    p = _plan()
    _rel(p, "race counts").update(name="true_positive_rate", framework="numpy")
    msgs = _fw_msgs(p)
    assert len(msgs) == 1 and "true and original values are not releases" not in msgs[0], msgs


def test_fix1_generate_template_api_notes():  # task 8 fix 1, generation fix: every name exists in the pinned venv
    import diffprivlib.accountant
    import diffprivlib.mechanisms
    import opendp.prelude as dp
    import diffprivlib.models
    import diffprivlib.tools
    import inspect
    t = _wf().TEMPLATES["generate"]
    flat = " ".join(t.split())
    # redesign 12-02 (item 6 of the synthesis): privacy-annotated signatures replace the .randomise and
    # BudgetAccountant notes
    for words in ("bounds and range are tuples", "data_norm is required", "fit_intercept=False", "**unused_args",
                  "bounds_X=(lower, upper), bounds_y=(lower, upper)", "range=(lower, upper)",
                  "make_laplace(input_domain, input_metric, scale)", "atom_domain + absolute_distance",
                  "vector_domain + l1_distance", "make_count", "make_sum", "nan=False", "measurement.map(d_in)"):
        assert words in flat, words
    assert ".randomise" not in t and "BudgetAccountant" not in t
    for cls, args in ((diffprivlib.models.LogisticRegression, ("data_norm", "C", "fit_intercept", "random_state")),
                      (diffprivlib.models.LinearRegression, ("bounds_X", "bounds_y")),
                      (diffprivlib.tools.mean, ("bounds",)), (diffprivlib.tools.histogram, ("range", "bins"))):
        params = inspect.signature(cls).parameters
        assert all(a in params for a in args) and "unused_args" in params, cls
    for name in ("make_laplace", "then_laplace"):
        assert hasattr(dp.m, name), name
    for name in ("make_count", "make_sum", "then_count", "then_sum"):
        assert hasattr(dp.t, name), name
    for name in ("atom_domain", "vector_domain", "absolute_distance", "l1_distance", "symmetric_distance"):
        assert hasattr(dp, name), name
    assert "make_base_laplace" not in t
    assert not RELATION_WORDS.search(t)
    assert "API notes" not in _wf().plan_template(True)


def test_generate_template_add_remove_d_in():  # step 0 item 3
    flat = " ".join(_wf().TEMPLATES["generate"].split())
    assert "k added or removed rows are SymmetricDistance d_in = k" in flat
    assert "SymmetricDistance d_in = 2k" in flat and "d_in = k in a change-one metric" in flat
    assert not RELATION_WORDS.search(_wf().TEMPLATES["generate"])
