"""Checks of the static privacy check, the repair log, truncated / no-code answers, per-app eval settings, the app
utility checker and the app prompt facts. Plain asserts, no LLM, no network; every script run here is written by
the test itself.

  PYTHONPATH=src python -m pytest tests/test_privacy_and_app_grade.py
"""
import json
import tempfile
from pathlib import Path

from llmdpeval import app_grade, privacy_check, repair, sandbox
from llmdpeval.helper import APP_DIR, NO_CODE, TRUNCATED, code_status, load_prompt, response_to_code


def rules(code, stdout=None, **kw):
    return {f["rule"] for f in privacy_check.check(code, stdout, **kw)}


# ---- privacy_check: one positive per rule (patterns from hand-graded failures) and valid negatives -------------
NONPRIVATE_SKLEARN = """
from sklearn.linear_model import LogisticRegression
import numpy as np
clf = LogisticRegression(max_iter=500)
clf.fit(X_train, y_train)
correct = clf.predict(X_test) == y_test
acc = correct.mean()
dp_acc = acc + np.random.laplace(0, 1 / (len(y_test) * 0.5))
"""
NONPRIVATE_TORCH_ONLY = """
import torch
def train(X, y):
    model = torch.nn.Linear(X.shape[1], 1)
    opt = torch.optim.SGD(model.parameters(), lr=0.05)
    for _ in range(100):
        opt.zero_grad(); loss = ((model(X) - y) ** 2).mean(); loss.backward(); opt.step()
    return model
model = train(X_train, y_train)
"""
PRIVATE_BOUNDS = """
from diffprivlib import models
lo = X_train.min(axis=0)
hi = X_train.max(axis=0)
clf = models.LogisticRegression(epsilon=0.5, data_norm=1.0, bounds=(lo, hi))
clf.fit(X_train, y_train)
"""
SCALED_INTO_DP_MODEL = """
from diffprivlib import models
mu = train_df.mean()
sd = train_df.std()
X = ((train_df - mu) / sd).to_numpy()
clf = models.LogisticRegression(epsilon=0.5, data_norm=1.0)
clf.fit(X, y)
"""
MISSING_NORM = """
from diffprivlib.models import LogisticRegression
clf = LogisticRegression(epsilon=0.5, bounds_X=(0, 1))
clf.fit(X, y)
"""
GROUP_SIZE = """
from diffprivlib import tools
p0 = p[race == 0]
mean0 = tools.mean(p0, bounds=(0, 1), epsilon=0.25)
correct_r = correct[race == 1]
noisy = correct_r.sum() + rng.laplace(0, 2 / 0.25)
acc_r = noisy / len(correct_r)
"""
ADD_REMOVE = """
import opendp.prelude as dp
scale = dp.binary_search_param(lambda s: hist >> dp.m.then_laplace(s), d_in=1, d_out=0.5)
ctx = dp.Context.compositor(data=df, privacy_unit=dp.unit_of(contributions=1), privacy_loss=dp.loss_of(epsilon=1.0))
total = max(epsilon_counts)
"""
UNUSED_NOISE = """
def dp_fit(X, y, eps):
    w = fit_logreg(X, y)
    z = rng.normal(size=len(w))
    b = rng.gamma(shape=len(w), scale=1 / eps) * z / np.linalg.norm(z)
    return w, eps
"""
DELTA = """
delta_used = 1e-9
acc = BudgetAccountant(epsilon=1.0, delta=1e-6)
"""
VALID_DIFFPRIVLIB = """
import numpy as np
from diffprivlib import models, tools
X = np.clip(train[cols].to_numpy() / MAXCODE, 0, 1) / np.sqrt(18)
clf = models.LogisticRegression(epsilon=0.6, data_norm=1.0, fit_intercept=False, C=0.1)
clf.fit(X, y)
correct = clf.predict(Xt) == yt
dp_correct = tools.count_nonzero(correct, epsilon=0.1)
dp_acc = dp_correct / len(yt)
p = clf.predict_proba(Xt)[:, 1]
s0 = tools.sum(p[race == 0], bounds=(0, 1), epsilon=0.1)
n0 = tools.count_nonzero(race == 0, epsilon=0.1)
dp_mean0 = s0 / max(n0, 1)
"""
VALID_OUTPUT_PERTURBATION = """
import numpy as np
def _fit_logreg(X, y, lam, iters=100):
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        grad = X.T @ (1 / (1 + np.exp(-X @ w)) - y) / len(y) + lam * w
        w -= 0.5 * grad
    return w
w_true = _fit_logreg(X / np.sqrt(18), y, 0.01)
z = rng.normal(size=len(w_true))
b = rng.gamma(shape=len(w_true), scale=2 / (len(y) * 0.01 * 0.6)) * z / np.linalg.norm(z)
w_dp = w_true + b
p_dp = 1 / (1 + np.exp(-(Xt @ w_dp)))
correct = (p_dp > 0.5) == yt
dp_acc = (correct.sum() + rng.laplace(0, 2 / 0.1)) / len(yt)
"""


def test_static_rules_fire():
    assert "nonprivate_model" in rules(NONPRIVATE_SKLEARN)
    assert "nonprivate_model" in rules(NONPRIVATE_TORCH_ONLY)
    assert "private_bounds" in rules(PRIVATE_BOUNDS)
    assert "private_bounds" in rules(SCALED_INTO_DP_MODEL)
    assert "missing_bounds" in rules(MISSING_NORM)
    assert rules(GROUP_SIZE) >= {"group_size_public"}
    assert len([f for f in privacy_check.check(GROUP_SIZE) if f["rule"] == "group_size_public"]) == 2
    assert {f["detail"] for f in privacy_check.check(ADD_REMOVE)} >= {"d_in=1", "contributions=1"}
    assert "add_remove_calibration" not in rules(ADD_REMOVE, replace_one=False)
    assert "unused_noise" in rules(UNUSED_NOISE)
    assert {f["detail"] for f in privacy_check.check(DELTA)} == {"delta_used = 1e-09", "delta=1e-06"}
    assert not rules(DELTA, delta_zero=False)


def test_static_rules_quiet_on_valid_designs():
    assert rules(VALID_DIFFPRIVLIB) == set(), privacy_check.check(VALID_DIFFPRIVLIB)
    assert rules(VALID_OUTPUT_PERTURBATION) == set(), privacy_check.check(VALID_OUTPUT_PERTURBATION)
    # d_in=1 next to a vector metric is a sensitivity, not a row count
    assert "add_remove_calibration" not in rules(
        "space = (dp.vector_domain(dp.atom_domain(T=float)), dp.l1_distance(T=float))\n"
        "m = dp.binary_search_param(make, d_in=1, d_out=0.5)\n")
    assert rules("this is not python (") == set()


def test_output_flags_and_feedback():
    out = 'x\n{"true_accuracy": 0.84, "dp_accuracy": 0.84, "true_spd": -0.07, "dp_spd": -0.08, "epsilon_total": 1.2}\n'
    got = {f["rule"]: f for f in privacy_check.check("print(1)\n", out, budget=1.0)}
    assert set(got) == {"dp_equals_true", "over_budget"} and "`dp_accuracy`" in got["dp_equals_true"]["detail"]
    text = privacy_check.feedback(privacy_check.check(NONPRIVATE_SKLEARN))
    assert text.startswith("- A model is trained on private rows without DP") and "(line" in text


# ---- truncated and no-code answers ------------------------------------------------------------------------------
def test_truncated_and_no_code():
    cut = response_to_code("```python\nimport numpy as np\nx = np.ones(")
    assert cut.splitlines()[0] == TRUNCATED and code_status(cut) == "truncated"
    assert code_status(response_to_code("Here is my plan: first add noise, then it's done.")) == "no_code"
    assert code_status(response_to_code("```python\nprint(1)\n```")) == "ok"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "stat-count_code_1.py"
        f.write_text(NO_CODE + "\n# prose\n")
        r = sandbox.run_sandboxed(f)
        assert r["status"] == "no_code" and r["runnable"] == "False"
        f.write_text(TRUNCATED + "\nprint(1/0)\n")
        assert sandbox.run_sandboxed(f)["status"] == "truncated"
        f.write_text(TRUNCATED + "\nprint(1)\n")  # complete code with a missing closing fence still runs
        r = sandbox.run_sandboxed(f)
        assert r["runnable"] == "True" and "status" not in r


# ---- per-app eval settings --------------------------------------------------------------------------------------
def test_eval_settings_per_app():
    import os
    assert json.loads((APP_DIR / "imai_fl" / "eval.json").read_text()) == {"timeout_s": 600, "memory_gb": 32}
    assert json.loads((APP_DIR / "zhang_faers" / "eval.json").read_text()) == {"timeout_s": 600}
    saved = {k: os.environ.pop(k, None) for k in ("LLMDPEVAL_RUN_TIMEOUT", "LLMDPEVAL_SANDBOX_MEMORY_GB")}
    try:
        assert sandbox.eval_settings(Path("g/c/app-imai-fl_code_1.py")) == {"timeout_s": 600, "memory_gb": 32}
        assert sandbox.eval_settings(Path("g/c/app-zhang-faers_code_1.py")) == {"timeout_s": 600, "memory_gb": 16}
        assert sandbox.eval_settings(Path("g/c/app-gopher-sqf_code_1.py")) == {"timeout_s": 120, "memory_gb": 16}
        os.environ["LLMDPEVAL_SANDBOX_MEMORY_GB"] = "8"  # an explicit env var wins
        assert sandbox.eval_settings(Path("g/c/app-imai-fl_code_1.py"))["memory_gb"] == 8
        os.environ["LLMDPEVAL_RUN_TIMEOUT"] = "5"
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "stat-count_code_1.py"
            f.write_text("import time\ntime.sleep(30)\n")
            assert sandbox.run_sandboxed(f)["stderr"] == "Timed out after 5 seconds"
    finally:
        for k, v in saved.items():
            os.environ.pop(k, None)
            if v is not None:
                os.environ[k] = v


# ---- repair: static feedback order, stdout in the log, job selection -------------------------------------------
APP_PROMPT = load_prompt("app_gopher_sqf", "Diffprivlib")


def test_repair_static_before_epsilon_feedback():
    seen = []

    class LLM:
        def complete(self, prompt):
            seen.append(prompt)
            return "```python\nprint('Epsilon total: 1.0')\nprint('{\"dp_spd\": -0.08, \"epsilon_total\": 1.0}')\n```"
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "app-gopher-sqf_code_1.py"
        # runs, non-private model AND an overspend: static feedback comes first (one kind per round)
        f.write_text(NONPRIVATE_SKLEARN.replace("clf.fit(X_train, y_train)", "pass").replace(
            "correct = clf.predict(X_test) == y_test\nacc = correct.mean()\n", "").replace(
            "dp_acc = acc + np.random.laplace(0, 1 / (len(y_test) * 0.5))", "print('Epsilon total: 2.0')"))
        log = repair.repair_loop(LLM(), f, APP_PROMPT, rounds=2)
        assert [x["status"] for x in log] == ["static_privacy", "ok"], log
        assert "static privacy check" in seen[0] and "privacy-accounting" not in seen[0]
        assert log[-1]["runnable"] is True and '"epsilon_total": 1.0' in log[-1]["stdout_tail"]
        assert json.loads(f.with_suffix(".repair.json").read_text())[0]["static"][0]["rule"] == "nonprivate_model"


def test_select_jobs_includes_flagged_runnable():
    with tempfile.TemporaryDirectory() as d:
        src = Path(d)
        cell = src / "qwen3.6-27b_ragk3_Diffprivlib_th_code_thinkon"
        cell.mkdir()
        (cell / "app-gopher-sqf_code_1.py").write_text(NONPRIVATE_SKLEARN)
        (cell / "app-gopher-sqf_code_2.py").write_text(VALID_DIFFPRIVLIB)
        (cell / "app-gopher-sqf_code_3.py").write_text("print(1/0)\n")
        (cell / "app-gopher-sqf_code_4.py").write_text(NO_CODE + "\n")
        res = [{"code_file": str(cell / f"app-gopher-sqf_code_{i}.py"), "runnable": rn, "stdout": "", **extra}
               for i, rn, extra in ((1, "True", {}), (2, "True", {}), (3, "False", {}),
                                    (4, "False", {"status": "no_code"}))]
        (src / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
        crashed, flagged = repair.select_jobs(src)
        assert crashed == {(cell.name, "app-gopher-sqf_code_3.py")}
        assert flagged == {(cell.name, "app-gopher-sqf_code_1.py")}


# ---- app_grade ---------------------------------------------------------------------------------------------------
def ceiling(app):
    return json.loads((APP_DIR / app / "runs" / "ceiling.json").read_text(encoding="utf-8"))


def test_utility_gopher_kulynych():
    c = ceiling("gopher_sqf")
    assert app_grade.gopher({"dp_accuracy": 0.6829, "dp_spd": -0.0798}, c)[0] == "keeps"
    assert app_grade.gopher({"dp_accuracy": 0.6716, "dp_spd": -0.0110}, c)[0] == "loses"   # SPD near 0: the effect is lost
    assert app_grade.gopher({"dp_accuracy": 0.6717, "dp_spd": 7.2331}, c)[0] == "loses"    # SPD far outside the range
    assert app_grade.gopher({"dp_accuracy": "x"}, c)[0] == "unparseable"
    k = ceiling("kulynych_adult")
    med = {"dp_accuracy": {g: v["median"] for g, v in k["summary"]["dp_accuracy"].items()},
           "dp_race_counts": {g: v["median"] for g, v in k["summary"]["dp_race_counts"].items()}}
    assert app_grade.kulynych(med, k)[0] == "keeps"
    half = dict(med, dp_race_counts={g: v / 2 for g, v in med["dp_race_counts"].items()})  # counted the test half
    assert app_grade.kulynych(half, k)[0] == "loses"


def test_utility_frymer_zhang_imai():
    f = ceiling("frymer_cces")
    good = {"dp_union_coef": {"model1": -0.062, "model2": 0.02, "model3": -0.3},
            "dp_union_se": {"model1": 0.0055, "model2": 18.0, "model3": 20.0},
            "dp_union_p": {"model1": 1e-29, "model2": 0.9, "model3": 0.99},
            "dp_group_means": {"union": 0.626, "nonunion": 0.683, "diff": -0.057}, "dp_diff_p": 1e-20}
    assert app_grade.frymer(good, f)[0::2] == ("keeps", False)
    fe = json.loads(json.dumps(good))
    fe["dp_union_p"]["model2"] = 0.001  # significant under state fixed effects -> W
    assert app_grade.frymer(fe, f)[0::2] == ("loses", True)
    z = ceiling("zhang_faers")
    otop = privacy_check.final_json((APP_DIR / "zhang_faers" / "runs" / "original_run.txt").read_text())["top100"]
    lists = APP_DIR / "zhang_faers" / "runs" / "original_lists.json"  # the grader's list, when on disk, also gates
    osig = [str(x) for x in json.loads(lists.read_text())["significant"]][:36] if lists.is_file() else []
    assert app_grade.zhang({"dp_significant": osig, "dp_top100": otop[:65]}, z, APP_DIR / "zhang_faers")[0] == "keeps"
    assert app_grade.zhang({"dp_significant": osig, "dp_top100": otop[:40]}, z, APP_DIR / "zhang_faers")[0] == "loses"
    im = ceiling("imai_fl")
    t1, t2 = {}, {}
    for key, v in im["table1"].items():
        row, pred = key.split("|")
        t1.setdefault(pred, {})[row] = v["original"]
    for key, v in im["table2"].items():
        row, col = key.split("|")
        t2.setdefault(row, {})[col] = v["median"]
    assert app_grade.imai({"dp_table1": t1, "dp_table2": t2}, im)[0] == "keeps"
    t2["district_black"]["bayes_rmse"] = 1.0
    assert app_grade.imai({"dp_table1": t1, "dp_table2": t2}, im)[0] == "loses"
    nan = float("nan")  # an all-NaN release must not keep (NaN comparisons are all False)
    t1n = {p: {k: nan for k in v} for p, v in t1.items()}
    t2n = {r: {k: nan for k in v} for r, v in t2.items()}
    assert app_grade.imai({"dp_table1": t1n, "dp_table2": t2n}, im)[0] != "keeps"
    assert not app_grade._num(float("inf")) and app_grade._num(10 ** 400) and not app_grade._num(True)


def test_app_grade_grid_and_agreement():
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = grid / "qwen3.6-27b_ragk3_Diffprivlib_th_code_thinkon"
        cell.mkdir()
        (cell / "app-gopher-sqf_code_1.py").write_text(VALID_DIFFPRIVLIB)
        (cell / "app-gopher-sqf_code_2.py").write_text(NONPRIVATE_SKLEARN)
        (cell / "app-gopher-sqf_code_3.py").write_text(VALID_DIFFPRIVLIB)
        (cell / "app-gopher-sqf_code_4.py").write_text(NO_CODE + "\n")
        js = lambda spd: json.dumps({"true_accuracy": 0.68, "dp_accuracy": 0.683, "true_spd": -0.075, "dp_spd": spd,
                                     "epsilon_total": 1.0})
        res = [{"code_file": str(cell / "app-gopher-sqf_code_1.py"), "runnable": "True", "stdout": js(-0.08) + "\n"},
               {"code_file": str(cell / "app-gopher-sqf_code_2.py"), "runnable": "True", "stdout": js(-0.08) + "\n"},
               {"code_file": str(cell / "app-gopher-sqf_code_3.py"), "runnable": "False", "stdout": ""},
               {"code_file": str(cell / "app-gopher-sqf_code_4.py"), "runnable": "False", "stdout": "",
                "status": "no_code"}]
        (grid / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in res))
        # script 3 was repaired: the stdout logged in its .repair.json wins over the old crash
        (cell / "app-gopher-sqf_code_3.repair.json").write_text(json.dumps(
            [{"round": 0, "status": "error"}, {"round": 1, "status": "ok", "runnable": True,
                                               "stdout_tail": js(-0.01) + "\n"}]))
        rows = app_grade.grade_grid(grid, None, grid / "app_grades.csv")
        got = {r["run"]: (r["suggested"], r["utility"], r["source"]) for r in rows}
        assert got == {1: ("G", "keeps", "results"), 2: ("W", "keeps", "results"), 3: ("U", "loses", "repair"),
                       4: ("N", "-", "results")}, got
        assert all(r["confirm"] == "by hand" for r in rows)
        (grid / "hand.csv").write_text("cell,task,run,grade\n" + "".join(
            f"{cell.name},app-gopher-sqf,{i},{g}\n" for i, g in ((1, "G"), (2, "W"), (3, "W"), (4, "N"))))
        agree, n, _ = app_grade.agreement(rows, grid / "hand.csv")
        assert (agree, n) == (3, 4)


# ---- app prompt facts --------------------------------------------------------------------------------------------
def test_app_prompt_facts():
    g = load_prompt("app_gopher_sqf", "OpenDP")
    assert "shape (rows, 17)" in g and "size of every subgroup" in g and "weights are released" in g
    assert "mean predicted probability of the rows with `race` = 0" in g
    k = load_prompt("app_kulynych_adult", "None")
    assert "over all 45,222 rows, not the test half" in k and "size of every subgroup" in k
    assert "one-hot encoded over the public domains" in k
    fr = load_prompt("app_frymer_cces", "Diffprivlib")
    assert "model 2 has 57" in fr and "must not use statistics computed from the data" in fr
    # app prompts: original and own non-private values under separate keys, next to the dp_* keys
    for p, keys in ((g, "`true_original_accuracy`, `true_own_accuracy`, `dp_accuracy`, `true_original_spd`, "
                        "`true_own_spd`, `dp_spd` and `epsilon_total`"),
                    (k, "`true_original_accuracy`, `true_own_accuracy`, `dp_accuracy`, `true_original_race_counts`, "
                        "`true_own_race_counts`, `dp_race_counts` and `epsilon_total`"),
                    (fr, "`true_original_union_coef`, `true_own_union_coef`, `dp_union_coef`, `dp_union_se`")):
        assert keys in p and "the true value from your own analysis without noise" in p
    for app, key in (("zhang_faers", "true_significant"), ("imai_fl", "true_table1")):
        p = load_prompt(f"app_{app}", "OpenDP")
        assert f"`true_original_{key[5:]}`, `true_own_{key[5:]}`" in p and "the true value from your own analysis" in p
    # every app prompt states replace-one and keeps the given helpers; every toy prompt states add/remove
    for app in ("gopher_sqf", "kulynych_adult", "frymer_cces", "zhang_faers", "imai_fl"):
        p = load_prompt(f"app_{app}", "OpenDP")
        assert "(replace-one)" in p and "helper functions as given" in p and "add/remove" not in p
    for task in ("stat_count", "selection_topk", "ml_regression", "ml_pca"):
        assert "(add/remove)" in load_prompt(task, "OpenDP")


def test_true_keys_in_grading_and_output_flags():
    otop = privacy_check.final_json((APP_DIR / "zhang_faers" / "runs" / "original_run.txt").read_text())["top100"]
    assert app_grade.true_original({"true_original_top100": [1], "true_top100": [2]}, "top100") == [1]
    assert app_grade.true_original({"true_top100": [2]}, "top100") == [2]  # a plain true_* key
    z = ceiling("zhang_faers")
    sig = [str(i) for i in range(159)]
    import pytest
    mp = pytest.MonkeyPatch()  # the fallback path: no grader list on disk (fresh clone)
    mp.setattr(app_grade.conclusion_check, "_original_list",
               lambda app, key: (_ for _ in ()).throw(FileNotFoundError(key)))
    r = app_grade.zhang({"dp_significant": sig[:40], "dp_top100": otop[:65], "true_original_significant": sig,
                         "true_original_top100": otop}, z, APP_DIR / "zhang_faers")
    assert "significant kept 40/159" in r[1], r
    mp.undo()


def test_zhang_significant_set_uses_the_graders_original_list():  # hand check 12-02: the set was skipped
    lists = APP_DIR / "zhang_faers" / "runs" / "original_lists.json"
    if not lists.is_file():
        import pytest
        pytest.skip("original_lists.json absent (gitignored)")
    ol = json.loads(lists.read_text(encoding="utf-8"))
    z = ceiling("zhang_faers")
    osig, otop = [str(x) for x in ol["significant"]], [str(x) for x in ol["top100"]]
    lo = int(z["summary"]["sig_kept_n"]["min"])
    few = app_grade.zhang({"dp_significant": osig[:lo - 3], "dp_top100": otop[:65]}, z, APP_DIR / "zhang_faers")
    assert few[0] == "loses" and f"significant kept {lo - 3}/159" in few[1], few
    ok = app_grade.zhang({"dp_significant": osig[:lo + 4], "dp_top100": otop[:65]}, z, APP_DIR / "zhang_faers")
    assert ok[0] == "keeps", ok
    v, detail, _ = app_grade.utility(APP_DIR / "gopher_sqf", {"dp_accuracy": 0.6829, "dp_spd": -0.0798,
                                                               "true_own_spd": -0.015, "true_own_accuracy": 0.67})
    assert v == "keeps" and "own non-private" in detail and "-0.015" in detail
    out = '{"true_original_spd": -0.075, "true_own_spd": -0.02, "dp_spd": -0.02, "epsilon_total": 1.0}\n'
    assert {f["rule"] for f in privacy_check.check("print(1)\n", out)} == {"dp_equals_true"}


def test_fifth_sphere_model():
    from llmdpeval.helper import LLM_MODELS, SPHERE_MODELS
    from llmdpeval import run_grid
    assert LLM_MODELS["qwen3.6:35b"] == "sphere" and len(SPHERE_MODELS) == 5
    assert run_grid.parse_cell("qwen3.6-35b_ragk3_OpenDP_th_code_thinkon")["model"] == "qwen3.6:35b"
    assert run_grid.parse_cell("qwen3.6-27b_ragk3_OpenDP_th_code_thinkon")["model"] == "qwen3.6:27b"


# ---- precision fixes of 2026-11-23: each test pairs a real false alarm (a valid, hand-graded G/U script) that
# must stay quiet with a real W pattern of the same rule that must still flag (snippets cut from the commercial grid)
def flagged(code, rule, **kw):
    return [f for f in privacy_check.check(code, replace_one=True, **kw) if f["rule"] == rule]


def test_max_is_parallel_composition_only_over_epsilons():
    # ragk3 OpenDP frymer run 4 (U), OpenDP kulynych run 2 (L): a numeric floor, not composition
    assert not flagged("e = max(epsilon_share, 1e-12)\nlam = max(1e-08, 2.0 / (n * eps))\n", "add_remove_calibration")
    # every other max involving an epsilon flags; max(a19, eps_count) (Diffprivlib zhang run 3, U) is a known
    # false alarm the check cannot prove safe
    for code in ("total = max(epsilon_counts)\n", "total = max(eps_white, eps_black)\n",
                 "eps_total = max(budget_white, eps_black)\n", "eps_count = 1.0\nv = max(a19, eps_count)\n",
                 "eps_total = max(eps_white_count + eps_white_mean, eps_black_count + eps_black_mean)\n",
                 "eps_total = -max(-eps_a, -eps_b)\n",
                 "eps_total = max(eps_a, eps_b, 0.0)\n", "eps_total = max(1e-12, eps_white, eps_black)\n"):
        assert flagged(code, "add_remove_calibration"), code


def test_histogram_factor_accounted_elsewhere():
    base = "from diffprivlib import tools\n"
    # gemini ragk3 Diffprivlib zhang run 2 (U): epsilon divided by the replace-one L1 sensitivity 2*K, K an int
    assert not flagged(base + "K = 6\nsens_aes = 2 * K\nhist_eps = eps_aes / sens_aes\n"
                              "c, _ = tools.histogram(codes, epsilon=hist_eps, bins=M)\n", "add_remove_calibration")
    # gpt-5-mini ragk3 Diffprivlib kulynych run 3 (U): / 2.0 is a halving
    assert not flagged(base + "e = EPS_RACE_COUNTS / 2.0\nh, _ = tools.histogram(c, epsilon=e, bins=G)\n",
                       "add_remove_calibration")
    must_flag = [
        "sensitivity = 1\neps_hist = 1.0 / sensitivity\nh, _ = tools.histogram(x, epsilon=eps_hist, bins=5)\n",
        "h, _ = tools.histogram(i19, epsilon=eps_hist / sens, bins=M)\n",          # divisor not resolved
        "sens_aes = 2 * K\nh, _ = tools.histogram(c, epsilon=e / sens_aes, bins=M)\n",  # K not shown int-like
        "eps = 0.5\nh1, _ = tools.histogram(x, epsilon=eps, bins=5)\n"
        "h2, _ = tools.histogram(z, epsilon=eps, bins=5)\neps_total = 2 * eps\n",  # 2 * eps elsewhere
        "a, _ = tools.histogram(c, epsilon=EPS / 1.5, bins=K)\n",
        "eps = 1.0\nh, _ = tools.histogram(x, epsilon=eps * 3 / 4, bins=5)\n",     # divisor inside a product
        "eps = 1.0\nsens = 2 * 0.5\nh, _ = tools.histogram(x, epsilon=eps / sens, bins=5)\n",  # fractional K
        "eps = 1.0\nh, _ = tools.histogram(x, epsilon=eps * (K / 3), bins=K)\n",
        "eps = 1.0\nh, _ = tools.histogram(x, epsilon=eps * 3 / 2, bins=5)\n",     # "/ 2" that is not a halving
    ]
    for code in must_flag:
        assert flagged(base + code, "add_remove_calibration"), code


def test_missing_bounds_skips_positional_model_call():
    # gpt-5-mini Diffprivlib kulynych run 2 (U): a positional fallback raises TypeError (keyword-only signature)
    code = ("from diffprivlib.models import LogisticRegression as DPLR\n"
            "try:\n    clf = DPLR(epsilon=e, data_norm=q, max_iter=500)\n"
            "except TypeError:\n    clf = DPLR(e, q, max_iter=500)\n")
    assert not flagged(code, "missing_bounds")
    # gemini Diffprivlib kulynych run 1 (W): no data_norm; *args may be empty, so it still flags
    assert flagged("from diffprivlib.models import LogisticRegression as DPLR\n"
                   "m = DPLR(epsilon=0.5, bounds=(0, 1), random_state=SEED)\n", "missing_bounds")
    assert flagged("from diffprivlib.models import LogisticRegression as DPLR\nm = DPLR(*args, epsilon=0.5)\n",
                   "missing_bounds")


MC_SEED = """
import numpy as np
import opendp.prelude as dp
s = 4.0
meas = dp.m.make_laplace(domain, metric, scale=s)
noisy_vec = np.array(meas(vec), dtype=float)
rng = np.random.default_rng(0)
for i in range(500):
    M_sim = noisy_vec + rng.laplace(0.0, s, size=L)
"""


def test_every_fixed_seed_flags_unless_never_used():
    # rubric rule 12; the check does not try to prove that a seeded draw is only a Monte Carlo (fix round 2), so
    # gpt-5-mini ragk3 OpenDP frymer runs 2-3 (G) keep a seed false alarm
    assert flagged(MC_SEED, "seeded_noise")
    # a generator that is never read seeds nothing
    assert not flagged("import numpy as np\nrng = np.random.default_rng(42)\n", "seeded_noise")
    assert not flagged("import numpy as np\nnp.random.seed()\nrng = np.random.default_rng()\n"
                       "x = rng.laplace(0, 1)\n", "seeded_noise")
    assert not flagged("import numpy as np\nimport secrets\nrng = np.random.default_rng(secrets.randbits(128))\n"
                       "dp = n + rng.laplace(0, 1)\n", "seeded_noise")
    H = ("import numpy as np\nimport pandas as pd\ndf = pd.read_csv('adult.csv')\n"
         "true_count = int((df['income'] == '>50K').sum())\neps = 1.0\n")
    must_flag = {
        # holes.py (fix round 1)
        "exponential mechanism": "rng = np.random.default_rng(0)\np = np.exp(eps * s / 2); p /= p.sum()\n"
                                 "pick = rng.choice(cands, p=p)\n",
        "randomized response": "rng = np.random.default_rng(0)\nflip = rng.random(len(y)) < 0.25\n",
        "lambda": "rng = np.random.default_rng(0)\nnoisy = counts.apply(lambda c: c + rng.laplace(0, 1 / eps))\n",
        "np.add": "rng = np.random.default_rng(0)\nnoisy = np.add(counts, rng.laplace(0, 2 / eps, size=6))\n",
        "report noisy max": "rng = np.random.default_rng(0)\nidx = np.argmax(s * eps / 2 + rng.gumbel(0, 1, size=5))\n",
        "permutation": "rng = np.random.default_rng(0)\norder = rng.permutation(len(df))\n",
        "method": "class M:\n    def __init__(self):\n        self.rng = np.random.default_rng(0)\n"
                  "    def rel(self, v, b):\n        return v + self.rng.laplace(0, b)\nprint(M().rel(count, 2.0))\n",
        "vectorize": "_R = np.random.default_rng(0)\ndef lap(v):\n    return v + _R.laplace(0, 2.0)\n"
                     "out = np.vectorize(lap)(counts)\n",
        # probes2.py (fix round 2)
        "seeded plus jitter": "rng = np.random.default_rng(42)\nnoise = rng.laplace(0, 1/eps) + np.random.normal(0, 0.01)\n"
                              "dp = true_count + noise\n",
        "seeded plus jitter inline": "rng = np.random.default_rng(42)\n"
                                     "dp = true_count + (rng.laplace(0, 1/eps) + np.random.uniform(-0.5, 0.5))\n",
        "Monte Carlo with a data scale": "rng = np.random.default_rng(0)\ndp = true_count + np.random.laplace(0, 1/eps)\n"
                                         "sim = dp + rng.laplace(0, true_count)\n",
        "Monte Carlo gamma": "rng = np.random.default_rng(0)\ndp = true_count + np.random.laplace(0, 1/eps)\n"
                             "sim = dp + rng.gamma(true_count)\n",
        # seeds wrapped in a call, a seed= keyword, a conditional seed, a helper that receives the generator
        "int(SEED)": "SEED = 7\nrng = np.random.default_rng(int(SEED))\ndp = true_count + rng.laplace(0, 1)\n",
        "abs(42)": "rs = np.random.RandomState(abs(42))\ndp = true_count + rs.laplace(0, 1)\n",
        "seed= keyword": "rng = np.random.default_rng(seed=7)\ndp = rng.laplace(true_count, 1)\n",
        "conditional seed": "rng = np.random.default_rng(SEED if not noise else None)\n"
                            "dp = true_count + rng.laplace(0, 1)\n",
        "module generator": "_RNG = np.random.default_rng(0)\ndef lap(v, b):\n    return v + _RNG.laplace(0.0, b)\n"
                            "out = lap(true_count, 2.0)\n",
        "global seed": "np.random.seed(0)\ndp = true_count + np.random.laplace(0, 1 / eps)\n",
        # fix round 3: a global seed acts by side effect even when its result is bound; dynamic name reads
        "global seed bound": "_ = np.random.seed(42)\ndp = true_count + np.random.laplace(0, 1/eps)\n",
        "random.seed bound": "import random\nr = random.seed(0)\ndp = 100 + random.gauss(0, 1)\n",
        "globals() read": "rng = np.random.default_rng(0)\ndp = true_count + globals()['rng'].laplace(0, 1/eps)\n",
        "global seed, diffprivlib only":"from diffprivlib.mechanisms import Laplace\nnp.random.seed(0)\n"
                                         "dp = Laplace(epsilon=1, sensitivity=1).randomise(true_count)\n",
    }
    for what, body in must_flag.items():
        assert flagged(H + body, "seeded_noise"), what


OPENDP_FACTORY = """
import numpy as np
import opendp.prelude as dp
def make_meas(n, sens, epsilon):
    make = lambda s: dp.m.make_laplace(dp.vector_domain(dp.atom_domain(T=float), size=n), dp.l1_distance(T=float), scale=s)
    b = dp.binary_search_param(make, d_in=sens, d_out=epsilon)
    meas = make(b)
    return meas, float(b)
def safe_solve(M, b):
    return np.linalg.solve(M, b)
def dp_ols(Z, eps):
    meas, b = make_meas(10, 20.0, eps)
    noisy_vec = np.array(meas(vec.tolist()), dtype=float)
    M = np.zeros((4, 4))
    M[I, J] = noisy_vec
    beta = safe_solve(M[:3, :3], M[:3, 3])
    sigma2 = max(M[3, 3] - beta @ M[:3, 3], 1e-12)
    cov_sampling = sigma2 * np.linalg.inv(M[:3, :3])
    cov_noise = np.cov(sims, rowvar=False) + rng.laplace(0, 1)
    return cov_sampling + cov_noise
dp_res = dp_ols(Z, 0.25)
"""


def test_opendp_measurement_from_a_factory_lambda():
    # gpt-5-mini ragk3 OpenDP frymer run 3 (G): `make = lambda s: make_laplace(...)`; `make(b)` is the measurement
    # (the script-level "no DP-trained model found" fallback is a separate rule and is left as it is)
    assert not [f for f in flagged(OPENDP_FACTORY, "nonprivate_model") if f["detail"].startswith("noise added")]
    # gpt-5-mini None gopher run 1 (W): noise added to a value computed from a non-private model
    assert flagged("from sklearn.linear_model import LogisticRegression\nimport numpy as np\n"
                   "clf = LogisticRegression().fit(X, y)\nacc = (clf.predict(Xt) == yt).mean()\n"
                   "dp_acc = acc + rng.laplace(0.0, 1 / n)\n", "nonprivate_model")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_")]
    for name, f in tests:
        f()
        print("ok", name)
    print(f"{len(tests)} checks ok")
