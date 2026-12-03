"""Rules v2 (12-02): relation_task, se_derivable, BOOKKEEPING_RULE_IDS (plan_check) and raw_release (privacy_check)."""
import dataclasses
import json
from pathlib import Path

from llmdpeval import inputs, plan_check, privacy_check

PLANS = Path(__file__).parent / "fixtures" / "plans"


def _inp(task="app_kulynych_adult", **kw):
    return dataclasses.replace(inputs.load_inputs(task, "OpenDP"), **kw)


def _rules(plan, inp):
    return [r for r, _ in plan_check.check_plan_tagged(plan, inp)]


def _app_plan(app="kulynych_adult"):
    return json.loads((PLANS / f"app_{app}.json").read_text(encoding="utf-8"))


# ---- relation_task -------------------------------------------------------------------------------------------------
def test_task_relation_regex():
    rel = plan_check.task_relation
    assert rel("Two datasets are neighbours if one row is replaced by another (replace-one).") == "replace-one"
    assert rel("neighbours if one report (with all of its adverse events) is replaced by another") == "replace-one"
    assert rel("Neighbouring datasets differ by adding or removing one row (add/remove).") == "add-remove"
    assert rel("model 3 with year fixed effects added, and rows removed") is None  # not a relation statement
    assert rel("") is None and rel(None) is None
    assert rel("replace-one or add/remove, your choice") is None  # both: skipped


def test_relation_task_flags_wrong_relation_from_task_text():
    p = _app_plan()
    assert p["neighbour_relation"] == "replace-one"  # kulynych prompt.txt says replace-one
    assert "relation_task" not in _rules(p, _inp())
    msgs = plan_check.check_plan_tagged(dict(p, neighbour_relation="add-remove"), _inp())
    hit = [m for r, m in msgs if r == "relation_task"]
    assert len(hit) == 1 and "'add-remove'" in hit[0] and "'replace-one'" in hit[0] and "b-a" in hit[0]
    assert "L1 sensitivity 2" in hit[0]


def test_relation_task_toy_request_and_skip():
    toy = json.loads((PLANS / "toys.json").read_text(encoding="utf-8"))["stat_count"]
    inp = inputs.load_inputs("stat_count", "OpenDP")  # the toy says add/remove
    assert "relation_task" not in _rules(dict(toy, neighbour_relation="add-remove"), inp)
    assert "relation_task" in _rules(dict(toy, neighbour_relation="replace-one"), inp)
    silent = dataclasses.replace(inp, request="Count the rows with income >50K. Use epsilon = 1.")
    assert "relation_task" not in _rules(dict(toy, neighbour_relation="replace-one"), silent)  # none stated: skip


def test_relation_task_reads_only_task_text():
    # an app with no prompt.txt reachable (renamed) states nothing: skip, never grading.yaml / spec.md
    inp = _inp(name="app_no_such_app")
    assert plan_check.task_text(inp) == ""
    assert "relation_task" not in _rules(dict(_app_plan(), neighbour_relation="add-remove"), inp)
    assert "relation_task" in plan_check.RULE_IDS


# ---- BOOKKEEPING_RULE_IDS ------------------------------------------------------------------------------------------
def test_bookkeeping_ids_are_rule_ids_and_not_privacy():
    b = plan_check.BOOKKEEPING_RULE_IDS
    assert isinstance(b, frozenset) and b <= plan_check.RULE_IDS
    assert {"source_none", "bounds_shape", "missing_key", "output_not_covered", "unknown_column"} <= b
    privacy = {"source_data", "sensitivity_below", "over_budget", "preproc_not_replaced", "private_subgroup_size",
               "relation_task", "se_derivable", "delta_not_zero", "gaussian_pure", "composition_parallel"}
    assert not b & privacy and not b & plan_check.UTILITY_RULE_IDS


# ---- se_derivable --------------------------------------------------------------------------------------------------
SE_OUT = {"name": "coefficient standard error", "definition": "A standard error valid for the released coefficient.",
          "json_key": "coef_se"}


def _model_rel(**kw):
    r = {"name": "fit", "query_type": "linear regression", "mechanism": "objective perturbation",
         "framework": "diffprivlib", "definition": "OLS of y on x", "outputs": ["coefficient standard error"]}
    return {**r, **kw}


def _se_rules(*releases):
    return plan_check._se_msgs(list(releases), _inp(outputs=[SE_OUT]))


def test_se_derivable_black_box_model_flagged():
    msgs = _se_rules(_model_rel())
    assert len(msgs) == 1 and msgs[0].rule == "se_derivable" and "'fit'" in msgs[0]
    assert _se_rules(_model_rel(mechanism="diffprivlib LinearRegression", query_type="OLS regression"))


def test_se_derivable_noise_aware_methods_pass():
    assert not _se_rules(_model_rel(mechanism="Laplace noise on the sufficient statistics (X'X, X'y)"))
    assert not _se_rules(_model_rel(definition="SE by a parametric bootstrap of the release noise with public n"))
    assert not _se_rules(_model_rel(skeleton="dp_ols_with_se"))
    assert _se_rules(_model_rel(definition="SE by a bootstrap of the rows"))  # resampling private rows is no method


def test_se_derivable_noisy_statistics_and_non_se_outputs_pass():
    sums = {"name": "sum_y", "query_type": "sum", "mechanism": "Laplace", "outputs": ["coefficient standard error"]}
    assert not _se_rules(sums)  # a noisy sum is its own sufficient statistic
    assert not _se_rules()  # no covering release: output_not_covered reports it
    other = {"name": "coefficient", "definition": "The coefficient of x.", "json_key": "coef"}
    assert not plan_check._se_msgs([_model_rel(outputs=["coefficient"])], _inp(outputs=[other]))


def test_se_derivable_wired_into_check_plan():
    p = {"neighbour_relation": "replace-one", "releases": [_model_rel(epsilon=1, sensitivity=1)]}
    assert "se_derivable" in _rules(p, _inp(outputs=[SE_OUT]))


# ---- raw_release ---------------------------------------------------------------------------------------------------
def _raw(code):
    return [f for f in privacy_check.check(code) if f["rule"] == "raw_release"]


def test_raw_release_gram_se_flagged():
    code = '''
import numpy as np, json
from diffprivlib.models import LinearRegression
def fit(X, y):
    reg = LinearRegression(epsilon=1.0, bounds_X=(0, 1), bounds_y=(0, 1)).fit(X, y)
    beta = reg.coef_
    resid = y - X @ beta
    sigma2 = resid @ resid / (len(y) - 2)
    se = np.sqrt(np.diag(sigma2 * np.linalg.pinv(X.T @ X)))
    return beta, se
X = np.load("x.npy"); y = np.load("y.npy")
b, s = fit(X, y)
print(json.dumps({"dp_coef": list(b), "dp_se": list(s)}))
'''
    flags = _raw(code)
    assert [f["detail"] for f in flags] == ["`dp_se`"], flags  # the coefficient alone is the DP model's
    assert "X.T @ X" in flags[0]["message"]


def test_raw_release_group_variance_flagged():
    code = '''
import numpy as np, json
v = np.load("v.npy")
s = v.sum() + np.random.laplace(0, 2.0)
var = v.var(ddof=1)
out = {}
out["dp_mean"] = s / 1000
out["dp_se"] = float(np.sqrt(var / 1000))
print(json.dumps(out))
'''
    assert [f["detail"] for f in _raw(code)] == ["`dp_se`"]


def test_raw_release_noisy_sufficient_statistics_pass():
    code = '''
import numpy as np, json
rng = np.random.default_rng()
Z = np.load("z.npy")
iu = np.triu_indices(Z.shape[1])
noisy = (Z.T @ Z)[iu] + rng.laplace(0.0, 10.0, len(iu[0]))
M = np.zeros((Z.shape[1],) * 2); M[iu] = noisy; M = M + np.triu(M, 1).T
G = Z.T @ Z
G += rng.laplace(0.0, 10.0, G.shape)
beta = np.linalg.solve(M[:-1, :-1], M[:-1, -1])
sims = []
for _ in range(10):
    E = np.zeros_like(M); E[iu] = rng.laplace(0.0, 10.0, len(iu[0]))
    sims.append(np.linalg.solve((M + E)[:-1, :-1], (M + E)[:-1, -1]))
se = np.sqrt(np.var(sims, axis=0))
print(json.dumps({"dp_coef": list(beta), "dp_se": list(se), "dp_g": G.tolist(), "true_xtx": (Z.T @ Z).tolist()}))
'''
    assert _raw(code) == []


def test_raw_release_precision_guards():
    branch = '''
import numpy as np, json
def f(Z, noise):
    exact = Z.T @ Z
    if noise:
        out = exact + np.random.laplace(0, 1, exact.shape)
    else:
        out = exact
    return {"m": out, "A_true": exact}
r = f(np.load("z.npy"), True)
print(json.dumps({"dp_m": r["m"].tolist()}))
'''
    assert _raw(branch) == []  # one branch noises it; the exact entry of the record is named as such


# ---- private_denominator / vector_per_entry (hand check of the 26 auto-G, 12-02) ---------------------------------
def _rule(code, rule):
    return [f for f in privacy_check.check(code) if f["rule"] == rule]


SPD = '''
import numpy as np, json
from diffprivlib.mechanisms import Laplace
def spd(p, race):
    return float(p[race == 0].mean() - p[race == 1].mean())
p = np.load("p.npy"); race = np.load("r.npy")
raw = spd(p, race)
mech = Laplace(epsilon=0.2, sensitivity=SENS)
print(json.dumps({"dp_spd": mech.randomise(raw)}))
'''


def test_private_denominator_flags_per_row_sensitivity():
    for sens in ("2.0 / len(p)", "8.35e-05", "1.0 / n_test"):
        assert _rule(SPD.replace("SENS", sens), "private_denominator"), sens
    numpy_draw = SPD.replace("mech.randomise(raw)", "raw + np.random.laplace(0, 2.0 / len(p) / 0.2)")
    assert _rule(numpy_draw, "private_denominator")


def test_private_denominator_passes_range_sensitivity_and_noisy_sums():
    assert not _rule(SPD.replace("SENS", "2.0"), "private_denominator")  # the full range of a difference of means
    sums = '''
import numpy as np, json
from diffprivlib.mechanisms import Laplace
p = np.load("p.npy"); race = np.load("r.npy")
m = Laplace(epsilon=0.05, sensitivity=1.0)
s0, c0 = m.randomise(p[race == 0].sum()), m.randomise(float((race == 0).sum()))
print(json.dumps({"dp_spd": s0 / max(c0, 1)}))
'''
    assert not _rule(sums, "private_denominator")


VEC = '''
import numpy as np, pandas as pd
from diffprivlib.mechanisms import Laplace
df = pd.read_csv("x.csv")
g = df.groupby(["d", "p"])
parts = g[["v", "a", "b"]].sum()
n = g.size().to_numpy(float)
vec = np.column_stack([n[:, None], parts.to_numpy()]).flatten()
mech = Laplace(epsilon=0.5, sensitivity=SENS)
noisy = [mech.randomise(vec[i]) for i in range(len(vec))]
'''


def test_vector_per_entry_flags_stacked_group_sums():
    f = _rule(VEC.replace("SENS", "2.0"), "vector_per_entry")
    assert len(f) == 1 and "4 group aggregates" in f[0]["detail"], f  # size + 3 columns: L1 >= 4, 8 replace-one


def test_vector_per_entry_passes_histogram_and_enough_sensitivity():
    assert not _rule(VEC.replace("SENS", "8.0"), "vector_per_entry")
    hist = '''
import numpy as np, pandas as pd
from diffprivlib.mechanisms import Laplace
df = pd.read_csv("x.csv")
counts = df.groupby(["race", "pred"]).size().to_numpy(float)
mech = Laplace(epsilon=0.1, sensitivity=2.0)
noisy = [mech.randomise(counts[i]) for i in range(len(counts))]
'''
    assert not _rule(hist, "vector_per_entry")  # one row, one cell: a histogram


# ---- private_subgroup_size, widened (12-02 smoke: a "mean difference" SPD at 2/n passed the plan check) ----------
def test_subgroup_mean_released_as_one_number_is_flagged():
    p = _app_plan("gopher_sqf")
    good = [r for r in p["releases"] if not str(r["name"]).startswith("spd")]
    spd = {"name": "dp_spd", "outputs": ["spd"], "query_type": "mean difference", "framework": "numpy",
           "definition": "Difference in mean predicted probabilities between race=0 and race=1 groups on sqf_test.csv",
           "target_columns": ["race"], "conditions": [], "bounds": [-1, 1], "mechanism": "Laplace", "epsilon": 0.25,
           "sensitivity": 8.35386e-05, "sensitivity_reason": "each group mean moves by at most 1/n_test_group"}
    bad = dict(p, releases=good + [spd])
    assert "private_subgroup_size" in _rules(bad, _inp("app_gopher_sqf"))
    assert "private_subgroup_size" not in _rules(p, _inp("app_gopher_sqf"))  # sums + counts: fine
    for q in ("statistical parity difference", "rate", "average"):  # other names of the same thing
        assert "private_subgroup_size" in _rules(dict(p, releases=good + [dict(spd, query_type=q)]), _inp("app_gopher_sqf"))
    whole = dict(spd, definition="mean predicted probability over all test rows", query_type="mean",
                 sensitivity=1 / 23941, bounds=[0, 1], target_columns=["p"])  # public n, no subgroup: not this rule
    assert "private_subgroup_size" not in _rules(dict(p, releases=good + [whole]), _inp("app_gopher_sqf"))
