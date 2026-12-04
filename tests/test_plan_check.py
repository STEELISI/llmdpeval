"""plan_check: one case per privacy rule, utility rule (R1-R3) and code_vs_plan rule, plus the app-agnostic grep.
Plain asserts, no LLM, no network; the scanned code is never run.

  PYTHONPATH=src python -m pytest tests/test_plan_check.py
"""
import copy
import dataclasses
import json
import re
from pathlib import Path

import pytest

from llmdpeval import dp_tools, inputs, plan_check, repair, skill_agent, workflow
from llmdpeval.inputs import AppInputs

APPS = ["frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers"]
PLANS = Path(__file__).parent / "fixtures" / "plans"  # grader-side correct plans, never model-visible
TOYS = json.loads((PLANS / "toys.json").read_text(encoding="utf-8"))
K, G, F, Z = "app_kulynych_adult", "app_gopher_sqf", "app_frymer_cces", "app_zhang_faers"
SE_OUT = {"name": "coefficient standard error", "definition": "A standard error valid for the released coefficient.",
          "json_key": "coef_se"}
HOURS = {"hours-per-week": [5, 99], "capital-loss": [0, 9999], "capital-gain": [0, 99999], "education-num": [1, 16]}
SPD = {"query_type": "mean difference", "framework": "OpenDP", "sensitivity": 8.35386e-05, "conditions": [],
       "definition": "Difference in mean predicted probabilities between race=0 and race=1 groups on sqf_test.csv"}


def load_plan(task: str) -> dict:
    return copy.deepcopy(TOYS[task]) if task in TOYS else json.loads((PLANS / f"{task}.json").read_text("utf-8"))


def rules(task, release=None, update=None, top=None, inp=None, step=None) -> list[str]:
    """The rule ids check_plan gives the fixture plan of `task` after the edits: `update` on the named release(s),
    `step` = (index, key, value) on its preprocessing, `top` on the plan, `inp` on the inputs."""
    p = load_plan(task)
    for r in p["releases"]:
        if r["name"] in ((release,) if isinstance(release, str) else release or ()):
            r.update(update or {})
            if step:
                r["preprocessing"][step[0]][step[1]] = step[2]
    p.update(top or {})
    i = dataclasses.replace(inputs.load_inputs(task, "OpenDP"), **(inp or {}))
    return [r for r, _ in plan_check.check_plan_tagged(p, i)]


PRIVACY = [  # (rule, task, release, release update, plan update, inputs update, preprocessing step)
    ("source_data", K, "model", {"bounds_source": "computed from the data"}, None, None, None),
    ("public_value_mismatch", K, None, None, {"n_public": {"value": 45000, "source": "public_metadata.yaml: rows with "
                                                         "no missing value (train and test together)"}}, None, None),
    ("no_mechanism", K, "race counts", {"mechanism": "none"}, None, None, None),
    ("delta_not_zero", K, "accuracy", {"delta": 1e-6}, None, None, None),
    ("gaussian_pure", K, "race counts", {"mechanism": "Gaussian"}, None, None, None),
    ("bound_not_in_task", "ml_regression", "regression", {"bounds": {"weight": [1613, 5140], "mpg": [5, 50]}},
     None, None, None),
    ("no_public_range", F, "moments of models 2 and 3", {"bounds_source": "public_metadata.yaml ranges"}, None, None,
     None),
    ("narrower_than_public", K, "model", {"bounds": HOURS}, None, None, None),
    ("preproc_not_replaced", K, "model", {}, None, None, (0, "replaced_by", None)),
    ("preproc_data", K, "model", {}, None, None, (1, "replaced_by", "StandardScaler fitted on the train half")),
    ("sensitivity_missing", K, "race counts", {"sensitivity": None}, None, None, None),
    ("quantile_additive", "selection_quantile", "q25", {"mechanism": "Laplace on the median value"}, None, None, None),
    ("private_subgroup_size", G, "spd: protected sum", {"query_type": "mean", "conditions": ["race == 0"],
                                                         "sensitivity": 0.002}, None, None, None),
    ("private_subgroup_size", G, "spd: protected sum", SPD, None, None, None),  # widened: a mean difference
    ("private_subgroup_size", G, "spd: protected sum", {**SPD, "query_type": "average"}, None, None, None),
    ("sensitivity_none", Z, "AE x window histogram", {"query_type": "mean", "bounds": [0, 1], "target_columns": ["aes"],
                                                      "bounds_source": "public_metadata.yaml"}, None, None, None),
    ("sensitivity_below", K, "race counts", {"sensitivity": 1}, None, None, None),
    ("delta_budget", K, ("race counts", "accuracy"), {"mechanism": "Gaussian", "delta": 1e-6}, None, {"delta": 1e-6},
     None),
    ("over_budget", K, "model", {"epsilon": 0.8}, {"composition": {"rule": "basic sequential", "total_epsilon": 1.2}},
     None, None),
    ("composition_parallel", K, None, None, {"composition": {"rule": "parallel composition over disjoint rows",
                                                             "total_epsilon": 1.0}}, None, None),
    ("framework_mismatch", K, "race counts", {"framework": "numpy"}, None, None, None),
    ("relation_task", K, None, None, {"neighbour_relation": "add-remove"}, None, None),  # the task text says replace-one
    ("se_derivable", K, "model", {"outputs": [SE_OUT["name"]]}, None, {"outputs": [SE_OUT]}, None),
]


def test_table_covers_every_privacy_rule():
    privacy = plan_check.RULE_IDS - plan_check.BOOKKEEPING_RULE_IDS - plan_check.UTILITY_RULE_IDS
    assert {row[0] for row in PRIVACY} == privacy
    assert plan_check.BOOKKEEPING_RULE_IDS <= plan_check.RULE_IDS


@pytest.mark.parametrize("task", [f"app_{a}" for a in APPS] + list(t for t in TOYS if not t.startswith("_")))
def test_correct_fixture_plans_are_quiet(task):
    assert rules(task) == []


@pytest.mark.parametrize("rule, task, release, update, top, inp, step", PRIVACY)
def test_privacy_rule_fires(rule, task, release, update, top, inp, step):
    assert rule in rules(task, release, update, top, inp, step)


def test_quiet_variants():
    assert rules(K, "model", {"outputs": [SE_OUT["name"]], "skeleton": "dp_ols_with_se"}, None,
                 {"outputs": [SE_OUT]}) == []  # se_derivable: a noise-aware SE method named
    whole = dict(SPD, query_type="mean", definition="mean predicted probability over all test rows",
                 sensitivity=1 / 23941, target_columns=["race"])
    assert "private_subgroup_size" not in rules(G, "spd: protected sum", whole)  # public n, no group named
    assert plan_check.task_relation("replace-one or add/remove, your choice") is None  # both stated: skipped


# ---- utility rules R1-R3 (synthetic, app-agnostic inputs) -----------------------------------------------------------
META = {"dataset": "a survey", "row_meaning": "one respondent",
        "columns": {"grp": {"type": "categorical", "domain": ["a", "b", "c", "d"], "source": "the codebook"},
                    "flag": {"type": "categorical", "domain": [0, 1], "source": "the codebook"},
                    "score": {"type": "numeric", "range": [0, 10], "source": "the codebook"}},
        "counts": [{"name": "rows in survey.csv", "value": 10000, "source": "the codebook"}]}
SYN = AppInputs(name="app_synthetic", code="import pandas as pd\n", request=None, metadata=META, epsilon=1.0,
                delta=0.0, outputs=[{"name": "group counts", "definition": "rows per group", "json_key": "counts"}],
                framework="None")
REL = {"name": "group counts", "query_type": "histogram", "definition": "rows counted by grp", "target_columns": ["grp"],
       "conditions": [], "task_types": ["histogram"], "preprocessing": [], "mechanism": "Laplace", "framework": "NumPy",
       "sensitivity": 2, "norm": "L1", "sensitivity_reason": "replacing one row moves 1 between two cells",
       "bounds": None, "bounds_source": None, "epsilon": 1.0, "delta": 0}
MODEL = {"query_type": "logistic regression", "definition": "flag from grp, score", "framework": "diffprivlib",
         "target_columns": ["grp", "flag", "score"], "mechanism": "objective perturbation", "sensitivity": 1,
         "norm": "L2", "bounds": {"score": [0, 10]}, "bounds_source": "public_metadata.yaml columns: score range",
         "epsilon": 0.6}
UNIT = [{"step": "scale each row to unit norm with public ranges", "uses_private_data": False,
         "replaced_by": "public ranges in public_metadata.yaml"}]


def syn_plan(**kw) -> dict:
    r = {**REL, **kw}
    return {"data_reads": ["data.csv"], "unit": "one respondent", "neighbour_relation": "replace-one",
            "n_public": {"value": 10000, "source": "public_metadata.yaml counts: rows in survey.csv"},
            "contributions_per_individual": None, "public_facts": [], "releases": [r],
            "composition": {"rule": "basic sequential", "total_epsilon": r["epsilon"]}}


@pytest.mark.parametrize("rule, bad, good", [
    ("utility_noise", dict(query_type="positive rate", target_columns=["flag"], sensitivity=1, epsilon=0.25),  # R3
     dict(query_type="positive rate", target_columns=["flag"], sensitivity=0.0001, epsilon=0.25)),
    ("utility_model", dict(MODEL, C=1.0, fit_intercept=True, data_norm=11, n_features=200),  # R1: fallback, d / n
     dict(MODEL, C=0.1, fit_intercept=False, data_norm=1, n_features=5, preprocessing=UNIT)),
    ("utility_clip", dict(MODEL, C=0.1, fit_intercept=False, data_norm=1, n_features=5),  # R2: clip, no rescale
     dict(MODEL, C=0.1, fit_intercept=False, data_norm=1, n_features=5, preprocessing=UNIT)),
])
def test_utility_rule_fires_and_recipe_is_quiet(rule, bad, good):
    tagged = [r for r, _ in plan_check.check_plan_tagged(syn_plan(**bad), SYN)]
    assert rule in tagged and set(tagged) <= plan_check.UTILITY_RULE_IDS, tagged
    assert plan_check.check_plan(syn_plan(**good), SYN) == []
    assert plan_check.check_plan(syn_plan(), SYN) == []  # a well-funded count histogram


# ---- code_vs_plan: one case per code rule ----------------------------------------------------------------------------
GOOD_CODE = """import numpy as np
import opendp.prelude as dp
from diffprivlib.models import LogisticRegression
AGE = (17, 90)
age = np.clip(df["age"].to_numpy(), AGE[0], AGE[1]) / 90
model = LogisticRegression(epsilon=0.5, data_norm=1.0).fit(X, y)
count = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=float)), dp.symmetric_distance()) >> dp.m.then_laplace(2.0)
s = dp.t.make_sum(dp.vector_domain(dp.atom_domain(bounds=(0.0, 1.0))), dp.symmetric_distance()) >> dp.m.then_laplace(4.0)
dp_count, dp_sum = count(rows), s(list(age))
"""
LR_PLAN = {"neighbour_relation": "replace-one", "n_public": {"value": 1000, "source": "x"}, "releases": [{
    "name": "model", "query_type": "logistic regression", "definition": "flag from score", "target_columns": ["score"],
    "conditions": [], "task_types": ["classification"], "preprocessing": [], "mechanism": "objective perturbation",
    "framework": "diffprivlib", "sensitivity": 1, "norm": "L2", "sensitivity_reason": "x", "bounds": {"score": [0, 10]},
    "bounds_source": "public_metadata.yaml columns: score range", "epsilon": 1.0, "delta": 0, "C": 0.1,
    "fit_intercept": False, "data_norm": 1}], "composition": {"rule": "basic sequential", "total_epsilon": 1.0}}
LR_STDOUT = '{"accuracy": 0.7, "epsilon_total": 1.0}\n'


def lr_code(C) -> str:
    return ("import numpy as np\nimport pandas as pd\nfrom diffprivlib.models import LogisticRegression\n"
            "df = pd.read_csv('data.csv')\nX = np.clip(df[['score']].to_numpy(), 0, 10) / 10\ny = df['flag']\n"
            f"m = LogisticRegression(epsilon=1.0, C={C}, fit_intercept=False, data_norm=1.0).fit(X, y)\n"
            "print('{\"accuracy\": 0.7, \"epsilon_total\": 1.0}')\n")


def cvp_plan(**rel) -> dict:
    r = {"name": "age sum", "query_type": "sum", "framework": "OpenDP", "bounds": {"age": [0, 1]},
         "target_columns": ["age"], "epsilon": 0.25,
         "preprocessing": [{"step": "scale age", "uses_private_data": False, "replaced_by": "public range",
                            "scaled_from": {"age": [17, 90]}}], **rel}
    return {"neighbour_relation": "replace-one", "releases": [
        r, {"name": "model", "query_type": "logistic regression", "framework": "diffprivlib", "epsilon": 0.5},
        {"name": "count", "query_type": "count", "framework": "OpenDP", "epsilon": 0.25}]}


HOURS_PLAN = cvp_plan(bounds={"hours": [1, 99]}, target_columns=["hours"], preprocessing=[])
UNSCALED = "\n".join(ln for ln in GOOD_CODE.replace('np.clip(df["age"].to_numpy(), AGE[0], AGE[1]) / 90',
                                                    '(df["age"].to_numpy() - 17) / (90 - 17)').splitlines()
                     if not ln.startswith("s = ")) + "\nZERO = 0\n"


@pytest.mark.parametrize("rule, plan, code", [
    ("code_framework", cvp_plan(), "import numpy as np\nAGE = (17, 90)\nage = np.clip(df['age'], 17, 90) / 90\n"
     "dp_count = len(df) + np.random.laplace(0, 2.0)\nfrom diffprivlib.models import LogisticRegression\n"
     "m = LogisticRegression(epsilon=0.5, data_norm=1)\n"),
    ("code_bounds", HOURS_PLAN, GOOD_CODE),  # 99 appears nowhere
    ("code_data_bounds", HOURS_PLAN, GOOD_CODE + "lo = df['hours'].min()\nh = np.clip(df['hours'], lo, "
     "df['hours'].max())\nHI = 99\n"),
    ("code_clamp", HOURS_PLAN, "import opendp.prelude as dp\nfrom diffprivlib.models import LogisticRegression\n"
     "m = LogisticRegression(epsilon=0.5)\nLO, HI = 1, 99\nc = dp.m.make_laplace(dp.atom_domain(T=float), "
     "dp.absolute_distance(T=float), 2.0)\nv = c(1.0)\n"),
    ("code_scaled_from", cvp_plan(), UNSCALED),
    ("code_metric_misuse", cvp_plan(), GOOD_CODE + "m = dp.m.make_laplace(dp.vector_domain(dp.atom_domain(T=float)), "
     "dp.symmetric_distance(), 2.0)\n"),
    ("code_model_args", LR_PLAN, "from diffprivlib.models import LogisticRegression\nm = LogisticRegression(epsilon=1.0)\n"),
    ("utility_model_args", LR_PLAN, lr_code(0.5)),
])
def test_code_vs_plan_rule_fires(rule, plan, code):
    assert rule in {m.rule for m in plan_check.code_vs_plan(code, plan)}


def test_code_vs_plan_quiet_and_never_raises():
    assert plan_check.code_vs_plan(GOOD_CODE, cvp_plan()) == []
    assert plan_check.code_vs_plan(lr_code(0.1), LR_PLAN) == []
    for code, plan in (("x = 1\n", None), ("x = 1\n", {"releases": "bad"}), ("def (:\n", cvp_plan())):
        assert plan_check.code_vs_plan(code, plan) == []
    assert {"code_framework", "code_model_args"} <= plan_check.CODE_RULE_IDS
    assert "utility_model_args" in plan_check.UTILITY_RULE_IDS and "code_model_args" not in plan_check.UTILITY_RULE_IDS


# ---- nothing app-specific in the shared code and model-visible text ----------------------------------------------
def app_words() -> tuple[set, set]:
    words, numbers = {w.split("_")[0] for w in APPS} | set(APPS), set()
    for app in APPS:
        meta = inputs.load_inputs(f"app_{app}", "OpenDP").metadata
        words |= set(meta["columns"])
        for c in (meta.get("counts") or []) + (meta.get("public_statistics") or []):
            if c["value"] >= 100:
                numbers |= {str(c["value"]), f"{c['value']:,}"}
    return words - {"name"}, numbers  # "name": a plan field, also a zhang_faers column


SKILLS = Path(__file__).resolve().parents[1] / "skills"
TEXTS = {**{m.__name__: Path(m.__file__) for m in (plan_check, workflow, repair, skill_agent, dp_tools)},
         **{f.name: f for f in sorted(SKILLS.rglob("*.md"))}}


@pytest.mark.parametrize("label", sorted(TEXTS) + sorted(f"TEMPLATES[{k}]" for k in workflow.TEMPLATES))
def test_app_agnostic(label):
    src = workflow.TEMPLATES[label[10:-1]] if label.startswith("TEMPLATES[") else TEXTS[label].read_text("utf-8")
    words, numbers = app_words()
    if label in ("llmdpeval.repair", "llmdpeval.skill_agent"):
        words = {w for w in words if w.lower() not in ("build", "block")}  # columns that are also plain words
    hits = [w for w in words if re.search(rf"(?<!\w){re.escape(str(w))}(?!\w)", src, re.I)]
    hits += [n for n in numbers if re.search(rf"(?<![\d,]){re.escape(n)}(?![\d,])", src)]
    assert not hits, (label, hits)
