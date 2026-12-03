"""Utility planning: dp_tools.utility_estimate and plan_check's utility_noise rule (synthetic, app-agnostic inputs)."""
import copy
import inspect
import json
import math
import re
from pathlib import Path

from llmdpeval import dp_tools, plan_check, workflow
from llmdpeval.helper import APP_DIR
from llmdpeval.inputs import AppInputs, load_inputs

META = {"dataset": "a survey", "row_meaning": "one respondent",
        "columns": {"grp": {"type": "categorical", "domain": ["a", "b", "c", "d"], "source": "the codebook"},
                    "flag": {"type": "categorical", "domain": [0, 1], "source": "the codebook"},
                    "score": {"type": "numeric", "range": [0, 10], "source": "the codebook"},
                    "tag": {"type": "id", "source": "the codebook"}},
        "counts": [{"name": "rows in survey.csv", "value": 10000, "source": "the codebook"}]}
N_SRC = "public_metadata.yaml counts: rows in survey.csv"


def _inp(**kw):
    base = dict(name="app_synthetic", code="import pandas as pd\n", request=None, metadata=META, epsilon=1.0,
                delta=0.0, outputs=[{"name": "group counts", "definition": "rows per group", "json_key": "counts"}],
                framework="None")
    return AppInputs(**{**base, **kw})


def _rel(**kw):
    r = {"name": "group counts", "query_type": "histogram", "definition": "rows counted by grp",
         "target_columns": ["grp"], "conditions": [], "task_types": ["histogram"], "preprocessing": [],
         "mechanism": "Laplace", "framework": "NumPy", "sensitivity": 2, "norm": "L1",
         "sensitivity_reason": "replacing one row moves 1 between two cells", "bounds": None, "bounds_source": None,
         "epsilon": 1.0, "delta": 0}
    return {**r, **kw}


def _plan(*rels):
    rels = rels or (_rel(),)
    return {"data_reads": ["data.csv"], "unit": "one respondent", "neighbour_relation": "replace-one",
            "n_public": {"value": 10000, "source": N_SRC}, "contributions_per_individual": None, "public_facts": [],
            "releases": list(rels),
            "composition": {"rule": "basic sequential", "total_epsilon": sum(r["epsilon"] for r in rels)}}


def _est(rel, plan=None, inp=None):
    return dp_tools.utility_estimate(rel, plan or _plan(rel), inp or _inp())


def _rules(plan, inp=None):
    return [r for r, _ in plan_check.check_plan_tagged(plan, inp or _inp())]


# ---- estimates per query type --------------------------------------------------------------------------------------
def test_histogram_cell_is_n_over_cells():
    e = _est(_rel(epsilon=0.5))
    assert e["expected_abs_error"] == 4 and e["signal_scale"] == 10000 / 4 and math.isclose(e["rel_error"], 4 / 2500)
    two = _est(_rel(target_columns=["grp", "flag"]))
    assert two["signal_scale"] == 10000 / 8


def test_count_with_and_without_conditions():
    assert _est(_rel(query_type="count", sensitivity=1, target_columns=["flag"]))["signal_scale"] == 10000
    cond = _est(_rel(query_type="count", sensitivity=1, target_columns=["flag"], conditions=["flag == 1"]))
    assert cond["signal_scale"] == 5000
    nodomain = _est(_rel(query_type="count", sensitivity=1, target_columns=["tag"], conditions=["tag == 3"]))
    assert nodomain["rel_error"] is None and "no public share" in nodomain["note"]


def test_sum_mean_proportion():
    s = _est(_rel(query_type="sum", target_columns=["score"], bounds=[0, 10], sensitivity=10))
    assert s["signal_scale"] == 10000 * 5 and s["expected_abs_error"] == 10
    m = _est(_rel(query_type="mean", target_columns=["score"], bounds=[0, 10], sensitivity=0.001))
    assert m["signal_scale"] == 5 and math.isclose(m["rel_error"], 0.001 / 5)
    p = _est(_rel(query_type="positive rate", sensitivity=0.001))
    assert p["signal_scale"] == 0.5


def test_gaussian_expected_error():
    e = _est(_rel(mechanism="Gaussian", delta=1e-6))
    sigma = 2 * math.sqrt(2 * math.log(1.25 / 1e-6))
    assert math.isclose(e["expected_abs_error"], sigma * math.sqrt(2 / math.pi))


def test_no_public_basis_gives_none():
    for rel, plan in [
        (_rel(query_type="logistic regression", mechanism="objective perturbation"), None),
        (_rel(query_type="quantile", mechanism="exponential mechanism"), None),
        (_rel(target_columns=["tag"]), None),  # an id column: no public domain, no cell count
        (_rel(), dict(_plan(), n_public=None)),  # no public n
        (_rel(), dict(_plan(), n_public={"value": 12345, "source": N_SRC})),  # an n that is no public count
    ]:
        e = _est(rel, plan)
        assert e["rel_error"] is None and e["signal_scale"] is None and e["note"], (rel["query_type"], e)


def test_never_raises_on_odd_input():
    for rel in [{}, None, _rel(sensitivity="x"), _rel(epsilon=0), _rel(bounds="wide", query_type="sum")]:
        e = dp_tools.utility_estimate(rel, {}, _inp())
        assert e["rel_error"] is None


# ---- the rule --------------------------------------------------------------------------------------------------------
def test_well_funded_plan_is_clean():
    assert plan_check.check_plan(_plan(), _inp()) == []  # also: the synthetic plan is privacy-correct


def _rate(**kw):  # R3: a bounded final statistic released directly
    return _rel(**{"name": "group counts", "query_type": "positive rate", "definition": "share of rows with flag 1",
                   "target_columns": ["flag"], "sensitivity": 1, "epsilon": 0.25, **kw})


def test_r3_noise_on_a_bounded_final_statistic():
    tagged = plan_check.check_plan_tagged(_plan(_rate()), _inp())
    assert [r for r, _ in tagged] == ["utility_noise"], tagged
    for words in ("'group counts'", "public range 1", "underlying counts or sums", "post-processing",
                  "Never lower a sensitivity"):
        assert words in tagged[0][1], words
    assert _rules(_plan(_rate(sensitivity=0.0001))) == []  # 0.0004 is 0.04% of the range: silent
    assert _rules(_plan()) == []  # a count histogram is never judged by its range


def test_r3_mean_at_sum_sensitivity_and_at_textbook_sensitivity():
    mean = dict(name="group counts", query_type="mean", target_columns=["score"], bounds=[0, 10],
                bounds_source="public_metadata.yaml columns: score range")
    assert "utility_noise" in _rules(_plan(_rel(**mean, sensitivity=10)))  # scale 10 on a range of 10
    assert _rules(_plan(_rel(**mean, sensitivity=10 / 10000))) == []


def _model(**kw):
    cols = ["grp", "flag", "score"]
    return _rel(**{"name": "group counts", "query_type": "logistic regression", "definition": "flag from grp, score",
                   "target_columns": cols, "mechanism": "objective perturbation", "framework": "diffprivlib",
                   "sensitivity": 1, "norm": "L2", "bounds": {"score": [0, 10]},
                   "bounds_source": "public_metadata.yaml columns: score range", "epsilon": 0.6, **kw})


def test_r1_objective_perturbation_matches_diffprivlib():
    op = dp_tools.objective_perturbation(0.6, C=0.1, data_norm=1, fit_intercept=False, n_features=87,
                                         n_train=22611)
    assert math.isclose(op["slack"], 2 * math.log(1.025)) and math.isclose(op["epsilon_p"], 0.6 - op["slack"])
    assert math.isclose(op["noise_ratio"], 2 * 87 / (22611 * op["epsilon_p"]))
    dflt = dp_tools.objective_perturbation(0.6, data_norm=1)  # C = 1, intercept: q = sqrt(2), slack 0.61 > 0.6
    assert dflt["fallback"] and dflt["epsilon_p"] == 0.3 and math.isclose(dflt["q"], math.sqrt(2))
    assert dp_tools.objective_perturbation(0.6)["epsilon_p"] is None  # no data_norm: nothing to compute


def test_r1_fires_on_a_noisy_model_and_not_on_the_recipe():
    noisy = _model(C=1.0, fit_intercept=True, data_norm=11, n_features=200)  # fallback, d / n large
    tagged = plan_check.check_plan_tagged(_plan(noisy), _inp())
    msg = next(m for r, m in tagged if r == "utility_model")
    for words in ("falls back to epsilon / 2", "exactly 1 (q = 1)", "fit_intercept=False", "slack stays well below",
                  "enough epsilon"):
        assert words in msg, words
    recipe = _model(C=0.1, fit_intercept=False, data_norm=1, n_features=5,
                    preprocessing=[{"step": "divide each row by sqrt(3) after public scaling", "uses_private_data":
                                    False, "replaced_by": "public ranges in public_metadata.yaml"}])
    assert not {"utility_model", "utility_clip"} & set(_rules(_plan(recipe)))
    ratio = _model(C=0.1, fit_intercept=False, data_norm=1, n_features=200, preprocessing=recipe["preprocessing"])
    assert "noise ratio" in next(m for r, m in plan_check.check_plan_tagged(_plan(ratio), _inp())
                                 if r == "utility_model")  # no fallback, but d / (n eps_p) is too high
    assert not {"utility_model", "utility_clip"} & set(_rules(_plan(_model())))  # no data_norm stated: silent


def test_r2_clip_without_rescaling():
    clip = _model(C=0.1, fit_intercept=False, data_norm=1, n_features=5)  # score up to 10 and grp: norm > 1
    assert "utility_clip" in _rules(_plan(clip))
    scaled = _model(C=0.1, fit_intercept=False, data_norm=1, n_features=5,
                    preprocessing=[{"step": "scale each row to unit norm with public ranges", "uses_private_data":
                                    False, "replaced_by": "public ranges in public_metadata.yaml"}])
    assert "utility_clip" not in _rules(_plan(scaled))


def test_r1_fallback_alone_is_not_flagged():  # many rows per feature: diffprivlib's fallback is harmless (measured)
    few = _model(C=1.0, fit_intercept=True, data_norm=11, n_features=3)  # ratio 2*4/(10000*0.3) = 0.0027
    assert dp_tools.objective_perturbation(0.6, 1.0, 11, True, 3, 10000)["fallback"]
    msgs = _intercept_msgs(_plan(few))  # fix round 2: q = sqrt(122) > 1 is flagged, the noise ratio is not
    assert msgs and all("q = " in m and "noise" not in m.split("q = ")[0] for m in msgs), msgs
    assert not _intercept_msgs(_plan(_model(C=1.0, fit_intercept=False, data_norm=1, n_features=3)))


def test_code_model_args_folds_simple_expressions():
    import ast
    code = ("from diffprivlib import models\nimport numpy as np\neps_model = 0.6\nC = min(1.0, 4 * np.expm1(eps_model / 8))\n"
            "m = models.LogisticRegression(epsilon=eps_model, C=C, fit_intercept=False, data_norm=np.sqrt(12) / 2)\n")
    (line, kw), = plan_check.model_calls(plan_check._Code(ast.parse(code)))
    assert kw["epsilon"] == 0.6 and math.isclose(kw["C"], 4 * math.expm1(0.075)) and kw["fit_intercept"] is False
    assert math.isclose(kw["data_norm"], math.sqrt(12) / 2)


def test_code_model_args():
    plan = _plan(_model(C=0.1, fit_intercept=False, data_norm=1, n_features=5))
    head = "from diffprivlib.models import LogisticRegression\n"
    good = head + "m = LogisticRegression(epsilon=0.6, C=0.1, fit_intercept=False, data_norm=1.0)\n"
    assert not [m for m in plan_check.code_vs_plan(good, plan) if m.rule == "code_model_args"]
    bad = head + "m = LogisticRegression(epsilon=0.6)\n"
    got = [(m.rule, str(m)) for m in plan_check.code_vs_plan(bad, plan)]
    # fix round 1, I1: a missing data_norm is privacy (code_model_args); a C / fit_intercept mismatch is utility
    assert [m for r, m in got if r == "code_model_args"] == [m for r, m in got if "no data_norm" in m] != []
    util = [m for r, m in got if r == "utility_model_args"]
    assert len(util) == 2 and any("C = 1.0" in m for m in util) and any("fit_intercept = True" in m for m in util)
    assert "utility_model_args" in plan_check.UTILITY_RULE_IDS and "code_model_args" not in plan_check.UTILITY_RULE_IDS
    assert isinstance(plan_check.UTILITY_RULE_IDS, frozenset)
    sk = "from sklearn.linear_model import LogisticRegression\nm = LogisticRegression()\n"  # not diffprivlib
    assert not [m for m in plan_check.code_vs_plan(sk, plan) if m.rule == "code_model_args"]


INTERCEPT_RULING = ("Always pass fit_intercept=False. If an intercept is needed, add it as a public constant column "
                    "INSIDE the norm-1 scaling, so that every row's norm, constant included, is at most 1")


def _intercept_msgs(plan):
    return [m for r, m in plan_check.check_plan_tagged(plan, _inp()) if r == "utility_model"]


def test_fix1_i3_intercept_kept_with_fit_intercept_true():  # q = sqrt(2): the under-charge regime (IBM #104)
    const = [{"step": "add a public constant intercept column of 1 / sqrt(4), then divide each row by sqrt(4)",
              "uses_private_data": False, "replaced_by": "public ranges in public_metadata.yaml"}]
    few = dict(C=0.1, data_norm=1, n_features=3)  # a noise ratio far below the threshold: only the intercept fires
    for rel in (_model(**few, fit_intercept=True), _model(**few, preprocessing=const),  # data_norm 1 / default + column
                _model(**few, fit_intercept=True, preprocessing=const)):
        msgs = _intercept_msgs(_plan(rel))
        assert msgs and INTERCEPT_RULING in msgs[0], msgs
    assert not _intercept_msgs(_plan(_model(**few, fit_intercept=False, preprocessing=const)))


def test_fix2_effective_q_above_one_is_flagged():  # seen in arm D: fit_intercept true, data_norm 2 and 5, unflagged
    few = dict(C=0.1, n_features=3)
    for rel in (_model(**few, fit_intercept=True, data_norm=2.0), _model(**few, fit_intercept=True, data_norm=0.5),
                _model(**few, fit_intercept=False, data_norm=5.0)):  # q = sqrt(dn^2 + 1) or dn, above 1
        msgs = _intercept_msgs(_plan(rel))
        assert msgs and "q = " in msgs[-1] and INTERCEPT_RULING in msgs[-1], (rel, msgs)
    for dn in (1.0, 0.5):  # q <= 1: diffprivlib's slack over-charges, which is safe
        assert not _intercept_msgs(_plan(_model(**few, fit_intercept=False, data_norm=dn)))


def test_fix1_i3_skills_and_message_state_the_ruling():
    for name in ("dp-plan", "write-dp-code"):
        assert INTERCEPT_RULING in " ".join(workflow.skills_text([name]).split()), name
    noisy = _model(C=1.0, fit_intercept=False, data_norm=11, n_features=200)
    msg = next(m for r, m in plan_check.check_plan_tagged(_plan(noisy), _inp()) if r == "utility_model")
    assert INTERCEPT_RULING in msg and "or dropped" not in msg


def test_fix1_i4_r3_message_names_the_standard_sum_sensitivity():
    msg = plan_check.check_plan_tagged(_plan(_rate()), _inp())[0][1]
    assert "sensitivity 1 for a count; for a sum, its standard sensitivity from the public range" in msg
    assert "the value's bound" not in msg


def test_fix1_minor_generate_split_rule():
    text = " ".join(workflow.TEMPLATES["generate"].split())
    assert "Keep the plan's epsilon split unless an open utility issue says to move epsilon" in text
    assert "the total must never exceed the budget" in text


def test_release_with_a_privacy_message_gets_no_utility_message():
    rel = _rate(sensitivity=1, query_type="mean", target_columns=["score"], bounds=[0, 10],
                bounds_source="public_metadata.yaml columns: score range", conditions=["flag == 1"])
    assert _rules(_plan(rel)) == ["private_subgroup_size"]  # the privacy fix comes first


def test_correct_fixtures_get_no_utility_message():
    plans = Path(__file__).parent / "fixtures" / "plans"
    for f in sorted(plans.glob("app_*.json")):
        plan = json.loads(f.read_text(encoding="utf-8"))
        assert not plan_check.UTILITY_RULE_IDS & set(_rules(plan, load_inputs(f.stem, "OpenDP"))), f.stem
    toys = json.loads((plans / "toys.json").read_text(encoding="utf-8"))
    for task, plan in toys.items():
        if not task.startswith("_"):
            assert not plan_check.UTILITY_RULE_IDS & set(_rules(plan, load_inputs(task, "OpenDP"))), task


def test_utility_code_is_app_agnostic():
    src = "".join(inspect.getsource(f) for f in (
        dp_tools.utility_estimate, dp_tools.objective_perturbation, plan_check._utility_msgs, plan_check._model_msgs,
        plan_check._model_features, plan_check._final_stat_range, plan_check._code_model_args))
    words = set()
    for app in [d.name for d in APP_DIR.iterdir() if (d / "public_metadata.yaml").is_file()]:
        words |= {app, app.split("_")[0]} | set(load_inputs(f"app_{app}", "OpenDP").metadata["columns"])
    words -= {"name"}
    assert not [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", src, re.I)]


# ---- re-plan and open issues -----------------------------------------------------------------------------------------
class FakeLLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return type("R", (), {"text": self.answers.pop(0)})()


def _fenced(plan) -> str:
    return "```json\n" + json.dumps(plan) + "\n```\n"


def test_replan_gets_the_utility_message():
    starved, funded = _plan(_rate()), _plan()
    llm = FakeLLM(_fenced(starved), _fenced(funded))
    plan, msgs, log = workflow.plan_call(llm, _inp())
    assert plan == funded and msgs == [] and log[0]["rules"] == ["utility_noise"]
    assert "utility" in llm.prompts[1] and "The plan check found these problems" in llm.prompts[1]


def test_utility_replan_that_breaks_privacy_keeps_the_first_plan():
    starved = _plan(_rate())
    broken = copy.deepcopy(starved)
    broken["releases"][0].update(epsilon=4.0)  # "fixes" utility by spending over the budget
    broken["composition"]["total_epsilon"] = 4.0
    llm = FakeLLM(_fenced(starved), _fenced(broken))
    plan, msgs, _ = workflow.plan_call(llm, _inp())
    assert plan == starved and [m.rule for m in msgs] == ["utility_noise"]
    prompt = workflow.generate_prompt(_inp(), plan, "BASE PROMPT", open_issues=msgs)  # redesign 12-02 signature
    assert str(msgs[0]) in prompt and workflow.PLAN_LABELS[1] in prompt
    assert "never by a smaller sensitivity" in prompt  # the open-issues head guards privacy


def test_templates_carry_the_utility_guidance():
    assert "Utility:" in workflow.plan_template(False) and "Split epsilon by need" in workflow.plan_template(False)
    assert "lowest-variance unbiased post-processing" in workflow.TEMPLATES["generate"]
    assert "8. Utility." in workflow.skills_text(["dp-plan"])
