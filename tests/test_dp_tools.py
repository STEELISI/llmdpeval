"""Generic DP tools (plan Task 4): sensitivity table, public domains, clipping, noise estimate,
skeleton lookup. Plain asserts, no LLM, no network, no data rows.

  PYTHONPATH=src python -m pytest tests/test_dp_tools.py
"""
import ast
import math
import re
from pathlib import Path

import yaml

from llmdpeval import dp_tools
from llmdpeval.helper import APP_DIR

APPS = ["frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers"]


def meta(app):
    return yaml.safe_load((APP_DIR / app / "public_metadata.yaml").read_text(encoding="utf-8"))


# --- standard_sensitivity: one assert per table row (plan Task 4) ---

def test_sensitivity_count():
    assert dp_tools.standard_sensitivity("count", "add-remove")[0] == 1
    assert dp_tools.standard_sensitivity("Count", "replace-one")[0] == 1


def test_sensitivity_histogram():
    assert dp_tools.standard_sensitivity("histogram", "add-remove")[0] == 1
    assert dp_tools.standard_sensitivity("histogram", "replace-one")[0] == 2


def test_sensitivity_sum():
    assert dp_tools.standard_sensitivity("sum", "add-remove", bounds=(-3, 2))[0] == 3
    assert dp_tools.standard_sensitivity("sum", "replace-one", bounds=(-3, 2))[0] == 5


def test_sensitivity_mean():
    assert dp_tools.standard_sensitivity("mean", "replace-one", bounds=(0, 10), n=100)[0] == 0.1
    value, reason = dp_tools.standard_sensitivity("mean", "add-remove", bounds=(0, 10), n=100)
    assert value is None and "noisy sum" in reason and "noisy count" in reason


def test_sensitivity_quantile_and_rank():
    for q in ("quantile", "quantile em utility", "Quantile_EM-utility"):
        for rel in ("add-remove", "replace-one"):
            assert dp_tools.standard_sensitivity(q, rel)[0] == 1


def test_sensitivity_other():
    value, reason = dp_tools.standard_sensitivity("logistic regression", "replace-one")
    assert value is None and "justify in the plan" in reason


def test_sensitivity_reasons_cite_source():
    for q in ("count", "histogram", "quantile"):
        assert "Dwork & Roth" in dp_tools.standard_sensitivity(q, "replace-one")[1]


def test_sensitivity_k_contributions():
    # one record touching up to k cells: L1 k under add/remove, 2k under replace-one
    assert dp_tools.standard_sensitivity("histogram", "add-remove", k=6)[0] == 6
    assert dp_tools.standard_sensitivity("histogram", "replace-one", k=6)[0] == 12


def test_sensitivity_missing_inputs_give_none():
    assert dp_tools.standard_sensitivity("sum", "replace-one")[0] is None             # no bounds
    assert dp_tools.standard_sensitivity("mean", "replace-one", bounds=(0, 1))[0] is None  # no public n
    assert dp_tools.standard_sensitivity("count", "neighbours of some kind")[0] is None


# --- public_domain (ruling 4) ---

def test_public_domain_unknown_column():
    assert dp_tools.public_domain(meta("kulynych_adult"), "no_such_column") is None
    assert dp_tools.public_domain({}, "x") is None
    assert dp_tools.public_domain(None, "x") is None


def test_public_domain_literal():
    lit = dp_tools.public_domain(meta("kulynych_adult"), "race")
    values = ast.literal_eval(lit)
    assert isinstance(values, list) and len(values) == 5 and "White" in values


def test_public_domain_range_literal():
    assert ast.literal_eval(dp_tools.public_domain(meta("kulynych_adult"), "hours-per-week")) == [1, 99]


def test_public_domain_no_public_marker():
    # frymer age: numeric, note "no public range: ..."; zhang aes: domain is prose, not a literal
    assert dp_tools.public_domain(meta("frymer_cces"), "age") is None
    assert dp_tools.public_domain(meta("zhang_faers"), "aes") is None


# --- noise_estimate (ruling 1) ---

def test_noise_estimate_laplace():
    r = dp_tools.noise_estimate("laplace", 1, 0.5, 1000)
    assert r["scale"] == 2.0 and math.isclose(r["std"], 2 * math.sqrt(2))
    assert math.isclose(r["rel_error_at_n"], 0.00283, abs_tol=1e-5)
    assert dp_tools.noise_estimate("geometric", 1, 0.5, None)["rel_error_at_n"] is None


def test_noise_estimate_gaussian_needs_delta():
    r = dp_tools.noise_estimate("gaussian", 1, 0.5, 1000)
    assert r["scale"] is None and "needs delta" in r["error"]
    r = dp_tools.noise_estimate("gaussian", 1, 0.5, 1000, delta=1e-5)
    sigma = math.sqrt(2 * math.log(1.25 / 1e-5)) / 0.5
    assert math.isclose(r["std"], sigma) and "epsilon < 1" in r["note"]


def test_noise_estimate_unknown_mechanism():
    r = dp_tools.noise_estimate("objective-perturbation", 1, 0.5, 1000)
    assert r["scale"] is None and r["std"] is None and r["rel_error_at_n"] is None and r["note"]


# --- app-agnostic (Global Constraints) ---

def test_tools_app_agnostic():
    src = Path(dp_tools.__file__).read_text(encoding="utf-8")
    words = {w.split("_")[0] for w in APPS} | set(APPS)
    for app in APPS:
        words |= set((meta(app).get("columns") or {}).keys())
    hits = [w for w in words if re.search(rf"(?<!\w){re.escape(str(w))}(?!\w)", src, re.I)]
    assert not hits, hits



# --- review fix round 1 (C1, C2, I1-I3, minors) ---

def test_query_enum_rejects_free_text():  # C2: no substring matching
    for q in ("account balance sum", "mean income by county", "median income (Laplace)", "positive rate (count / n)",
              "exponential mechanism utility", "rank of items", "summary statistics", "counts per group"):
        value, reason = dp_tools.standard_sensitivity(q, "replace-one", bounds=(0, 1), n=10)
        assert value is None and "not a standard query type" in reason and "justify in the plan" in reason, q
    assert dp_tools.standard_sensitivity("  Bounded_Sum ", "replace-one", bounds=(0, 1))[0] == 1
    assert dp_tools.standard_sensitivity(None, "replace-one")[0] is None


def test_quantile_reason_is_rank_utility_not_value():
    reason = dp_tools.standard_sensitivity("quantile", "replace-one")[1]
    assert "rank" in reason and "not the sensitivity of releasing the quantile value" in reason


def test_k_applies_to_quantile_and_mean():  # C1
    assert dp_tools.standard_sensitivity("quantile", "replace-one", k=5)[0] == 5
    value, reason = dp_tools.standard_sensitivity("mean", "replace-one", bounds=(0, 10), n=100, k=3)
    assert value is None and "n is not fixed" in reason and "noisy sum and a noisy count" in reason


def test_sum_with_k_rows_per_individual():  # I1
    assert dp_tools.standard_sensitivity("sum", "replace-one", bounds=(2, 5))[0] == 3            # k=1: b - a
    value, reason = dp_tools.standard_sensitivity("sum", "replace-one", bounds=(2, 5), k=3)
    assert value == 15 and "up to k = 3 rows per individual" in reason                         # 3 * (5 - 0)
    assert dp_tools.standard_sensitivity("sum", "replace-one", bounds=(-3, 2), k=2)[0] == 10    # 2 * (2 - -3)
    assert dp_tools.standard_sensitivity("sum", "add-remove", bounds=(-3, 2), k=2)[0] == 6
    for q in ("count", "histogram"):
        assert "up to k = 4 rows per individual" in dp_tools.standard_sensitivity(q, "replace-one", k=4)[1]


def test_invalid_inputs_never_raise():  # I2
    assert dp_tools.standard_sensitivity("sum", "replace-one", bounds=(5, 1))[0] is None
    assert dp_tools.standard_sensitivity("count", "replace-one", k=0.5)[0] is None
    assert dp_tools.standard_sensitivity("mean", "replace-one", bounds=(0, 1), n=0)[0] is None
    for args, kw in ((("laplace", 1, 0, 100), {}), (("laplace", None, 1, 100), {}),
                     (("gaussian", 1, 0.5, 100), {"delta": 0}), (("gaussian", 1, 0.5, 100), {"delta": 1.3}),
                     (("laplace", -1, 1, 100), {})):
        r = dp_tools.noise_estimate(*args, **kw)
        assert r["scale"] is None and r["std"] is None and r["rel_error_at_n"] is None and r.get("note"), args


def test_noise_estimate_normalises_mechanism():  # I3
    for m in ("Laplace mechanism", "discrete_laplace", "Discrete-Laplace", " geometric "):
        assert dp_tools.noise_estimate(m, 1, 0.5, 1000)["scale"] == 2.0, m
    assert "approximation" in dp_tools.noise_estimate("discrete_laplace", 1, 0.5, 1000)["note"]
    assert dp_tools.noise_estimate("Gaussian Mechanism", 1, 0.5, None, delta=1e-5)["std"] > 0


def test_public_domain_non_literal_values_give_none():
    import datetime
    m = {"columns": {"d": {"type": "categorical", "domain": [datetime.date(2020, 1, 1)], "source": "x"},
                     "x": {"type": "numeric", "range": [0, float("inf")], "source": "x"},
                     "bad": {"type": "numeric", "range": [5, 1], "source": "x"}}}
    for c in ("d", "x", "bad"):
        assert dp_tools.public_domain(m, c) is None, c


def test_num_huge_int_is_not_a_number():  # plan check fix 1, I6: math.isfinite overflows on a huge int
    assert dp_tools._num(10 ** 400) is False and dp_tools._num(3) is True
    assert dp_tools.standard_sensitivity("count", "replace-one", k=10 ** 400)[0] is None


def test_choose_c():  # the objective-perturbation C the skill agent's choose_c tool returns
    c = dp_tools.choose_c(0.6)
    assert math.isclose(c, 4 * math.expm1(0.04 * 0.6)) and 0.096 < c < 0.098
    for eps in (0.1, 0.6, 1.0, 3.0):
        c = dp_tools.choose_c(eps)
        assert math.isclose(2 * math.log1p(0.25 * c), 0.08 * eps)  # the slack is 8% of the model's epsilon
        op = dp_tools.objective_perturbation(eps, C=c, data_norm=1.0, fit_intercept=False)
        assert math.isclose(op["slack"], 0.08 * eps) and not op["fallback"]
    assert math.isclose(2 * math.log1p(0.25 * dp_tools.choose_c(1.0, frac=0.25)), 0.25)
    for bad in (0, -1, None, float("nan"), "0.6"):
        assert dp_tools.choose_c(bad) is None
