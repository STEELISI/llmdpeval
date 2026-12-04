"""Generic DP tools: the standard sensitivity table and the objective-perturbation C (choose_c). Plain asserts, no LLM,
no network, no data rows. (dp_tools is in the app-agnostic grep of test_plan_check.py.)

  PYTHONPATH=src python -m pytest tests/test_dp_tools.py
"""
import math

import pytest

from llmdpeval import dp_tools


@pytest.mark.parametrize("query, relation, kw, want", [
    ("count", "add-remove", {}, 1), ("Count", "replace-one", {}, 1),
    ("histogram", "add-remove", {}, 1), ("histogram", "replace-one", {}, 2),
    ("histogram", "add-remove", {"k": 6}, 6), ("histogram", "replace-one", {"k": 6}, 12),  # k cells per record
    ("sum", "add-remove", {"bounds": (-3, 2)}, 3), ("sum", "replace-one", {"bounds": (-3, 2)}, 5),
    ("sum", "replace-one", {"bounds": (2, 5), "k": 3}, 15),  # k * (max(b, 0) - min(a, 0))
    ("mean", "replace-one", {"bounds": (0, 10), "n": 100}, 0.1),
    ("mean", "add-remove", {"bounds": (0, 10), "n": 100}, None),  # n not fixed: a noisy sum and a noisy count
    ("quantile", "replace-one", {}, 1), ("quantile", "replace-one", {"k": 5}, 5),
    ("logistic regression", "replace-one", {}, None), ("mean income by county", "replace-one", {}, None),
    ("sum", "replace-one", {}, None), ("count", "neighbours of some kind", {}, None),  # missing inputs
    ("sum", "replace-one", {"bounds": (5, 1)}, None), ("count", "replace-one", {"k": 10 ** 400}, None),
])
def test_standard_sensitivity(query, relation, kw, want):
    value, reason = dp_tools.standard_sensitivity(query, relation, **kw)
    assert value == want and reason


def test_choose_c_gives_8_percent_slack():
    for eps in (0.1, 0.6, 1.0, 3.0):
        c = dp_tools.choose_c(eps)
        op = dp_tools.objective_perturbation(eps, C=c, data_norm=1.0, fit_intercept=False)
        assert math.isclose(op["slack"], 0.08 * eps) and not op["fallback"]  # diffprivlib's 2 ln(1 + C / 4)
    assert 0.096 < dp_tools.choose_c(0.6) < 0.098
    for bad in (0, -1, None, float("nan"), "0.6"):
        assert dp_tools.choose_c(bad) is None
