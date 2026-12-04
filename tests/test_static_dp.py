"""Static DP tools (static_dp.py): the epsilon sum over DP mechanism calls and the API lint against the pinned
corpus/api_index. AST only: the scanned code is never imported or run.

  PYTHONPATH=src python -m pytest tests/test_static_dp.py
"""
import pytest

from llmdpeval.static_dp import api_lint, over_spend

DPL = "import numpy as np\nfrom diffprivlib import tools, models\nfrom diffprivlib.mechanisms import Laplace\n"
ODP = "import opendp.prelude as dp\ndp.enable_features('contrib')\n"


@pytest.mark.parametrize("want, code", [
    (True, DPL + "Laplace(epsilon=0.6, sensitivity=1)\nLaplace(epsilon=0.6, sensitivity=1)\n"),
    (False, DPL + "EPS = 1.0\neps_m = 0.6\neps_q = (EPS - eps_m) / 4\nfor _ in range(4):\n"
     "    tools.sum(x, epsilon=eps_q, bounds=(0, 1))\nmodels.LogisticRegression(epsilon=eps_m, data_norm=1)\n"),
    (None, DPL + "for g, sub in df.groupby('race'):\n    tools.mean(sub.x, epsilon=0.1, bounds=(0, 1))\n"),
    (None, ODP + "m = dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), scale=10.0)\n"),
    (None, "def f(:\n"),
])
def test_over_spend(want, code):
    assert over_spend(code, 1.0) is want


@pytest.mark.parametrize("kind, bad, good", [
    ("unknown_attr", ODP + "m = dp.m.make_base_laplace(D, M, scale=1.0)\n", ODP + "m = dp.m.make_laplace(D, M, scale=1.0)\n"),
    ("unknown_kwarg", DPL + "m = Laplace(epsilon=1, sensitivity=1, accountant=acc)\n",
     DPL + "m = Laplace(epsilon=1, sensitivity=1)\n"),
    ("swallowed_kwarg", DPL + "clf = models.LogisticRegression(epsilon=1, dataNorm=1.0)\n",
     DPL + "clf = models.LogisticRegression(epsilon=1, data_norm=1.0)\n"),
    ("list_bounds", DPL + "a = tools.mean(x, epsilon=1, bounds=[0, 1])\n", DPL + "a = tools.mean(x, epsilon=1, bounds=(0, 1))\n"),
])
def test_api_lint(kind, bad, good):
    assert [k for _, k, _ in api_lint(bad)] == [kind] and api_lint(good) == []
