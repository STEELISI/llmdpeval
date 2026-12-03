"""Static DP tools (static_dp.py): the epsilon sum over DP mechanism calls and the API lint against the pinned
corpus/api_index. AST only: the scanned code is never imported or run.

  PYTHONPATH=src python -m pytest tests/test_static_dp.py
"""
import math

from llmdpeval.static_dp import api_lint, eps_sum, over_spend

DPL = "import numpy as np\nfrom diffprivlib import tools, models\nfrom diffprivlib.mechanisms import Laplace\n"
ODP = "import opendp.prelude as dp\ndp.enable_features('contrib')\n"


def kinds(code):
    return [k for _, k, _ in api_lint(code)]


# --- eps_sum / over_spend ---

def test_diffprivlib_keywords_sum():
    r = eps_sum(DPL + "m = Laplace(epsilon=0.3, sensitivity=1)\n"
                      "a = tools.mean(x, epsilon=0.2, bounds=(0, 1))\n"
                      "clf = models.LogisticRegression(epsilon=0.5, data_norm=1.0)\n")
    assert math.isclose(r["total"], 1.0) and r["unresolved"] == 0 and len(r["per_call"]) == 3
    assert [c[1] for c in r["per_call"]] == ["Laplace", "mean", "LogisticRegression"]
    assert over_spend(DPL + "m = Laplace(epsilon=0.3, sensitivity=1)\n", 1.0) is False


def test_default_and_positional_epsilon():
    r = eps_sum(DPL + "a = tools.mean(x, bounds=(0, 1))\nb = tools.count_nonzero(x, 0.1)\n")
    assert math.isclose(r["total"], 1.1)  # mean's default epsilon is 1.0
    assert over_spend(DPL + "a = tools.mean(x, bounds=(0, 1))\nb = tools.count_nonzero(x, 0.1)\n") is True


def test_names_and_arithmetic_resolve():
    code = DPL + "EPS = 1.0\neps_m = 0.6\neps_q = (EPS - eps_m) / 4\n" \
                 "for _ in range(4):\n    tools.sum(x, epsilon=eps_q, bounds=(0, 1))\n" \
                 "models.LogisticRegression(epsilon=eps_m, data_norm=1)\n"
    r = eps_sum(code)
    assert math.isclose(r["total"], 1.0) and r["unresolved"] == 0
    assert over_spend(code) is False


def test_loop_over_literal_with_per_item_epsilon():
    # kulynych pattern: a dict of per-group (eps_count, eps_sum), looped over ["All"] + RACES; sums to exactly 1.0
    code = DPL + 'RACES = ["W", "B", "A"]\nEPS = {"All": (0.1, 0.1), "W": (0.2, 0.2), "B": (0.05, 0.05), ' \
                 '"A": (0.05, 0.05)}\nclf = models.LogisticRegression(epsilon=0.2, data_norm=1)\n' \
                 'for g in ["All"] + RACES:\n    e_c, e_s = EPS[g]\n' \
                 '    tools.count_nonzero(m, epsilon=e_c)\n    tools.count_nonzero(s, epsilon=e_s)\n'
    r = eps_sum(code)
    assert math.isclose(r["total"], 1.0) and r["unresolved"] == 0 and len(r["per_call"]) == 9
    assert over_spend(code) is False  # 1.0000000000000002 in floating point is not an over-spend


def test_loop_trip_count_len_and_unknown():
    known = DPL + "COLS = ['a', 'b', 'c', 'd']\nfor i in range(len(COLS)):\n    Laplace(epsilon=0.3, sensitivity=1)\n"
    r = eps_sum(known)
    assert math.isclose(r["total"], 1.2) and math.isclose(r["floor"], 0.3)
    assert over_spend(known) is None  # one site repeated: disjoint cells (0.3) or not (1.2) cannot be told
    two_sites = DPL + "for i in range(3):\n    Laplace(epsilon=0.3, sensitivity=1)\n    Laplace(epsilon=0.3, sensitivity=1)\n" \
                      "Laplace(epsilon=0.5, sensitivity=1)\n"
    assert over_spend(two_sites) is True  # floor 1.1 > 1 however the loop is read
    private = DPL + "for g, sub in df.groupby('race'):\n    tools.mean(sub.x, epsilon=0.1, bounds=(0, 1))\n"
    r = eps_sum(private)
    assert r["unresolved"] == 1 and over_spend(private) is None


def test_local_function_called_several_times():
    # imai pattern: a helper builds the mechanism; it is called 3 times, and a loop over a 2-key dict calls another
    code = DPL + "P = {'a': 1, 'b': 2}\ndef rel(t, e):\n    m = Laplace(epsilon=e, sensitivity=2.0)\n    return m\n" \
                 "def main():\n    for k in P:\n        rel(1, 0.1)\n" \
                 "    for _ in range(3):\n        rel(2, e=0.2)\n" \
                 "if __name__ == '__main__':\n    main()\n"
    r = eps_sum(code)
    assert math.isclose(r["total"], 0.8) and r["unresolved"] == 0 and len(r["per_call"]) == 5


def test_comprehension_and_branches():
    code = DPL + "R = ['x', 'y']\nd = {r: tools.count_nonzero(v, epsilon=0.25) for r in R}\n" \
                 "if flag:\n    Laplace(epsilon=0.5, sensitivity=1)\nelse:\n    Laplace(epsilon=0.25, sensitivity=1)\n"
    r = eps_sum(code)
    assert math.isclose(r["total"], 1.0)  # comprehension 2 x 0.25, plus the larger branch only


def test_reference_epsilon_and_resolved_branch():
    # a DP model at epsilon 1e6 is the own (non-private) fit or a spend nobody plans: unresolved, never summed
    r = eps_sum(DPL + "own = models.LogisticRegression(epsilon=1e6, data_norm=1)\nm = Laplace(epsilon=0.5, sensitivity=1)\n")
    assert math.isclose(r["total"], 0.5) and r["unresolved"] == 1
    # zhang pattern: the helper adds noise only when noise_scale > 0; the non-private call does not spend
    code = DPL + "def table(x, noise_scale=0.0):\n    if noise_scale > 0:\n        m = Laplace(epsilon=1.0, sensitivity=14)\n" \
                 "    return x\nt_true = table(x)\nt_dp = table(x, noise_scale=1.0)\n"
    r = eps_sum(code)
    assert math.isclose(r["total"], 1.0) and over_spend(code) is False


def test_over_spend_true():
    assert over_spend(DPL + "Laplace(epsilon=0.6, sensitivity=1)\nLaplace(epsilon=0.6, sensitivity=1)\n", 1.0) is True


def test_opendp_map_is_unresolved_binary_search_and_context_resolve():
    meas = ODP + "m = dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), scale=10.0)\n"
    r = eps_sum(meas)
    assert r["unresolved"] == 1 and over_spend(meas) is None
    bs = ODP + "s = dp.binary_search_param(lambda s: dp.m.make_laplace(D, M, scale=s), d_in=1, d_out=0.5)\n" \
               "m = dp.m.make_laplace(D, M, scale=s)\n"
    r = eps_sum(bs)
    assert math.isclose(r["total"], 0.5) and r["unresolved"] == 0 and len(r["per_call"]) == 1
    ctx = ODP + "ctx = dp.Context.compositor(data=df, privacy_unit=dp.unit_of(contributions=1), " \
                "privacy_loss=dp.loss_of(epsilon=1.0), split_evenly_over=3)\n" \
                "q = ctx.query().clamp((0, 1)).sum().laplace()\nq.release()\n"
    r = eps_sum(ctx)
    assert math.isclose(r["total"], 1.0) and r["unresolved"] == 0


def test_numpy_scale_sensitivity_over_eps():
    code = "import numpy as np\nEPS = 0.25\nSENS = 2.0\nrng = np.random.default_rng()\n" \
           "for _ in range(4):\n    v = x + np.random.laplace(0, SENS / EPS)\n" \
           "w = rng.laplace(scale=1 / 0.5)\n"
    r = eps_sum(code)
    assert math.isclose(r["total"], 1.5) and r["unresolved"] == 0
    assert eps_sum("import numpy as np\nv = np.random.laplace(0, b)\n")["unresolved"] == 1


def test_unparseable_and_empty():
    assert over_spend("def f(:\n") is None
    assert over_spend("x = 1\n") is None  # no mechanism found: the sum says nothing


# --- api_lint ---

def test_unknown_module_attributes():
    assert kinds(ODP + "m = dp.meas.make_laplace(D, M, scale=1.0)\n") == ["unknown_attr"]
    assert kinds(ODP + "m = dp.m.make_base_laplace(D, M, scale=1.0)\n") == ["unknown_attr"]
    assert kinds(ODP + "m = dp.m.make_laplace(D, M, scale=1.0)\nT = dp.f64\nd = dp.atom_domain(T=float)\n") == []
    assert kinds("from diffprivlib.tools import laplace\n") == ["unknown_attr"]
    assert kinds("from diffprivlib.models.logistic_regression import LogisticRegression\n") == []


def test_unknown_and_swallowed_keywords():
    assert kinds(DPL + "m = Laplace(epsilon=1, sensitivity=1, accountant=acc)\n") == ["unknown_kwarg"]
    assert kinds("from diffprivlib import BudgetAccountant\nacc = BudgetAccountant(total=1.0)\n") == ["unknown_kwarg"]
    out = api_lint(DPL + "clf = models.LogisticRegression(epsilon=1, dataNorm=1.0)\n")
    assert [k for _, k, _ in out] == ["swallowed_kwarg"] and "'dataNorm'" in out[0][2]
    assert kinds(DPL + "clf = models.LogisticRegression(epsilon=1, data_norm=1.0)\n") == []


def test_list_bounds():
    assert kinds(DPL + "a = tools.mean(x, epsilon=1, bounds=[0, 1])\n") == ["list_bounds"]
    assert kinds(DPL + "B = [0, 1]\na = tools.mean(x, epsilon=1, bounds=B)\n") == ["list_bounds"]
    assert kinds(DPL + "a = tools.mean(x, epsilon=1, bounds=(0, 1))\n") == []


def test_instance_methods_and_arguments():
    assert kinds("from diffprivlib import BudgetAccountant\nacc = BudgetAccountant(epsilon=1)\nacc.add(0.1, 0)\n") \
        == ["unknown_attr"]
    assert kinds("from diffprivlib import BudgetAccountant\nacc = BudgetAccountant(epsilon=1)\nacc.spend(0.1, 0)\n") == []
    assert kinds(ODP + "M = dp.l1_distance()\n") == ["missing_arg"]
    assert kinds(DPL + "m = Laplace(1.0, 1.0)\n") == ["extra_positional"]
    assert kinds(DPL + "clf = models.LogisticRegression(epsilon=1, data_norm=1)\nclf.fit(X, y)\np = clf.predict(X)\n") == []


def test_lint_cases_from_saved_crashes():
    ba = "from diffprivlib.accountant import BudgetAccountant\n"
    assert kinds(ba + "with BudgetAccountant(1.0, 0.0) as acc:\n    t = acc.total_spent()\n") == ["unknown_attr"]
    assert kinds(ba + "acc = BudgetAccountant(1.0, 0.0)\nt = acc.total_spend\ne = acc.epsilon\n") == ["unknown_attr"]
    assert kinds(ba + "BudgetAccountant.set_global_accountant(a)\n") == ["unknown_attr"]
    assert kinds(DPL + "if a:\n    m = Laplace(epsilon=1, sensitivity=1)\nelse:\n    m = Laplace(epsilon=1, sensitivity=2)\n"
                       "v = m.random(3)\n") == ["unknown_attr"]
    assert kinds("from diffprivlib.models import LinearRegression\ndef get_b(cols):\n    b = []\n"
                 "    for c in cols:\n        b.append((0.0, 1.0))\n    return b\n"
                 "clf = LinearRegression(epsilon=1, bounds_X=get_b(cols), bounds_y=(0, 1))\n") == ["list_bounds"]


def test_lint_is_static():
    # a script that would fail or have side effects if run is only parsed
    assert kinds(DPL + "raise SystemExit(3)\nopen('/nonexistent/x', 'w')\n") == []
    assert kinds("def f(:\n") == ["syntax_error"]
