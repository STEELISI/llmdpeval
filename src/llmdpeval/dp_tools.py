"""Generic DP tools (design spec 6.8): pure functions that answer one fact each, for the plan check and the skill agent.

They see only the plan's fields and the public metadata dict; never data rows or grader files.
Nothing here is specific to one application. (budget_account was dropped 2026-11-24: no measured benefit.)
"""
import ast
import math

from llmdpeval.inputs import NO_PUBLIC

DR = "Dwork & Roth 2014"  # The Algorithmic Foundations of Differential Privacy, FnTTCS 9(3-4)
ADD_REMOVE, REPLACE_ONE = "add-remove", "replace-one"
QUERY_TYPES = ("count", "histogram", "sum", "mean", "quantile")
# Exact whole-string aliases only (after _norm); no substring matching, so free text never gets a confident answer.
QUERY_ALIASES = {"quantile em utility": "quantile", "bounded sum": "sum", "bounded mean": "mean"}
RELATIONS = {"add remove": ADD_REMOVE, "add or remove": ADD_REMOVE, "unbounded": ADD_REMOVE,
             "replace one": REPLACE_ONE, "replace": REPLACE_ONE, "substitute": REPLACE_ONE,
             "substitution": REPLACE_ONE, "bounded": REPLACE_ONE}
NOT_STANDARD = "not a standard query type; use one of " + "/".join(QUERY_TYPES) + " or justify in the plan"


def _norm(text) -> str:
    """Lowercase, '_', '-' and '/' to spaces, whitespace collapsed; '' for a non-string."""
    if not isinstance(text, str):
        return ""
    return " ".join(text.lower().replace("_", " ").replace("-", " ").replace("/", " ").split())


def _num(x) -> bool:
    try:
        return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)
    except OverflowError:  # an int too large for a float (10**400)
        return False


def _k_note(k) -> str:
    return f"; with up to k = {k:g} rows per individual, times k" if k != 1 else ""


def standard_sensitivity(query_type: str, relation: str, bounds: tuple[float, float] | None = None,
                         n: int | None = None, k: float = 1) -> tuple[float | None, str]:
    """(L1 sensitivity, textbook reason) for a standard query under a neighbour relation; (None, why) otherwise.
    query_type must be one of QUERY_TYPES (or an exact QUERY_ALIASES key). k = the most rows one individual
    contributes (for a histogram: cells one record touches), k >= 1. L1 only: a Gaussian mechanism needs L2, which
    is <= L1, so using this value there is safe but conservative. Never raises."""
    rel = RELATIONS.get(_norm(relation))
    q = _norm(query_type)
    q = QUERY_ALIASES.get(q, q)
    if rel is None:
        return None, f"unknown neighbour relation {relation!r}: use {ADD_REMOVE} or {REPLACE_ONE}"
    if q not in QUERY_TYPES:
        return None, f"{query_type!r} is {NOT_STANDARD}"
    if not (_num(k) and k >= 1):
        return None, f"k (rows per individual) must be a number >= 1, got {k!r}"
    if q == "count":
        return k, (f"a count changes by at most 1 when one row is added, removed or replaced ({DR}, sec 3.3, "
                   f"counting queries){_k_note(k)}")
    if q == "histogram":
        return (1 if rel == ADD_REMOVE else 2) * k, (
            f"L1 sensitivity of a histogram over disjoint cells: one added/removed row changes one cell by 1, one "
            f"replaced row moves 1 between two cells, so {ADD_REMOVE} 1, {REPLACE_ONE} 2 ({DR}, sec 3.3, histogram "
            f"queries){_k_note(k)}")
    if q == "quantile":
        return k, (f"rank utility of the exponential mechanism over candidate quantiles: it changes by at most 1 per "
                   f"row under either relation ({DR}, sec 3.4){_k_note(k)}. This is not the sensitivity of releasing "
                   f"the quantile value itself with Laplace")
    if bounds is None:
        return None, f"a {q} needs public bounds [a, b] on the column (from the metadata, not the data)"
    try:
        a, b = bounds
    except (TypeError, ValueError):
        return None, f"bounds must be a pair [a, b], got {bounds!r}"
    if not (_num(a) and _num(b) and a <= b):
        return None, f"bounds must be finite numbers with a <= b, got {bounds!r}"
    if q == "sum":
        if rel == ADD_REMOVE:
            return k * max(abs(a), abs(b)), (f"sum of values clamped to [{a}, {b}]: adding/removing one row changes "
                                             f"it by at most max(|a|, |b|) ({DR}, sec 3.3){_k_note(k)}")
        if k == 1:
            return b - a, (f"sum of values clamped to [{a}, {b}]: replacing one row changes it by at most b - a "
                           f"({DR}, sec 3.3)")
        return k * (max(b, 0) - min(a, 0)), (
            f"sum of values clamped to [{a}, {b}] with up to k = {k:g} rows per individual: replacing an individual "
            f"removes up to k rows and adds up to k rows, so k * (max(b, 0) - min(a, 0)) ({DR}, sec 3.3)")
    # mean
    if rel == ADD_REMOVE:
        return None, ("under add/remove n is private: release a noisy sum and a noisy count and divide "
                      f"(post-processing, {DR}, Prop 2.1)")
    if k != 1:
        return None, ("with up to k rows per individual n is not fixed; release a noisy sum and a noisy count "
                      f"(post-processing, {DR}, Prop 2.1)")
    if not (_num(n) and n > 0):
        return None, "a mean under replace-one needs the public n > 0 (from the metadata, not the data)"
    return (b - a) / n, (f"mean of values clamped to [{a}, {b}] with public n = {n}: replacing one row moves the "
                         f"sum by at most b - a, so the mean by (b - a) / n ({DR}, sec 3.3)")


NO_PUBLIC_MARKERS = tuple(marker for _, marker in NO_PUBLIC.values())


def _column_spec(metadata: dict | None, column: str) -> dict | None:
    spec = ((metadata if isinstance(metadata, dict) else {}).get("columns") or {}).get(column)
    if not isinstance(spec, dict) or str(spec.get("note", "")).startswith(NO_PUBLIC_MARKERS):
        return None
    return spec


def public_domain(metadata: dict | None, column: str) -> str | None:
    """The column's public domain (categorical) or range (numeric) as a Python list literal; None when the
    metadata has no such column, marks it "no public ...", gives the domain only in words, or holds values that are
    not plain Python literals (dates, inf) or a range that is not [lo, hi] with lo <= hi."""
    spec = _column_spec(metadata, column)
    numeric = spec is not None and spec.get("type") == "numeric"
    value = spec and (spec.get("range") if numeric else spec.get("domain"))
    if not isinstance(value, list):
        return None
    lit = repr(value)
    try:
        if ast.literal_eval(lit) != value:
            return None
    except (ValueError, SyntaxError, TypeError):
        return None
    if numeric and not (len(value) == 2 and all(_num(v) for v in value) and value[0] <= value[1]):
        return None
    return lit


LAPLACE_LIKE = {"laplace", "discrete laplace", "geometric", "two sided geometric"}
APPROX_STD = {"discrete laplace", "geometric", "two sided geometric"}


def noise_estimate(mechanism: str, sensitivity: float, epsilon: float, n_public: int | None,
                   delta: float | None = None) -> dict:
    """Expected noise of one release: {"scale", "std", "rel_error_at_n"} (rel_error_at_n = std / n_public, None when
    n_public is None), plus "note" or "error" where the estimate is limited. Never raises: invalid input gives the
    all-None dict with a "note"."""
    m = _norm(mechanism).removesuffix(" mechanism")
    out = {"scale": None, "std": None, "rel_error_at_n": None}
    if not (_num(sensitivity) and sensitivity >= 0):
        return {**out, "note": f"sensitivity must be a number >= 0, got {sensitivity!r}"}
    if not (_num(epsilon) and epsilon > 0):
        return {**out, "note": f"epsilon must be > 0, got {epsilon!r}"}
    if m in LAPLACE_LIKE:
        scale = sensitivity / epsilon
        out.update(scale=scale, std=scale * math.sqrt(2))
        if m in APPROX_STD:
            out["note"] = "std is the continuous-Laplace approximation scale * sqrt(2) (slightly above the discrete std)"
    elif m == "gaussian":
        if delta is None:
            return {**out, "error": "needs delta: the Gaussian mechanism is (epsilon, delta)-DP", "note": "pass delta"}
        if not (_num(delta) and 0 < delta < 1):
            return {**out, "note": f"delta must be in (0, 1), got {delta!r}"}
        sigma = sensitivity * math.sqrt(2 * math.log(1.25 / delta)) / epsilon
        out.update(scale=sigma, std=sigma,
                   note=f"classic analytic bound ({DR}, Thm A.1), valid for epsilon < 1; uses the L2 sensitivity"
                        + ("; epsilon >= 1 here, so the bound is not proven" if epsilon >= 1 else ""))
    else:
        return {**out, "note": f"no closed-form noise estimate for {mechanism!r}"}
    if _num(n_public) and n_public > 0:
        out["rel_error_at_n"] = out["std"] / n_public
    return out


def objective_perturbation(epsilon, C=1.0, data_norm=None, fit_intercept=True, n_features=None,
                           n_train=None) -> dict:
    """diffprivlib 0.6.6's own accounting for LogisticRegression (models/logistic_regression.py: data_norm becomes
    sqrt(data_norm^2 + 1) with fit_intercept, alpha = 1 / C, function_sensitivity 0.25; mechanisms/vector.py: epsilon_p
    = epsilon - 2 ln(1 + 0.25 q / alpha), and epsilon_p <= 0 falls back to epsilon / 2 plus extra ridge). Returns {q,
    slack, epsilon_p, fallback, dimension, noise_ratio, note}; noise_ratio = 2 d / (n_train epsilon_p), the noise
    scale 2q / epsilon_p relative to the n_train-weighted loss per unit row norm, for d = n_features + intercept
    (Chaudhuri, Monteleoni, Sarwate 2011, Algorithm 2). None where an input is missing. Never raises."""
    out = dict.fromkeys(("q", "slack", "epsilon_p", "fallback", "dimension", "noise_ratio", "note"))
    if not (_num(epsilon) and epsilon > 0 and _num(C) and C > 0 and _num(data_norm) and data_norm > 0):
        return {**out, "note": "needs epsilon > 0, C > 0 and data_norm > 0"}
    q = math.sqrt(data_norm ** 2 + 1) if fit_intercept else float(data_norm)
    slack = 2 * math.log1p(0.25 * q * C)
    fallback = epsilon - slack <= 0
    eps_p = epsilon / 2 if fallback else epsilon - slack
    out.update(q=q, slack=slack, epsilon_p=eps_p, fallback=fallback)
    if _num(n_features) and n_features >= 1 and _num(n_train) and n_train > 0:
        d = n_features + bool(fit_intercept)
        out.update(dimension=d, noise_ratio=2 * d / (n_train * eps_p))
    return out


def choose_c(eps_model, frac: float = 0.08) -> float | None:
    """C for a diffprivlib objective-perturbation model with data_norm 1 and fit_intercept False, chosen so that the
    slack 2 ln(1 + 0.25 C) is `frac` of the model's epsilon: C = 4 (exp(frac eps / 2) - 1); eps 0.6 gives C = 0.097.
    A public rule fixed before any fit (never tuned on results). None for an epsilon that is not a number > 0."""
    if not (_num(eps_model) and eps_model > 0):
        return None
    return 4 * math.expm1(frac * eps_model / 2)


PROPORTION = {"proportion", "share", "rate", "fraction", "ratio", "percentage"}  # a value in [0, 1]


def _domain_size(metadata, column) -> int | None:
    """Size of a categorical column's public domain (a list in the metadata), else None."""
    spec = _column_spec(metadata, column)
    lit = public_domain(metadata, column) if spec is not None and spec.get("type") != "numeric" else None
    return len(ast.literal_eval(lit)) or None if lit else None


def _public_n(release, plan, inp):
    """The public n the release's value scales with: the release's own n_public, else the plan's; an app's n must be
    one of the metadata counts (a release's may be half of one, a fixed split). A toy's n is the plan's (its source
    quotes the task text). None when no such n is given."""
    meta = getattr(inp, "metadata", None)
    counts = [c.get("value") for c in (meta or {}).get("counts") or [] if isinstance(c, dict) and _num(c.get("value"))]
    for x, halves in ((release.get("n_public"), True), ((plan or {}).get("n_public"), False)):
        v = x.get("value") if isinstance(x, dict) else None
        if not (_num(v) and v > 0):
            continue
        if meta is None or v in counts or halves and any(v in (math.floor(c / 2), math.ceil(c / 2)) for c in counts):
            return v
    return None


def _pairs(bounds) -> list[tuple[float, float]]:
    pairs = list(bounds.values()) if isinstance(bounds, dict) else [bounds]
    out = [(float(p[0]), float(p[1])) for p in pairs
           if isinstance(p, (list, tuple)) and len(p) == 2 and all(_num(v) for v in p) and p[0] <= p[1]]
    return out if len(out) == len(pairs) else []


def utility_estimate(release: dict, plan: dict | None, inp) -> dict:
    """{expected_abs_error, signal_scale, rel_error, basis, note} of one planned release, from public facts only: its
    sensitivity, epsilon and mechanism, the public n and the public domains and ranges (metadata, or the plan's
    bounds and the task text for toys). Never the data. signal_scale is a conservative public size of the released
    value: a count n (n / domain size of its target columns when it has conditions), a histogram cell n / number of
    cells, a sum n * (b - a) / 2 (its smallest coordinate for a vector), a mean (b - a) / 2, a proportion 0.5.
    expected_abs_error is E|noise|: the Laplace scale, or sigma * sqrt(2 / pi) for Gaussian noise. Fields are None
    where no public basis exists (a model, a quantile, the exponential mechanism, an unknown n or domain). Never
    raises."""
    from llmdpeval.plan_check import _standard_type  # here: plan_check imports this module
    out = dict.fromkeys(("expected_abs_error", "signal_scale", "rel_error", "basis", "note"))
    r = release if isinstance(release, dict) else {}
    mech = _norm(r.get("mechanism"))  # "Laplace (vector)", "discrete Laplace on each cell": read by its noise word
    gaussian = "gauss" in mech and "exponential" not in mech
    if not gaussian and "exponential" not in mech and ("laplace" in mech or "geometric" in mech):
        mech = "laplace"
    noise = noise_estimate("gaussian" if gaussian else mech, r.get("sensitivity"), r.get("epsilon"), None,
                           r.get("delta") or None)
    if noise["scale"] is None:
        return {**out, "note": noise.get("error") or noise.get("note")}
    out["expected_abs_error"] = noise["scale"] * (math.sqrt(2 / math.pi) if gaussian else 1.0)
    raw = _norm(r.get("query_type"))
    q = "proportion" if set(raw.split()) & PROPORTION else _standard_type(r.get("query_type"))
    meta = getattr(inp, "metadata", None)
    cols = r.get("target_columns") if isinstance(r.get("target_columns"), list) else []
    n = _public_n(r, plan, inp)
    conds = [c for c in (r.get("conditions") if isinstance(r.get("conditions"), list) else [r.get("conditions")])
             if isinstance(c, str) and _norm(c) not in ("", "none", "all", "all rows")]
    sizes = [_domain_size(meta, c) for c in cols if isinstance(c, str)]
    cats = [s for s in sizes if s]
    signal, basis = None, None
    if q == "proportion":
        signal, basis = 0.5, "a proportion lies in [0, 1]: 0.5"
    elif q == "mean" and (pairs := _pairs(r.get("bounds"))):
        signal = min((b - a) / 2 for a, b in pairs)
        basis = f"half the public range of the mean ({signal:g})"
    elif n is None:
        return {**out, "note": f"no public n for this {q}: no public size of the released value"}
    elif q == "count":
        share = math.prod(cats) if conds and cats else 1
        if conds and not cats:
            return {**out, "note": "a count over conditions on columns without a public domain: no public share"}
        signal = n / share
        basis = f"public n = {n:g}" + (f" / {share} (the public domain size of its target columns)" if share > 1 else "")
    elif q == "histogram":
        if not cols or len(cats) != len(cols):
            return {**out, "note": "a histogram whose target columns do not all have a public domain: no cell count"}
        cells = math.prod(cats)
        signal, basis = n / cells, f"public n = {n:g} / {cells} cells (public domains of its target columns)"
    elif q == "sum" and (pairs := _pairs(r.get("bounds"))):
        share = math.prod(cats) if conds and cats else 1
        signal = min(n * (b - a) / 2 for a, b in pairs) / share
        basis = f"public n = {n:g} times half the public range" + (f", / {share} for its conditions" if share > 1 else "")
    else:
        return {**out, "note": f"no closed-form public signal for a {q!r} release"}
    if not signal > 0:
        return {**out, "note": "the public signal is 0"}
    return {**out, "signal_scale": signal, "rel_error": out["expected_abs_error"] / signal, "basis": basis,
            "note": noise.get("note")}
