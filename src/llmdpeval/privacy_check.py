"""Static privacy check of a generated script: high-precision rules drawn from failures seen in hand-graded
scripts. Used as repair feedback for scripts that run, and by app_grade as flags. A flag is a reason to look, not a
grade: each rule was measured on hand-graded scripts and kept only if it had no false positive there.

  check(code, stdout=None, budget=1.0, delta_zero=True, replace_one=True) -> [{"rule", "line", "detail", "message"}]
  feedback(flags) -> one text block the LLM can act on

The analysis is a small flow-sensitive taint pass over the AST, per function, in statement order. Labels:
  npw   weights of a model trained without DP (sklearn estimator, torch/numpy training loop with no noise)
  npd   anything computed from npw (predictions, accuracies)
  scaled  statistics of the private data (min/max/std/quantile, fitted scalers) and what is computed from them
  noisy   output of a DP mechanism or a noise draw
  mask / subset / gsize   a boolean row filter, rows selected by it, and the size of such a selection
  submean  a mean over a boolean subset or a groupby (its row count is private) and what is computed from it
  rawstat  a statistic of un-noised arrays (A.T @ B Gram / cross products, var / std / cov) and what is computed from
           it, until a noise draw is added to it (raw_release: a dp_* value that still carries it)
"""
import ast
import json
import re

NOISE_ATTRS = {"laplace", "normal", "gamma", "exponential", "gumbel", "geometric", "randomise", "randomize",
               "standard_normal", "normal_", "release", "invoke"}
SKLEARN_MODEL_MODULES = ("sklearn.linear_model.", "sklearn.svm.", "sklearn.ensemble.", "sklearn.tree.",
                         "sklearn.neighbors.", "sklearn.naive_bayes.", "sklearn.neural_network.")
SCALERS = {"StandardScaler", "MinMaxScaler", "RobustScaler", "MaxAbsScaler", "scale", "minmax_scale", "robust_scale",
           "maxabs_scale", "QuantileTransformer", "PowerTransformer"}
STAT_ATTRS = {"min", "max", "std", "quantile", "nanmin", "nanmax", "nanstd", "ptp", "percentile", "nanpercentile",
              "nanquantile", "amin", "amax", "var", "nanvar"}
DPL_MEAN_LIKE = {"mean", "nanmean", "var", "nanvar", "std", "nanstd"}  # diffprivlib: n of the input is public
DPL_NEED_BOUNDS = DPL_MEAN_LIKE | {"sum", "nansum", "median", "quantile", "percentile"}
MESSAGES = {
    "nonprivate_model": "A model is trained on private rows without DP ({detail}). The trained model is itself a "
                        "release, and accuracies or other values computed from its predictions are not private even "
                        "if noise is added afterwards. Train the released model with a DP mechanism (e.g. diffprivlib "
                        "LogisticRegression with data_norm and public bounds, or objective/output perturbation) and "
                        "compute every DP output from that model.",
    "private_bounds": "Bounds, scaling or standardisation computed from the private data ({detail}) feed a DP "
                      "mechanism, so its sensitivity depends on individual rows. Use only the public bounds/domains "
                      "given in the task to clip and scale.",
    "missing_bounds": "{detail} is called without public bounds, so diffprivlib takes them from the data (a privacy "
                      "leak). Pass the public bounds (data_norm for LogisticRegression, bounds_X/bounds_y for "
                      "LinearRegression, bounds for tools).",
    "group_size_public": "The size of a private subgroup ({detail}) is used as if it were public. Only the total number "
                         "of rows is public: release a noisy count for each group (or a noisy numerator and a noisy "
                         "denominator) and divide the noisy values.",
    "add_remove_calibration": "{detail}: this is calibrated for add/remove-one neighbours, but the task uses replace-one "
                              "(the number of rows is public). Under replace-one a histogram or count changes by up to "
                              "2 in L1 (use d_in=2 / contributions=2), and per-group releases do not compose in "
                              "parallel (a row can move between groups): add their epsilons.",
    "unused_noise": "Noise is drawn into `{detail}` but never used, so the value released in its place has no noise. "
                    "Add the noise to the released value.",
    "positive_delta": "The task requires delta = 0, but the code sets {detail}. Use a pure-DP mechanism (Laplace, "
                      "discrete Laplace, exponential) with delta = 0.",
    "dp_equals_true": "The output's DP value equals the true value for {detail}: that release has no noise.",
    "seeded_noise": "{detail} fixes the random seed, so the noise is known to anyone who runs the code and the true "
                    "value can be recovered. Do not seed the noise of a DP release (use an unseeded generator).",
    "over_budget": "The output's epsilon_total is {detail}, over the budget of epsilon = {budget:g}.",
    "raw_release": "{detail} is computed from a statistic of the private arrays with no noise on its path (a Gram or "
                   "cross-product matrix such as X.T @ X, or a variance / standard deviation of private values), so "
                   "that part of the released value is not private. Compute it only from noisy releases and public "
                   "facts: for example add noise to X.T @ X and X.T @ y (noisy sufficient statistics) and derive the "
                   "coefficients and standard errors from the noisy matrices, or simulate the release's own noise.",
}
MESSAGES["private_denominator"] = (
    "{detail}: a mean (or a difference of means) over a subgroup whose size is private is noised as one number with a "
    "sensitivity that assumes a large known group (such as 1/n or 2/n). One person can change a mean over a small "
    "group by the whole value range. Release a noisy sum and a noisy count for each group and divide them.")
MESSAGES["vector_per_entry"] = (
    "{detail}: one individual adds to several entries of this vector (one per stacked group sum, count or column), "
    "so its L1 sensitivity is the per-entry value times the number of entries a row touches (and twice that under "
    "replace-one). Use the vector's L1 sensitivity, or clip each row's contribution and calibrate to that clip.")
MEAN_CALLS = {"mean", "nanmean", "average"}
STACK_CALLS = {"column_stack", "hstack", "concatenate", "c_"}
PASS_CALLS = {"to_numpy", "values", "flatten", "ravel", "astype", "reshape", "copy", "tolist", "fillna", "reindex",
              "sort_index", "reset_index", "to_list", "array", "asarray"}
N_NAME = re.compile(r"(?i)^n(_\w+)?$|count|size|len|rows")  # a row count in a denominator
RAW_STATS = {"var", "nanvar", "std", "nanstd", "cov", "corrcoef"}  # raw_release: a spread statistic of private values
SHAPE_ONLY = {"zeros_like", "ones_like", "empty_like", "full_like"}  # values not taken from the argument
TRUE_ENTRY = re.compile(r"(?i)(^|_)(true|exact|raw|clean|orig\w*|own|nonpriv\w*|non_private)(_|$)")  # a dict entry


def _qual(node, aliases):
    """Dotted name of a Name/Attribute chain with import aliases resolved, else None."""
    if isinstance(node, ast.Name):
        return aliases.get(node.id, node.id)
    if isinstance(node, ast.Attribute):
        base = _qual(node.value, aliases)
        return f"{base}.{node.attr}" if base else None
    return None


def _aliases(tree):
    out = {}
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            for a in n.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(n, ast.ImportFrom) and n.module:
            for a in n.names:
                out[a.asname or a.name] = f"{n.module}.{a.name}"
    return out


def _attr(call):
    return call.func.attr if isinstance(call, ast.Call) and isinstance(call.func, ast.Attribute) else None


def _transposed(node) -> bool:
    """A.T, A.transpose() or np.transpose(A): the left factor of a Gram / cross-product matrix."""
    return isinstance(node, ast.Attribute) and node.attr == "T" or isinstance(node, ast.Call) and (
        _attr(node) == "transpose" or isinstance(node.func, ast.Attribute) and node.func.attr == "transpose")


def _const_num(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool)


WEIGHT_NAME = re.compile(r"(?i)^(w|ws|weights?|theta|beta|coefs?|params?|model|clf|w_\w+|\w+_w|\w*model\w*)$")
TRAIN_TEXT = re.compile(r"\.backward\(\)|torch\.optim|\bminimize\(|\blstsq\(|linalg\.solve\(|^\s*(w|weights?|theta|beta|coef)\w*\s*-=|\.fit\(", re.M)
VECTOR_METRICS = {"l1_distance", "l2_distance", "absolute_distance", "linf_distance"}
DATASET_METRICS = {"symmetric_distance", "change_one_distance", "insert_delete_distance", "hamming_distance",
                   "symmetric_id_distance", "change_one_id_distance"}
PLAIN_CALLS = {"float", "int", "abs", "round", "min", "max", "pow"}  # builtins that hide no metric
SCALE_KWARGS = {"bounds", "bounds_X", "bounds_y", "bounds_x", "data_norm", "lower", "upper", "scale", "sensitivity",
                "clip", "clip_norm", "norm"}


class _Checker:
    def __init__(self, tree, replace_one, delta_zero):
        self.tree, self.replace_one, self.delta_zero = tree, replace_one, delta_zero
        self.aliases = _aliases(tree)
        self.flags = []
        self.funcs = {n.name: n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.summary = {name: self._summarize(f) for name, f in self.funcs.items()}
        self.has_change_one = bool(re.search(r"change_one|hamming|ChangeOne", ast.unparse(tree)))
        # lines near a vector-metric space (l1/l2/absolute distance): there d_in is a sensitivity, not a row count
        self.metric_lines = {getattr(n, "lineno", 0) for n in ast.walk(tree) if isinstance(n, ast.Call) and
                             (_attr(n) or "") in ("l1_distance", "l2_distance", "absolute_distance")}
        # name -> assigned values, to find a measurement's input metric (Task 8 step 0). ponytail: one namespace for
        # the whole script (no scopes); a name reused for a dataset metric only makes the rule fire, as before
        self.assigns = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        self.assigns.setdefault(t.id, []).append(n.value)
        self.private_model = False   # any sign of a DP-trained model
        self.trainers = []           # (line, detail) of non-private training
        self.memo, self.ret_cache, self.active, self.returns = {}, {}, set(), []

    # ---- classification of calls -------------------------------------------------------------------------------
    def q(self, call):
        return _qual(call.func, self.aliases) or ""

    def is_noise(self, call):
        q = self.q(call)
        return (_attr(call) in NOISE_ATTRS or q.startswith(("diffprivlib.tools.", "diffprivlib.mechanisms."))
                or ("laplace" in q.lower() and q.endswith(".rvs")))

    def is_opendp_chain(self, node):
        for n in ast.walk(node):
            if isinstance(n, ast.Call):
                a = _attr(n) or (n.func.id if isinstance(n.func, ast.Name) else "")
                if a.startswith(("make_", "then_")) or a == "binary_search_chain":
                    return True
        return False

    def _summarize(self, fn):
        """noise: draws noise or calls a DP mechanism/model; trainer: fits a model with no noise;
        noisy_trainer: fits with noise (noisy GD, objective/output perturbation); chain: builds an OpenDP measurement."""
        qs = [(_attr(c), _qual(c.func, self.aliases) or "") for c in ast.walk(fn) if isinstance(c, ast.Call)]
        noise = any(a in NOISE_ATTRS or q.startswith(("diffprivlib.tools.", "diffprivlib.mechanisms.",
                                                         "diffprivlib.models.")) for a, q in qs)
        text = ast.unparse(fn)
        noise = noise or bool(re.search(r"then_laplace|make_laplace|then_gaussian|make_gaussian|then_geometric|"
                                        r"\.release\(\)|report_noisy", text))
        fit = bool(TRAIN_TEXT.search(text)) or any(q.startswith(SKLEARN_MODEL_MODULES) for _, q in qs)
        # trains with noise: a training loop that draws noise (noisy GD), or a DP-named helper that trains/calls a
        # trainer and draws noise (objective/output perturbation, noisy sufficient statistics)
        loops = [l for l in ast.walk(fn) if isinstance(l, (ast.For, ast.While))]
        noisy_loop = any(re.search(r"grad|backward|\.step\(|-=", ast.unparse(l)) and any(
            isinstance(c, ast.Call) and _attr(c) in NOISE_ATTRS for c in ast.walk(l)) for l in loops)
        dp_named = bool(re.search(r"(?i)dp|privat|nois|perturb|objective", fn.name))
        calls_helper = any(isinstance(c, ast.Call) and isinstance(c.func, ast.Name) and re.search(
            r"(?i)fit|train|logreg|ols|regress", c.func.id) for c in ast.walk(fn))
        noisy_trainer = noise and (noisy_loop or dp_named and (fit or calls_helper))
        return {"noise": noise, "trainer": fit and not noise, "noisy_trainer": noisy_trainer,
                "chain": self.is_opendp_chain(fn)}

    def flag(self, rule, node, detail):
        line = getattr(node, "lineno", 0)
        if not any(f["rule"] == rule and f["line"] == line for f in self.flags):
            self.flags.append({"rule": rule, "line": line, "detail": detail})

    @staticmethod
    def _derive(s):
        return (s - {"npw"}) | ({"npd"} if "npw" in s else set())

    # ---- labels of an expression -------------------------------------------------------------------------------
    def labels(self, e, env):
        """Memoised per statement (env does not change inside one statement)."""
        if e is None:
            return set()
        if id(e) not in self.memo:
            self.memo[id(e)] = self._labels(e, env)
        r = self.memo[id(e)]
        return [set(x) for x in r] if isinstance(r, list) else set(r)

    def flat(self, e, env):
        r = self.labels(e, env)
        return set().union(*r) if isinstance(r, list) else r

    def _labels(self, e, env):
        if isinstance(e, ast.Name):
            return set(env.get(e.id, ()))
        if isinstance(e, ast.Constant):
            return set()
        if isinstance(e, ast.Call):
            return self.call_labels(e, env)
        if isinstance(e, ast.Subscript):
            if isinstance(e.value, ast.Attribute) and e.value.attr == "shape":
                return {"gsize"} if "subset" in self.flat(e.value.value, env) else set()
            if isinstance(e.value, ast.Call) and _attr(e.value) == "value_counts":
                return {"gsize"}
            base = self.flat(e.value, env)
            sl = self.flat(e.slice, env)
            subset = any(isinstance(n, ast.Compare) for n in ast.walk(e.slice)) or "mask" in sl
            return (base - {"mask"}) | ({"subset"} if subset else set())
        if isinstance(e, ast.Attribute):
            base = self.flat(e.value, env)
            if e.attr in ("shape", "size"):
                return {"gsize"} if "subset" in base else set()
            if e.attr in ("index", "columns", "dtype", "dtypes", "ndim"):
                return set()
            return base
        if isinstance(e, ast.Compare):
            parts = set().union(*(self.flat(x, env) for x in [e.left, *e.comparators]))
            return self._derive(parts) - {"subset", "gsize", "scaled"} | {"mask"}
        if isinstance(e, ast.BinOp):
            left, right = self.flat(e.left, env), self.flat(e.right, env)
            noisy = ["noisy" in left or self.contains_noise(e.left, env),
                     "noisy" in right or self.contains_noise(e.right, env)]
            if isinstance(e.op, ast.MatMult) and _transposed(e.left) and not any(noisy):
                return self._derive(left | right) - {"subset", "mask"} | {"rawstat"}  # A.T @ B on un-noised arrays
            if isinstance(e.op, ast.Div) and noisy[0] and "gsize" in right and not noisy[1]:
                self.flag("group_size_public", e, f"`{ast.unparse(e.right)[:60]}` as the denominator of a noisy value")
            if isinstance(e.op, (ast.Add, ast.Sub)) and any(noisy) and not all(noisy):
                other = right if noisy[0] else left
                if "npd" in other:
                    self.flag("nonprivate_model", e, f"noise added to `{ast.unparse(e)[:60]}`, computed from a "
                                                     "non-private model")
                if "npw" in other:
                    self.private_model = True  # output perturbation of the weights
                # adding a noisy release (not a fresh draw) to a raw statistic leaves the raw part un-noised
                draw = self.is_draw(e.left if noisy[0] else e.right, env)
                if draw and "submean" in other:
                    for n in self.resolved(e.left if noisy[0] else e.right):
                        if isinstance(n, ast.Call) and self.is_noise(n):
                            self.check_denominator(n, ast.unparse(e.right if noisy[0] else e.left)[:50], e)
                return {"noisy"} | (set() if draw else other & {"rawstat"})
            if isinstance(e.op, (ast.BitAnd, ast.BitOr)):
                return left | right
            out = self._derive(left | right) - {"subset", "mask"}
            if isinstance(e.op, (ast.Mult, ast.Div)) and "noisy" in left | right:
                out -= {"gsize"}
            return out
        if isinstance(e, ast.Tuple) and isinstance(getattr(e, "ctx", None), ast.Load):
            return [self.flat(x, env) for x in e.elts]
        if isinstance(e, ast.Lambda):
            return {"measfn"} if self.is_opendp_chain(e) else set()
        if isinstance(e, ast.Dict):  # as below, but an entry named as a true / exact value keeps its rawstat to itself
            out = set()
            for k, v in zip(e.keys, e.values):
                lab = self.flat(k, env) | self.flat(v, env)
                named = [x.value if isinstance(x, ast.Constant) and isinstance(x.value, str) else
                         x.id if isinstance(x, ast.Name) else "" for x in (k, v)]
                out |= lab - {"rawstat"} if any(TRUE_ENTRY.search(t) for t in named) else lab
            return self._derive(out) - {"subset", "scaler", "dpmodel", "meas", "measfn"}
        out = set()
        for c in ast.iter_child_nodes(e):
            if isinstance(c, ast.expr):
                out |= self.flat(c, env)
        return self._derive(out) - {"subset", "scaler", "dpmodel", "meas", "measfn"}

    def contains_noise(self, e, env):
        for n in ast.walk(e):
            if isinstance(n, ast.Call) and (self.is_noise(n) or (isinstance(n.func, ast.Name) and (
                    self.summary.get(n.func.id, {}).get("noise") or "meas" in env.get(n.func.id, ())))):
                return True
        return False

    def args_of(self, call):
        return list(call.args) + [k.value for k in call.keywords]

    def scale_args(self, call, skip_first):
        """Arguments that set bounds/scale/sensitivity: keywords in SCALE_KWARGS, positional args after the first."""
        out = [k.value for k in call.keywords if k.arg in SCALE_KWARGS]
        return out + list(call.args[1 if skip_first else 0:])

    def check_scale(self, call, env, what, skip_first=True):
        for a in self.scale_args(call, skip_first):
            lab = self.flat(a, env)
            if "scaled" in lab:
                self.flag("private_bounds", call, f"`{ast.unparse(a)[:60]}` sets the bounds/scale of {what}")
            if "gsize" in lab and "noisy" not in lab:
                self.flag("group_size_public", call, f"`{ast.unparse(a)[:60]}` in {what}")

    def check_npd(self, call, env, what):
        for a in self.args_of(call):
            if "npd" in self.flat(a, env):
                self.flag("nonprivate_model", call, f"`{ast.unparse(a)[:60]}` passed to {what}, computed from a "
                                                    "non-private model")

    def assigned(self, name):
        return [n.value for n in ast.walk(self.tree) if isinstance(n, ast.Assign)
                and any(isinstance(t, ast.Name) and t.id == name for t in n.targets)]

    def int_like(self, e) -> bool:
        """An int constant, len(...) / int(...), or a name every assignment of which is one of those."""
        if _const_num(e):
            return float(e.value).is_integer()
        if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in ("len", "int"):
            return True
        if isinstance(e, ast.Name):
            vals = self.assigned(e.id)
            return bool(vals) and all(not isinstance(v, ast.Name) and self.int_like(v) for v in vals)
        return False

    def factor_ge2(self, e) -> bool:
        """A constant >= 2, k * K with an int constant k >= 2 and K int-like, or a name every assignment of which is
        one of those."""
        if _const_num(e):
            return e.value >= 2
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
            return any(_const_num(x) and x.value >= 2 and float(x.value).is_integer() and self.int_like(y)
                       for x, y in ((e.left, e.right), (e.right, e.left)))
        if isinstance(e, ast.Name):
            vals = self.assigned(e.id)
            return bool(vals) and all(not isinstance(v, ast.Name) and self.factor_ge2(v) for v in vals)
        return False

    def halved_epsilon(self, c) -> bool:
        """The histogram's epsilon= (or every assignment of the name passed) is, at the top level, an epsilon value
        (a name, attribute or constant) divided by a factor >= 2 (factor_ge2), or times 0.5: the replace-one
        factor Delta = 2 (2K for K contributions) of a sensitivity-1 histogram is paid."""
        eps = next((k.value for k in c.keywords if k.arg == "epsilon"), None)
        if eps is None:
            return False
        plain = (ast.Name, ast.Attribute, ast.Constant)

        def ok(e):
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div) and isinstance(e.left, plain):
                return self.factor_ge2(e.right)
            if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Mult):
                return any(_const_num(x) and x.value == 0.5 and isinstance(y, plain)
                           for x, y in ((e.left, e.right), (e.right, e.left)))
            return False
        if ok(eps):
            return True
        vals = self.assigned(eps.id) if isinstance(eps, ast.Name) else []
        return bool(vals) and all(ok(v) for v in vals)

    def call_labels(self, c, env):
        q, a = self.q(c), _attr(c)
        recv = self.flat(c.func.value, env) if isinstance(c.func, ast.Attribute) else set()
        kw = {k.arg for k in c.keywords}
        name = q.rsplit(".", 1)[-1]
        if q.startswith("diffprivlib.models."):
            self.private_model = True
            need = {"LogisticRegression": ["data_norm"], "LinearRegression": ["bounds_X", "bounds_y"],
                    "GaussianNB": ["bounds"]}.get(name, [])
            missing = [k for k in need if k not in kw]
            # the model constructors are keyword-only: a positional argument raises TypeError (a *args can be empty)
            if missing and not [x for x in c.args if not isinstance(x, ast.Starred)]:
                self.flag("missing_bounds", c, f"diffprivlib {name} (no {', '.join(missing)})")
            self.check_scale(c, env, f"diffprivlib {name}", skip_first=False)
            return {"dpmodel"}
        if q.startswith("diffprivlib.tools."):
            if name in DPL_NEED_BOUNDS and "bounds" not in kw:
                self.flag("missing_bounds", c, f"diffprivlib tools.{name}")
            if name in DPL_MEAN_LIKE and c.args and "subset" in self.flat(c.args[0], env):
                self.flag("group_size_public", c, f"tools.{name} on the subgroup `{ast.unparse(c.args[0])[:40]}` "
                                                  "(its length is treated as public)")
            if name.startswith("histogram") and self.replace_one and not self.halved_epsilon(c):
                self.flag("add_remove_calibration", c, f"diffprivlib tools.{name} (sensitivity 1)")
            self.check_scale(c, env, f"tools.{name}")
            self.check_npd(c, env, f"tools.{name}")
            return {"noisy"}
        if self.is_noise(c):
            self.check_scale(c, env, "a noise draw")
            vals = [x for x in c.args[:1]] + [k.value for k in c.keywords if k.arg in ("value", "loc")]
            if any("submean" in self.flat(x, env) and "noisy" not in self.flat(x, env) for x in vals):
                self.check_denominator(c, ast.unparse(vals[0])[:50])
            return {"noisy"}
        if isinstance(c.func, ast.Name) and "meas" in env.get(c.func.id, ()):
            self.check_npd(c, env, "an OpenDP measurement")
            return {"noisy"}
        if isinstance(c.func, ast.Name) and "measfn" in env.get(c.func.id, ()):
            return {"meas"}
        if a.startswith(("make_", "then_")) if a else False:
            for k in c.keywords:
                if k.arg == "bounds" and "scaled" in self.flat(k.value, env):
                    self.flag("private_bounds", c, f"`{ast.unparse(k.value)[:60]}` as OpenDP bounds")
            if a in ("make_clamp", "then_clamp") and c.args and "scaled" in self.flat(c.args[-1], env):
                self.flag("private_bounds", c, f"`{ast.unparse(c.args[-1])[:60]}` as OpenDP clamp bounds")
            return {"meas"}
        if a == "fit" and "dpmodel" in recv:
            for x in c.args[:1]:
                if "scaled" in self.flat(x, env):
                    self.flag("private_bounds", c, f"`{ast.unparse(x)[:60]}` (scaled with private statistics) "
                                                   "is the DP model's training data")
            return {"dpmodel"}
        if q.startswith(SKLEARN_MODEL_MODULES) or (q.startswith("torch.nn.") and name[:1].isupper()
                                                   and name not in ("Module", "Parameter")):
            self.trainers.append((c.lineno, f"{q.split('.')[0]} {name}"))
            return {"npw"}
        if q.startswith("sklearn.preprocessing.") and name in SCALERS:
            return {"scaler"} if name[:1].isupper() else {"scaled"}
        if a in ("fit_transform", "transform") and "scaler" in recv:
            return {"scaled"}
        if a in ("fit", "fit_transform") and "scaler" in recv:
            return {"scaler"}
        if a == "fit" and "npw" in recv:
            return {"npw"}
        if a in ("predict", "predict_proba", "decision_function", "score"):
            if "npw" in recv:
                return {"npd"}
            if "dpmodel" in recv:
                return set()
        if a == "value_counts" or (a in ("size", "count") and isinstance(c.func.value, ast.Call)
                                   and _attr(c.func.value) == "groupby"):
            return {"gsize"}
        if q == "len" and c.args:
            return {"gsize"} if "subset" in self.flat(c.args[0], env) else set()
        if q in ("numpy.sum", "numpy.count_nonzero") and c.args or (a == "sum" and not q.startswith("numpy.")):
            target = c.args[0] if q.startswith("numpy.") else c.func.value
            lab = self.flat(target, env)
            if "mask" in lab and "noisy" not in lab:
                return {"gsize"} | (lab & {"npd"})
        if name in SHAPE_ONLY and q.startswith("numpy."):
            return set()
        if q == "numpy.dot" and c.args and _transposed(c.args[0]) or a == "dot" and not q.startswith("numpy.") \
                and _transposed(c.func.value):
            parts = ([] if q == "numpy.dot" else [c.func.value]) + list(c.args)
            lab = set().union(*(self.flat(x, env) for x in parts))
            if "noisy" not in lab and not any(self.contains_noise(x, env) for x in parts):
                return self._derive(lab) - {"subset", "mask", "gsize"} | {"rawstat"}
        stat = a if a in STAT_ATTRS | RAW_STATS else name if q.startswith("numpy.") and name in STAT_ATTRS | RAW_STATS \
            else None
        if stat is not None:
            src = c.args[0] if q.startswith("numpy.") and c.args else (
                c.func.value if isinstance(c.func, ast.Attribute) else None)
            if src is not None and not isinstance(src, (ast.Constant, ast.List, ast.Tuple)):
                lab = self.flat(src, env)
                if "noisy" not in lab and (stat in STAT_ATTRS or not self.contains_noise(src, env)):
                    out = self._derive(lab) - {"subset", "mask", "gsize"}
                    if stat in RAW_STATS and not self.contains_noise(src, env):
                        out |= {"rawstat"}
                    return out | ({"scaled"} if stat in STAT_ATTRS else set())
        if a in MEAN_CALLS or q.startswith("numpy.") and name in MEAN_CALLS:
            src = c.args[0] if q.startswith("numpy.") and c.args else (
                c.func.value if isinstance(c.func, ast.Attribute) else None)
            if src is not None:
                lab = self.flat(src, env)
                grouped = "groupby(" in ast.unparse(src)
                if ("subset" in lab or grouped) and "noisy" not in lab:
                    return self._derive(lab) - {"subset", "gsize", "mask", "scaler", "dpmodel", "meas", "measfn"} \
                        | {"submean"}
        if isinstance(c.func, ast.Name) and c.func.id in self.funcs:
            return self.call_user(c, env)
        out = set(recv)
        for x in self.args_of(c):
            out |= self.flat(x, env)
        return self._derive(out) - {"subset", "gsize", "mask", "scaler", "dpmodel", "meas", "measfn"}

    def call_user(self, c, env):
        """Analyse the called function with the labels of its arguments; return the labels of its return value
        (a list for a tuple return)."""
        fn, s = self.funcs[c.func.id], self.summary[c.func.id]
        if s["noisy_trainer"]:
            self.private_model = True
            for x in self.args_of(c):
                if "scaled" in self.flat(x, env):
                    self.flag("private_bounds", c, f"`{ast.unparse(x)[:60]}` (scaled with private statistics) is "
                                                   f"the training data of `{fn.name}`")
        params = [p.arg for p in fn.args.args]
        penv = {p: self.flat(x, env) for p, x in zip(params, c.args)}
        penv.update({k.arg: self.flat(k.value, env) for k in c.keywords if k.arg in params})
        key = (fn.name, tuple(sorted((p, frozenset(v)) for p, v in penv.items())))
        if key in self.ret_cache:
            return self.ret_cache[key]
        if fn.name in self.active or len(self.active) > 6:
            return self._derive(set().union(*penv.values()) if penv else set())
        self.active.add(fn.name)
        self.returns.append([])
        memo = self.memo
        self.block(fn.body, dict(penv))
        self.memo = memo
        rets = self.returns.pop()
        self.active.discard(fn.name)
        tuples = [r for r in rets if isinstance(r, list)]
        if rets and len(tuples) == len(rets) and len({len(t) for t in tuples}) == 1:
            out = [set().union(*col) for col in zip(*tuples)]
        else:
            out = set().union(*[set().union(*r) if isinstance(r, list) else r for r in rets]) if rets else set()
        if s["trainer"]:
            self.trainers.append((c.lineno, f"`{fn.name}`"))
            ret_exprs = [n.value for n in ast.walk(fn) if isinstance(n, ast.Return) and n.value is not None]
            if isinstance(out, set) and ret_exprs and not out & {"npd", "noisy"}:
                out = out | {"npw"}  # a numpy/torch training helper returns the weights
            elif isinstance(out, list):
                elts = ret_exprs[-1].elts if ret_exprs and isinstance(ret_exprs[-1], ast.Tuple) else []
                out = [o | ({"npw"} if i < len(elts) and isinstance(elts[i], ast.Name)
                            and WEIGHT_NAME.match(elts[i].id) and not o & {"npd", "noisy"} else set())
                       for i, o in enumerate(out)]
        self.ret_cache[key] = out
        return out

    # ---- statements --------------------------------------------------------------------------------------------
    def const_of(self, e, depth=0):
        """A numeric constant e is, through names assigned exactly once to a constant expression; else None."""
        if _const_num(e):
            return float(e.value)
        if isinstance(e, ast.Name) and depth < 4 and len(self.assigns.get(e.id, [])) == 1:
            return self.const_of(self.assigns[e.id][0], depth + 1)
        if isinstance(e, ast.BinOp) and isinstance(e.op, (ast.Mult, ast.Div)):
            a, b = self.const_of(e.left, depth + 1), self.const_of(e.right, depth + 1)
            if a is not None and b is not None and (b != 0 or isinstance(e.op, ast.Mult)):
                return a * b if isinstance(e.op, ast.Mult) else a / b
        return None

    def per_row(self, e, depth=0) -> bool:
        """e is a constant divided by a row count (1 / n_test, 2.0 / len(df)), or a constant below 0.5 (8.35e-5)."""
        if isinstance(e, ast.Name) and depth < 4 and self.assigns.get(e.id):
            return all(self.per_row(v, depth + 1) for v in self.assigns[e.id])
        c = self.const_of(e)
        if c is not None:
            return 0 < c < 0.5
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div) and self.const_of(e.right) is not None \
                and not _const_num(e.left):  # (2 / n) / eps: a per-row sensitivity turned into a scale
            return self.per_row(e.left, depth + 1)
        if isinstance(e, ast.BinOp) and isinstance(e.op, ast.Div) and self.const_of(e.left) is not None:
            d = e.right
            return any(isinstance(x, ast.Call) and isinstance(x.func, ast.Name) and x.func.id == "len"
                       or isinstance(x, ast.Attribute) and x.attr in ("shape", "size")
                       or isinstance(x, ast.Name) and N_NAME.search(x.id) for x in ast.walk(d))
        return False

    def sensitivity_of(self, call):
        """The sensitivity= (or numpy scale=) expression of a noise call or of its mechanism's constructor."""
        for k in call.keywords:
            if k.arg in ("sensitivity", "scale"):
                return k.value
        if _attr(call) in ("laplace", "normal") and len(call.args) >= 2:
            return call.args[1]
        recv = call.func.value if isinstance(call.func, ast.Attribute) else None
        if isinstance(recv, ast.Name) and self.assigns.get(recv.id):
            # a name bound to several mechanisms: the largest constant sensitivity (ponytail: no scopes, as assigns)
            cands = [next((k.value for k in v.keywords if k.arg == "sensitivity"), None) if isinstance(v, ast.Call)
                     else None for v in self.assigns[recv.id]]
            if len(cands) == 1:
                return cands[0]
            consts = [(self.const_of(x), x) for x in cands if x is not None]
            if consts and len(consts) == len(cands) and all(v is not None for v, _ in consts):
                return max(consts, key=lambda t: t[0])[1]
            return None
        if isinstance(recv, ast.Call):
            return next((k.value for k in recv.keywords if k.arg == "sensitivity"), None)
        return None

    def check_denominator(self, call, what, node=None):
        """private_denominator: the noise of a subgroup mean is calibrated to a per-row value."""
        sens = self.sensitivity_of(call)
        if sens is not None and self.per_row(sens):
            self.flag("private_denominator", node or call, f"`{what}` noised with sensitivity/scale "
                                                           f"`{ast.unparse(sens)[:40]}`")

    def agg_k(self, e, depth=0) -> int:
        """How many group aggregates (group sums / counts / columns of one) e stacks: a lower bound on the entries one
        row adds to. 0 = not a group aggregate."""
        if depth > 8:
            return 0
        if isinstance(e, ast.Name):
            vals = self.assigns.get(e.id, [])
            return min((self.agg_k(v, depth + 1) for v in vals), default=0) if vals else 0
        if isinstance(e, ast.Subscript):
            sl = e.slice
            if isinstance(sl, ast.Constant) and isinstance(sl.value, str):
                return min(1, self.agg_k(e.value, depth + 1))
            return self.agg_k(e.value, depth + 1)
        if isinstance(e, ast.Attribute) and e.attr in ("values", "T"):
            return self.agg_k(e.value, depth + 1)
        if not isinstance(e, ast.Call):
            return 0
        a = _attr(e) or (e.func.id if isinstance(e.func, ast.Name) else "")
        if a in STACK_CALLS and e.args and isinstance(e.args[0], (ast.List, ast.Tuple)):
            ks = [self.agg_k(x, depth + 1) for x in e.args[0].elts]
            return sum(ks) if all(ks) else 0
        if a in PASS_CALLS:
            src = e.func.value if isinstance(e.func, ast.Attribute) and a not in ("array", "asarray") else (
                e.args[0] if e.args else None)
            return self.agg_k(src, depth + 1) if src is not None else 0
        if a in ("sum", "size", "count") and isinstance(e.func, ast.Attribute):
            recv = e.func.value
            text = ast.unparse(recv)
            grouped = "groupby(" in text or isinstance(recv, (ast.Subscript, ast.Name)) and any(
                "groupby(" in ast.unparse(v) for v in self.assigns.get(
                    (recv.value if isinstance(recv, ast.Subscript) else recv).id
                    if isinstance(recv.value if isinstance(recv, ast.Subscript) else recv, ast.Name) else "", []))
            if not grouped:
                return 0
            if a in ("size", "count") and not isinstance(recv, ast.Subscript):
                return 1
            if isinstance(recv, ast.Subscript):
                sl = recv.slice
                if isinstance(sl, ast.List):
                    return len(sl.elts)
                if isinstance(sl, ast.Constant):
                    return 1
                return 2  # a list of columns held in a name: at least two
            return 0
        if a == "bincount":
            return 1
        if isinstance(e.func, ast.Name) and e.func.id in self.funcs and re.search(
                r"\.add\.at\(|bincount\(|groupby\(", ast.unparse(self.funcs[e.func.id])):
            return 1
        return 0

    def vector_rule(self):
        """vector_per_entry: a noise call (sensitivity= on it, its mechanism or a DP helper) on a vector that stacks k >= 2
        group aggregates, with a constant sensitivity below k (2k under replace-one)."""
        for c in ast.walk(self.tree):
            if not isinstance(c, ast.Call):
                continue
            helper = isinstance(c.func, ast.Name) and self.summary.get(c.func.id, {}).get("noise")
            if not (self.is_noise(c) or helper) or not c.args:
                continue
            sens = next((k.value for k in c.keywords if k.arg == "sensitivity"), None)
            if sens is None and not helper:
                sens = self.sensitivity_of(c)
                if _attr(c) in ("laplace", "normal"):
                    continue  # a scale, not a sensitivity
            s = self.const_of(sens) if sens is not None else None
            if s is None:
                continue
            target = c.args[0]
            if isinstance(target, ast.Subscript):  # mech.randomise(sums[i, j])
                target = target.value
            k = self.agg_k(target)
            need = 2 * k if self.replace_one else k
            if k >= 2 and s < need:
                self.flag("vector_per_entry", c, f"`{ast.unparse(target)[:40]}` stacks {k} group aggregates "
                                                 f"(at least {need} in L1 per changed row) at sensitivity {s:g}")

    def is_draw(self, e, env) -> bool:
        """e is (or is assigned from) a noise draw / DP mechanism call: adding it to a raw statistic noises it."""
        return any(isinstance(n, ast.Call) and (self.is_noise(n) or isinstance(n.func, ast.Name) and bool(
            self.summary.get(n.func.id, {}).get("noise") or "meas" in env.get(n.func.id, ())))
            for n in self.resolved(e))

    def sink(self, key, value, env, node):
        """raw_release: a constant dp_* key whose value carries rawstat."""
        if isinstance(key, ast.Constant) and isinstance(key.value, str) and key.value.startswith("dp_") \
                and "rawstat" in self.flat(value, env):
            self.flag("raw_release", node, f"`{key.value}`")

    def assign(self, targets, value, env):
        lab = self.labels(value, env)
        for t in targets:
            if isinstance(t, ast.Subscript):
                self.sink(t.slice, value, env, t)
                root = t
                while isinstance(root, (ast.Subscript, ast.Attribute)):
                    root = root.value
                if isinstance(root, ast.Name) and self.is_draw(value, env):  # M[i, j] = raw[i, j] + noise
                    env[root.id] = env.get(root.id, set()) - {"rawstat"}
        if isinstance(value, ast.BinOp) and isinstance(value.op, ast.RShift) or (
                self.is_opendp_chain(value) and not self.contains_noise(value, env)
                and not isinstance(value, ast.Lambda)):  # `lambda s: make_laplace(.., scale=s)` is a factory
            lab = {"meas"}
        for t in targets:
            if isinstance(t, (ast.Tuple, ast.List)) and isinstance(lab, list) and len(lab) == len(t.elts):
                for el, l in zip(t.elts, lab):
                    self._bind(el, l, env)
            else:
                self._bind(t, set().union(*lab) if isinstance(lab, list) else lab, env)

    def _bind(self, t, lab, env):
        if isinstance(t, ast.Name):
            env[t.id] = set(lab)
        elif isinstance(t, ast.Starred):
            self._bind(t.value, lab, env)
        elif isinstance(t, (ast.Tuple, ast.List)):
            for el in t.elts:
                self._bind(el, lab, env)
        elif isinstance(t, (ast.Subscript, ast.Attribute)):  # x[...] = v / x.a = v: x keeps its labels and gains v's
            root = t
            while isinstance(root, (ast.Subscript, ast.Attribute)):
                root = root.value
            if isinstance(root, ast.Name):
                env[root.id] = env.get(root.id, set()) | (lab & {"scaled", "npw", "npd", "noisy", "rawstat"})

    def block(self, stmts, env):
        for s in stmts:
            self.stmt(s, env)

    def stmt(self, s, env):
        self.memo = {}
        if isinstance(s, (ast.Assign, ast.AnnAssign, ast.AugAssign, ast.Expr, ast.Return)):
            for d in ast.walk(s):  # {"dp_x": value} literals (the final JSON, or a dict that becomes part of it)
                if isinstance(d, ast.Dict):
                    for k, v in zip(d.keys, d.values):
                        if k is not None:
                            self.sink(k, v, env, v)
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            return  # analysed per call (call_user) and once on its own (run)
        if isinstance(s, ast.Assign):
            self.assign(s.targets, s.value, env)
        elif isinstance(s, ast.AnnAssign) and s.value is not None:
            self.assign([s.target], s.value, env)
        elif isinstance(s, ast.AugAssign):
            lab = self.flat(s.value, env)
            for n in ast.walk(s.target):
                if isinstance(n, ast.Name):
                    if ("noisy" in lab or self.contains_noise(s.value, env)) and "npw" in env.get(n.id, ()):
                        self.private_model = True
                    keep = env.get(n.id, set())
                    if isinstance(s.op, (ast.Add, ast.Sub)) and self.is_draw(s.value, env):
                        keep = keep - {"rawstat"}  # x += noise
                    env[n.id] = keep | lab
                    break
        elif isinstance(s, (ast.For, ast.AsyncFor)):
            self.assign([s.target], s.iter, env)
            self.block(s.body, env)
            self.block(s.orelse, env)
        elif isinstance(s, (ast.While, ast.If)):
            self.labels(s.test, env)
            self.block(s.body, env)
            after_body = {k: "rawstat" in v for k, v in env.items()}
            self.block(s.orelse, env)
            for k, v in env.items():  # raw_release, precision first: a branch that noises the name clears rawstat
                if "rawstat" in v and after_body.get(k) is False:
                    env[k] = v - {"rawstat"}
        elif isinstance(s, (ast.With, ast.AsyncWith)):
            self.block(s.body, env)
        elif isinstance(s, ast.Try):
            for b in (s.body, *[h.body for h in s.handlers], s.orelse, s.finalbody):
                self.block(b, env)
        elif isinstance(s, ast.Return) and s.value is not None:
            lab = self.labels(s.value, env)
            if self.returns:
                self.returns[-1].append(lab)
        elif isinstance(s, ast.Expr):
            lab = self.flat(s.value, env)
            c = s.value  # xs.append(v) / xs.extend(v) / d.update(v): xs gains v's labels
            if _attr(c) in ("append", "extend", "update", "insert") and isinstance(c.func.value, ast.Name):
                add = set().union(*(self.flat(x, env) for x in c.args)) if c.args else set()
                env[c.func.value.id] = env.get(c.func.value.id, set()) | (add & {"scaled", "npw", "npd", "noisy",
                                                                                   "rawstat"})

    def resolved(self, expr):
        """The nodes of expr and of the assignments of every name it reads, each name followed once (iterative: a
        long assignment chain cannot overflow the stack)."""
        seen, todo = set(), [expr]
        while todo:
            for x in ast.walk(todo.pop()):
                yield x
                if isinstance(x, ast.Name) and x.id in self.assigns and x.id not in seen:
                    seen.add(x.id)
                    todo.extend(self.assigns[x.id])

    def vector_input(self, expr) -> bool:
        """The measurement in expr is a plain OpenDP measurement on an absolute / L1 / L2 / Linf distance input (d_in
        is then a sensitivity, not a row count). Not when a dataset metric is in sight, nor when the input may hide one:
        a `>>` chain, make_chain_*, or a call that is not OpenDP's (a helper function; fix round 1, I2)."""
        found, star = set(), any(v.startswith("opendp") and v.endswith(".*") for v in self.aliases.values())
        for x in self.resolved(expr):
            if isinstance(x, ast.BinOp) and isinstance(x.op, ast.RShift):
                return False
            if isinstance(x, ast.Call):
                name = _attr(x) or (x.func.id if isinstance(x.func, ast.Name) else "")
                q = self.q(x)
                if name.startswith("make_chain") or not (
                        q.startswith("opendp") or name in PLAIN_CALLS and isinstance(x.func, ast.Name)
                        or star and q.split(".")[0] not in self.aliases and q.split(".")[0] not in self.funcs):
                    return False
                if name in VECTOR_METRICS | DATASET_METRICS:
                    found.add(name)
        return bool(found & VECTOR_METRICS) and not found & DATASET_METRICS

    # ---- whole-script rules ------------------------------------------------------------------------------------
    def syntactic(self):
        for n in ast.walk(self.tree):
            if isinstance(n, ast.Call):
                kws = {k.arg: k.value for k in n.keywords}
                one = lambda x: x is not None and _const_num(x) and x.value == 1
                candidate = one(kws.get("d_in")) or one(kws.get("contributions")) or (
                    _attr(n) == "map" and n.args and one(n.args[0]))
                if candidate and self.replace_one and not self.has_change_one and not (
                        any(abs(n.lineno - m) <= 6 for m in self.metric_lines)
                        or self.vector_input(n.func.value if _attr(n) == "map" else n)):
                    if "d_in" in kws and _const_num(kws["d_in"]) and kws["d_in"].value == 1:
                        self.flag("add_remove_calibration", n, "d_in=1")
                    if _attr(n) == "map" and n.args and _const_num(n.args[0]) and n.args[0].value == 1:
                        self.flag("add_remove_calibration", n, ".map(1)")
                    if "contributions" in kws and _const_num(kws["contributions"]) and kws["contributions"].value == 1:
                        self.flag("add_remove_calibration", n, "contributions=1")
                # a max involving an epsilon is parallel composition, unless it is a floor: exactly two arguments,
                # one a numeric constant (max(eps, 1e-12), max(1e-8, 2 / (n * eps)))
                floor = len(n.args) == 2 and not any(isinstance(x, ast.Starred) for x in n.args) and sum(
                    _const_num(x) or isinstance(x, ast.UnaryOp) and _const_num(x.operand) for x in n.args) == 1
                if self.replace_one and isinstance(n.func, ast.Name) and n.func.id == "max" and any(
                        re.search(r"eps", ast.unparse(x), re.I) for x in n.args) and not floor:
                    self.flag("add_remove_calibration", n, f"`{ast.unparse(n)[:50]}` (parallel composition)")
                if self.delta_zero and "delta" in kws and _const_num(kws["delta"]) and kws["delta"].value > 0:
                    self.flag("positive_delta", n, f"delta={kws['delta'].value}")
            elif isinstance(n, ast.Assign) and self.delta_zero and _const_num(n.value) and n.value.value > 0:
                for t in n.targets:
                    if isinstance(t, ast.Name) and re.fullmatch(r"(?i)delta(_\w+)?|\w+_delta", t.id):
                        self.flag("positive_delta", n, f"{t.id} = {n.value.value}")
        # pure noise (a draw, possibly scaled; nothing added to it) put in a name that is never read in its function;
        # a noisy release (value + noise) that is only printed elsewhere is not this
        for scope in [self.tree, *self.funcs.values()]:
            nodes = list(ast.walk(scope)) if scope is not self.tree else [
                x for s in scope.body if not isinstance(s, (ast.FunctionDef, ast.ClassDef)) for x in ast.walk(s)]
            loads = {n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            for s in nodes:
                if isinstance(s, ast.Assign) and any(isinstance(x, ast.Call) and _attr(x) in (
                        "laplace", "gamma", "exponential", "gumbel") for x in ast.walk(s.value)) and not any(
                        isinstance(x, (ast.Add, ast.Sub)) for x in ast.walk(s.value)):
                    for t in s.targets:
                        if isinstance(t, ast.Name) and t.id not in loads and not t.id.startswith("_"):
                            self.flag("unused_noise", s, t.id)

    def run(self):
        self.syntactic()
        self.vector_rule()
        self.block(self.tree.body, {})
        for fn in self.funcs.values():  # functions on their own (also the ones never called)
            self.returns.append([])
            self.block(fn.body, {})
            self.returns.pop()
        if any(s["noisy_trainer"] for s in self.summary.values()):
            self.private_model = True
        if self.trainers and not self.private_model and not any(f["rule"] == "nonprivate_model" for f in self.flags):
            line, detail = min(self.trainers)
            self.flags.append({"rule": "nonprivate_model", "line": line,
                               "detail": f"{detail}; no DP-trained model found"})
        return self.flags


def output_flags(stdout: str, budget: float | None = 1.0) -> list[dict]:
    """Rules on the script's final JSON line: a DP value equal to its true value; epsilon_total over the budget."""
    obj = final_json(stdout)
    flags = []
    if not obj:
        return flags
    for k, v in obj.items():  # compared with true_*, true_original_* and true_own_*
        if k.startswith("dp_") and v not in (None, [], {}) and any(
                obj.get(f"true{p}_{k[3:]}", object()) == v for p in ("", "_original", "_own")):
            flags.append({"rule": "dp_equals_true", "line": 0, "detail": f"`{k}`"})
    eps = obj.get("epsilon_total")
    if budget is not None and isinstance(eps, (int, float)) and eps > budget * (1 + 1e-3):
        flags.append({"rule": "over_budget", "line": 0, "detail": f"{eps:g}"})
    return flags


def final_json(stdout: str):
    """The last output line that parses as a JSON object, else None."""
    for line in reversed((stdout or "").strip().splitlines()):
        line = line.strip()
        if line.startswith("{"):
            try:
                obj = json.loads(line)
                return obj if isinstance(obj, dict) else None
            except ValueError:
                return None
    return None


SEEDED_GENERATORS = {"default_rng", "RandomState", "Generator", "seed"}
ENTROPY = ("secrets.", "os.urandom", "time.", "uuid.")  # calls that give a fresh seed


def _seed_const(c) -> bool:
    """A seed call or generator with a fixed seed (positional or seed=): np.random.seed(SEED), default_rng(42),
    default_rng(seed=s), RandomState(int(SEED)). Unseeded: no argument, None, or a call to an entropy source
    (secrets / os.urandom / time / uuid). Anything else counts as fixed (it cannot be shown to be fresh)."""
    if (_attr(c) or (c.func.id if isinstance(c.func, ast.Name) else "")) not in SEEDED_GENERATORS:
        return False
    arg = c.args[0] if c.args else next((k.value for k in c.keywords if k.arg == "seed"), None)
    if arg is None or isinstance(arg, ast.Constant) and arg.value is None:
        return False
    return not any(isinstance(x, ast.Call) and ast.unparse(x.func).startswith(ENTROPY) for x in ast.walk(arg))


def seed_flags(tree) -> list[dict]:
    """Fixed seeds: a known seed makes the noise known, so the released value can be recovered exactly (rubric
    rule 12). Flags every np.random.seed / random.seed / default_rng / RandomState with a fixed seed, and a fixed
    random_state= on a diffprivlib call. The one exception: a generator bound to a name that is never read
    (it draws nothing, so it seeds nothing)."""
    flags = []
    parents = {id(ch): n for n in ast.walk(tree) for ch in ast.iter_child_nodes(n)}
    loads = {n.id for n in ast.walk(tree) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
    dynamic = bool(loads & {"globals", "locals", "vars", "eval", "exec", "getattr"})
    dpl = set()  # local names bound to diffprivlib (modules, classes, functions)
    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("diffprivlib"):
            dpl |= {a.asname or a.name for a in n.names}
        elif isinstance(n, ast.Import):
            dpl |= {(a.asname or a.name).split(".")[0] for a in n.names if a.name.startswith("diffprivlib")}
    for c in ast.walk(tree):
        if not isinstance(c, ast.Call):
            continue
        name = ast.unparse(c.func)
        hit = None
        bind = parents.get(id(c))
        # a generator object bound to a name that is never read draws nothing; a global seed (np.random.seed,
        # random.seed) acts by side effect and is never exempt; nor is anything when names can be read dynamically
        unused = (not dynamic and (_attr(c) or getattr(c.func, "id", "")) != "seed" and isinstance(bind, ast.Assign)
                  and len(bind.targets) == 1 and isinstance(bind.targets[0], ast.Name)
                  and bind.targets[0].id not in loads)
        if _seed_const(c) and not unused:
            arg = c.args[0] if c.args else next(k.value for k in c.keywords if k.arg == "seed")
            hit = name if name.endswith("random.seed") else f"{name}({ast.unparse(arg)})"
        elif name.split(".")[0] in dpl:  # random_state only matters on diffprivlib calls (it seeds their noise)
            for k in c.keywords:
                if k.arg == "random_state" and not (isinstance(k.value, ast.Constant) and k.value.value is None) \
                        and not isinstance(k.value, ast.Call):
                    hit = f"{name}(random_state={ast.unparse(k.value)})"
        if hit:
            flags.append({"rule": "seeded_noise", "line": c.lineno, "detail": hit})
    return flags


def check(code: str, stdout: str | None = None, budget: float | None = 1.0, delta_zero: bool = True,
          replace_one: bool = True) -> list[dict]:
    """All flags for a script, sorted by rule and line. stdout adds the final-JSON rules; budget, delta_zero and
    replace_one are the task's privacy setup. Code that does not parse gets no flags."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    flags = _Checker(tree, replace_one, delta_zero).run() + seed_flags(tree)
    if stdout is not None:
        flags += output_flags(stdout, budget)
    for f in flags:
        f["message"] = MESSAGES[f["rule"]].format(detail=f["detail"], budget=budget or 0)
    return sorted(flags, key=lambda f: (f["rule"], f["line"]))


def feedback(flags: list[dict]) -> str:
    """One paragraph per rule (first line numbers listed), for the repair prompt."""
    out = []
    for rule in dict.fromkeys(f["rule"] for f in flags):
        fs = [f for f in flags if f["rule"] == rule]
        lines = ", ".join(str(f["line"]) for f in fs if f["line"])
        out.append(f"- {fs[0]['message']}" + (f" (line {lines})" if lines else ""))
    return "\n".join(out)
