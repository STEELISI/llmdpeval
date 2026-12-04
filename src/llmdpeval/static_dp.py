"""Static DP tools: an epsilon sum over the DP mechanism calls of a script, and an API lint against the pinned API
index (corpus/api_index). AST only: the scanned code is never imported or run.

  eps_sum(code)            -> {"total", "floor", "per_call": [(line, mech, eps_expr, value | None)], "unresolved"}
  over_spend(code, budget) -> True (floor over budget) / False (all resolved, total fits) / None (cannot decide)
  api_lint(code)           -> [(line, kind, message)], kind in unknown_attr, unknown_kwarg, swallowed_kwarg,
                              list_bounds, missing_arg, extra_positional, syntax_error

What eps_sum counts, one entry per call site per (unrolled) execution:
- diffprivlib mechanisms, models and tools: their epsilon (keyword, positional, or the signature's default);
- OpenDP: a Context's loss_of(epsilon=...), a binary_search_chain d_out, and a noise measurement whose scale comes
  from binary_search_param(d_out=...). Any other OpenDP noise measurement is unresolved (its epsilon is map(d_in));
- NumPy / random / SciPy noise draws whose scale is written sensitivity / eps (the denominator is the epsilon).
Loops over a literal (or a name assigned one, range(len(...)), a dict's keys) are unrolled with the loop variable
bound, so per-item epsilons resolve; any other loop makes its calls unresolved. A local function is followed at each
call with its arguments bound. An if whose test resolves (noise_scale > 0 with noise_scale bound) takes its
branch; otherwise only the branch that spends more is counted. An epsilon >= 100 is unresolved (a non-private
reference fit or a spend nobody plans). Sums use a relative tolerance of 1e-6, so a floating-point 1.0000000000000002
is not an over-spend (diffprivlib's BudgetAccountant raises BudgetError on it).
ponytail: a mechanism is counted where it is built, not where it is used: one diffprivlib Laplace randomised in a
loop counts once (right for disjoint cells, an under-count otherwise), and so does an OpenDP measurement invoked
twice. Count invocations if that hides over-spends.
"""
import ast
import math
import re
from functools import lru_cache

from llmdpeval import api_lookup
from llmdpeval.helper import REPO_ROOT
from llmdpeval.plan_check import FOLD_FUNCS, _Code
from llmdpeval.privacy_check import _qual

TOL = 1e-6  # relative: 0.6 + 0.2 + 4 x 0.05 is 1.0000000000000002 in floating point, not an over-spend
MAX_UNROLL = 200  # longer literal loops are multiplied by their length instead of unrolled
DPL_MECH = ("diffprivlib.mechanisms.", "diffprivlib.models.", "diffprivlib.tools.")
ODP_NOISE = re.compile(r"^(make|then)_\w*(laplace|gaussian|geometric|noisy_max|noise|randomized_response|"
                       r"private_quantile|alp|threshold|report)")
NOISE_DRAWS = {"laplace", "normal", "gauss", "normalvariate", "gumbel", "exponential", "rvs"}
REFERENCE_EPS = 100.0  # an epsilon this large is a non-private stand-in, or a spend nobody would plan
COMPARE = {ast.Gt: lambda a, b: a > b, ast.GtE: lambda a, b: a >= b, ast.Lt: lambda a, b: a < b,
           ast.LtE: lambda a, b: a <= b, ast.Eq: lambda a, b: a == b, ast.NotEq: lambda a, b: a != b}
UNK = object()  # a name bound to a value this pass cannot know (so the global fallback is not used for it)

# opendp.prelude (dp) reaches these as dp.<key>; np / re / typing are plain libraries the prelude imports
PRELUDE_SUB = {"t": "opendp.transformations", "m": "opendp.measurements", "c": "opendp.combinators",
               "polars": "opendp.extras.polars", "numpy": "opendp.extras.numpy", "sklearn": "opendp.extras.sklearn",
               "mbi": "opendp.extras.mbi", "examples": "opendp.extras.examples", "ibis": "opendp.extras.ibis"}
PRELUDE_OTHER = {"np", "re", "typing"}
# lowercase public names of the pinned OpenDP 0.16 modules that the index leaves out (dir() in venv-lock, 12-01);
# capitalised names (types, metrics as classes) are never flagged for OpenDP
OPENDP_EXTRA = set("""annotations as_array c_int_limits c_to_py check_c_int_cast constructor constructors f32 f64
function_eval get_atom get_atom_or_infer get_carrier_type get_channel get_distance_type get_docs_ref get_first
get_first_non_null get_np_csprng get_opendp_version get_opendp_version_from_file get_type get_value_type i128 i16 i32
i64 i8 indent install_names is_partial isize len lib lib_path logger make_func make_proof_link measurement_check
measurement_function measurement_input_carrier_type measurement_input_distance_type measurement_input_domain
measurement_input_metric measurement_invoke measurement_map measurement_output_distance_type
measurement_output_measure module_name name new_function new_queryable odometer_input_carrier_type
odometer_input_domain odometer_input_metric odometer_invoke odometer_output_measure odometer_queryable_invoke
odometer_queryable_invoke_type odometer_queryable_privacy_loss odometer_queryable_privacy_loss_type overload
parse_or_infer partial partial_name pass_through proof_doc_re proven py_to_c queryable_eval queryable_query_type
set_default_float_type set_default_int_type signature supports_partial transformation_check transformation_function
transformation_input_carrier_type transformation_input_distance_type transformation_input_domain
transformation_input_metric transformation_invoke transformation_map transformation_output_distance_type
transformation_output_domain transformation_output_metric u128 u16 u32 u64 u8 unmangle_py_version unwrap
usize""".split())
BOUNDS_KW = {"bounds", "bounds_X", "bounds_y"}
# instances whose method list in the index is complete (models inherit sklearn methods the index does not list)
METHOD_CHECKED = ("diffprivlib.mechanisms.", "diffprivlib.BudgetAccountant", "diffprivlib.accountant.BudgetAccountant")
MECH_BASES = ("diffprivlib.mechanisms.DPMechanism", "diffprivlib.mechanisms.DPMachine")
ACCOUNTANT_ATTRS = {"epsilon", "delta", "slack", "spent_budget"}  # BudgetAccountant's data attributes (dir(), 0.6.6)


# --- the pinned API index ---

@lru_cache(maxsize=None)
def _modules(fw: str) -> dict:
    """{module: {short name: (signature, index full name)}}: each entry under its section module and under the module
    it is defined in (from diffprivlib.models.logistic_regression import LogisticRegression is real)."""
    name, version = api_lookup.INDEX[fw]
    path = REPO_ROOT / "corpus" / "api_index" / f"API_INDEX_{fw}_{version}.txt"
    mods = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        if raw.startswith("## "):
            mods.setdefault(raw[3:].strip(), {})
        if not raw.strip() or raw.startswith(("#", " ")):
            continue
        sig = api_lookup.short_signature(raw)
        full = sig.split("(", 1)[0]
        module, short = full.rsplit(".", 1)
        mods.setdefault(module, {})[short] = (sig, full)
        if (m := re.search(r"\[defined in ([\w.]+)\]", raw)) and m.group(1).split(".")[0] == fw:
            mods.setdefault(m.group(1), {}).setdefault(short, (sig, full))
    for module in list(mods):  # parents of known modules are modules too (opendp.extras)
        parts = module.split(".")
        for i in range(1, len(parts)):
            mods.setdefault(".".join(parts[:i]), {})
    return mods


def _params(sig: str):
    """'f(a, b=1, *, c, **kw)' -> [(name, default text or None, kind)], kind pos / kw / var / varkw; None for an
    unknown signature 'f(...)'."""
    inner = sig[sig.index("(") + 1:sig.rindex(")")] if "(" in sig else "..."
    if inner.strip() == "...":
        return None
    parts, depth, cur = [], 0, ""
    for ch in inner:
        depth += ch in "([{"
        depth -= ch in ")]}"
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    parts.append(cur)
    out, kw = [], False
    for p in (p.strip() for p in parts if p.strip()):
        if p == "*":
            kw = True
        elif p.startswith("**"):
            out.append((p[2:], None, "varkw"))
        elif p.startswith("*"):
            out.append((p[1:], None, "var"))
            kw = True
        else:
            name, _, default = p.partition("=")
            out.append((name.strip(), default.strip() or None, "kw" if kw else "pos"))
    return out


def _methods(full: str) -> dict:
    fw = full.split(".")[0]
    meths = api_lookup.load(fw)[1]
    names = [*meths.get(full, []), *(m for b in MECH_BASES if full.startswith("diffprivlib.mechanisms.")
                                     for m in meths.get(b, []))]
    return {m.split("(", 1)[0]: m for m in names}


def _unflaggable(fw: str, name: str) -> bool:
    return name.startswith("_") or fw == "opendp" and (name in OPENDP_EXTRA or name[:1].isupper())


def lookup(q: str):
    """Where a dotted framework name points: None (not a framework name, or not checkable), ("module", m),
    ("entry", full, signature) or ("unknown", module, name)."""
    parts = q.split(".")
    fw = parts[0]
    if fw not in api_lookup.INDEX:
        return None
    mods = _modules(fw)
    if parts[:2] == ["opendp", "prelude"]:
        if len(parts) == 2:
            return ("module", "opendp.prelude")
        head, rest = parts[2], parts[3:]
        if head in PRELUDE_OTHER:
            return None
        if head in PRELUDE_SUB:
            parts = PRELUDE_SUB[head].split(".") + rest
        else:
            for m in api_lookup.DP_FLAT:
                if head in mods.get(m, {}):
                    parts = m.split(".") + [head] + rest
                    break
            else:
                return None if _unflaggable(fw, head) else ("unknown", "opendp.prelude", head)
    i = next((i for i in range(len(parts), 0, -1) if ".".join(parts[:i]) in mods), 0)
    if i == 0:
        return None
    module, rest = ".".join(parts[:i]), parts[i:]
    if not rest:
        return ("module", module)
    head = rest[0]
    if head not in mods[module]:
        return None if _unflaggable(fw, head) else ("unknown", module, head)
    sig, full = mods[module][head]
    if len(rest) == 1:
        return ("entry", full, sig)
    meth = _methods(full).get(rest[1])  # Class.method (dp.Context.compositor)
    if meth and len(rest) == 2:
        return ("entry", f"{full}.{rest[1]}", meth)
    if not meth and full.startswith(METHOD_CHECKED) and rest[1] not in ACCOUNTANT_ATTRS and not rest[1].startswith("_"):
        return ("unknown", full, rest[1])  # BudgetAccountant.set_global_accountant
    return None  # other class attributes are not checked


# --- api_lint ---

def _follow(cd, e):
    """A name assigned exactly once stands for its value."""
    if isinstance(e, ast.Name) and len(cd.assigns.get(e.id, [])) == 1:
        return cd.assigns[e.id][0]
    return e


def _is_array(cd, e, depth=0) -> bool:
    """e is a list or NumPy array: a literal, np.array(...), a name only ever assigned one, or a local function that
    only returns one (bounds = []; ...; return bounds)."""
    if depth > 3:
        return False
    if isinstance(e, ast.Name) and cd.assigns.get(e.id):
        return all(_is_array(cd, v, depth + 1) for v in cd.assigns[e.id])
    if isinstance(e, ast.Call) and isinstance(e.func, ast.Name) and e.func.id in cd.funcs and cd.returns.get(e.func.id):
        return all(_is_array(cd, v, depth + 1) for v in cd.returns[e.func.id])
    return isinstance(e, (ast.List, ast.ListComp)) or isinstance(e, ast.Call) and cd.qual(e) in (
        "numpy.array", "numpy.asarray")


def _check_call(cd, c, shown: str, sig: str) -> list:
    params = _params(sig)
    if params is None:
        return []
    out = []
    named = {p for p, _, k in params if k in ("pos", "kw")}
    varkw, var = any(k == "varkw" for *_, k in params), any(k == "var" for *_, k in params)
    splat = any(k.arg is None for k in c.keywords) or any(isinstance(a, ast.Starred) for a in c.args)
    for k in c.keywords:
        if k.arg is None or k.arg in named:
            if k.arg in BOUNDS_KW and _is_array(cd, k.value):
                out.append((c.lineno, "list_bounds", f"{shown}({k.arg}=...) gets a list or array: diffprivlib and "
                            f"OpenDP want a tuple (lo, hi). Pinned signature: {sig}"))
        elif varkw:
            out.append((c.lineno, "swallowed_kwarg", f"{shown}() has no keyword '{k.arg}': its **kwargs swallows it "
                        f"silently, so the parameter you meant keeps its default. Pinned signature: {sig}"))
        else:
            out.append((c.lineno, "unknown_kwarg", f"{shown}() has no keyword '{k.arg}' (TypeError). Pinned "
                        f"signature: {sig}"))
    if splat:
        return out
    pos = [p for p, _, k in params if k == "pos"]
    if len(c.args) > len(pos) and not var:
        out.append((c.lineno, "extra_positional", f"{shown}() takes {len(pos)} positional argument(s), got "
                    f"{len(c.args)}: pass the rest by keyword. Pinned signature: {sig}"))
        return out  # the keyword-only parameters are then "missing" too: one finding is enough
    given = set(pos[:len(c.args)]) | {k.arg for k in c.keywords}
    missing = [p for p, d, k in params if d is None and k in ("pos", "kw") and p not in given]
    if missing:
        out.append((c.lineno, "missing_arg", f"{shown}() is missing {', '.join(repr(m) for m in missing)}. Pinned "
                    f"signature: {sig}"))
    return out


def api_lint(code: str) -> list[tuple[int, str, str]]:
    """Framework API slips against the pinned index, without running the code: unknown module attributes and
    imports, unknown keywords (a TypeError), keywords a **kwargs swallows (a silent privacy risk: diffprivlib
    LogisticRegression(dataNorm=1.0) leaves data_norm unset), bounds as a list or array, missing or extra
    arguments, and unknown methods on diffprivlib mechanisms and BudgetAccountant."""
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return [(e.lineno or 0, "syntax_error", f"SyntaxError: {e.msg}")]
    cd, out = _Code(tree), []

    def unknown(line, where, r):
        out.append((line, "unknown_attr", f"{where}: {r[1]} has no '{r[2]}' in the pinned API"))

    for n in ast.walk(tree):
        if isinstance(n, ast.ImportFrom) and n.module and not n.level:
            for a in n.names:
                r = lookup(f"{n.module}.{a.name}") if a.name != "*" else None
                if r and r[0] == "unknown":
                    unknown(n.lineno, f"from {n.module} import {a.name}", r)
        elif isinstance(n, ast.Import):
            for a in n.names:
                if (r := lookup(a.name)) and r[0] == "unknown":
                    unknown(n.lineno, f"import {a.name}", r)
    inner = {id(n.value) for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
    for n in ast.walk(tree):  # whole attribute chains only: dp.meas.make_laplace is one finding
        if isinstance(n, ast.Attribute) and id(n) not in inner and isinstance(n.ctx, ast.Load):
            q = cd.qual(ast.Call(func=n, args=[], keywords=[])) if _qual(n, cd.aliases) else ""
            if q and (r := lookup(q)) and r[0] == "unknown":
                unknown(n.lineno, ast.unparse(n), r)
    bound = {name: list(values) for name, values in cd.assigns.items()}
    for n in ast.walk(tree):  # with BudgetAccountant(1.0, 0) as acc:
        if isinstance(n, (ast.With, ast.AsyncWith)):
            for item in n.items:
                if isinstance(item.optional_vars, ast.Name):
                    bound.setdefault(item.optional_vars.id, []).append(item.context_expr)
    instances = {}
    for name, values in bound.items():  # every binding of the name builds the same checked class
        fulls = {r[1] if (r := lookup(cd.qual(v)) if isinstance(v, ast.Call) else None) and r[0] == "entry" else None
                 for v in values}
        full = fulls.pop() if len(fulls) == 1 else None
        if full and full.startswith(METHOD_CHECKED) and _methods(full):
            instances[name] = full
    called = {id(c.func) for c in cd.calls}
    for n in ast.walk(tree):  # acc.total_spent (no call): only BudgetAccountant's attribute list is complete
        if isinstance(n, ast.Attribute) and id(n) not in called and isinstance(n.value, ast.Name) \
                and "BudgetAccountant" in instances.get(n.value.id, "") and isinstance(n.ctx, ast.Load) \
                and n.attr not in ACCOUNTANT_ATTRS and n.attr not in _methods(instances[n.value.id]) \
                and not n.attr.startswith("_"):
            out.append((n.lineno, "unknown_attr", f"{ast.unparse(n)}: BudgetAccountant has no attribute "
                        f"'{n.attr}'. Its methods: {'; '.join(_methods(instances[n.value.id]).values())}"))
    for c in cd.calls:
        q = cd.qual(c)
        r = lookup(q) if q else None
        if r and r[0] == "entry" and r[2]:
            out += _check_call(cd, c, q.rsplit(".", 1)[-1], r[2])
        elif isinstance(c.func, ast.Attribute) and isinstance(c.func.value, ast.Name) \
                and c.func.value.id in instances and not c.func.attr.startswith("__"):
            full, meths = instances[c.func.value.id], _methods(instances[c.func.value.id])
            if c.func.attr not in meths:
                out.append((c.lineno, "unknown_attr", f"{ast.unparse(c.func)}: {full.rsplit('.', 1)[-1]} has no "
                            f"method '{c.func.attr}'. Its methods: {'; '.join(meths.values())}"))
            else:
                out += _check_call(cd, c, c.func.attr, meths[c.func.attr])
    seen, uniq = set(), []
    for item in sorted(out):
        if item not in seen:
            seen.add(item)
            uniq.append(item)
    return uniq


# --- eps_sum ---

class _Eps:
    """One pass over the statements in execution order, with loop variables and local names bound."""

    def __init__(self, tree):
        self.cd = _Code(tree)
        self.funcs = {}
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.funcs.setdefault(n.name, n)
        self.records, self.stack, self.sites = [], [], []  # sites: the call lines of the inlined functions

    # values: numbers, strings, bools, lists, tuples, dicts, or None (unknown)
    def ev(self, e, env, depth=0):
        if e is None or depth > 30:
            return None
        if isinstance(e, ast.Constant):
            return e.value
        if isinstance(e, ast.Name):
            if e.id in env:
                v = env[e.id]
                return None if v is UNK else v
            vals = self.cd.assigns.get(e.id, [])
            return self.ev(vals[0], {}, depth + 1) if len(vals) == 1 else None
        if isinstance(e, (ast.Tuple, ast.List)):
            vals = [self.ev(x, env, depth + 1) for x in e.elts]
            return tuple(vals) if isinstance(e, ast.Tuple) else vals
        if isinstance(e, ast.Dict):
            keys = [self.ev(k, env, depth + 1) for k in e.keys]
            if any(k is None for k in keys):
                return None
            return dict(zip(keys, (self.ev(v, env, depth + 1) for v in e.values)))
        try:
            if isinstance(e, ast.BinOp):
                a, b = self.ev(e.left, env, depth + 1), self.ev(e.right, env, depth + 1)
                if isinstance(a, list) and isinstance(b, list) and isinstance(e.op, ast.Add):
                    return a + b
                if not (_number(a) and _number(b)):
                    return None
                ops = {ast.Add: a.__add__, ast.Sub: a.__sub__, ast.Mult: a.__mul__, ast.Div: a.__truediv__,
                       ast.Pow: a.__pow__, ast.FloorDiv: a.__floordiv__}
                f = ops.get(type(e.op))
                return float(f(b)) if f else None
            if isinstance(e, ast.Compare) and len(e.ops) == 1 and type(e.ops[0]) in COMPARE:
                a, b = self.ev(e.left, env, depth + 1), self.ev(e.comparators[0], env, depth + 1)
                return COMPARE[type(e.ops[0])](a, b) if _number(a) and _number(b) or (
                    isinstance(a, str) and isinstance(b, str) and type(e.ops[0]) in (ast.Eq, ast.NotEq)) else None
            if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.Not):
                a = self.ev(e.operand, env, depth + 1)
                return (not a) if isinstance(a, bool) else None
            if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
                a = self.ev(e.operand, env, depth + 1)
                return -a if _number(a) else None
            if isinstance(e, ast.Subscript):
                seq, key = self.ev(e.value, env, depth + 1), self.ev(e.slice, env, depth + 1)
                return seq[key] if isinstance(seq, (list, tuple, dict)) and key is not None else None
            if isinstance(e, ast.Call):
                return self.ev_call(e, env, depth)
        except (ArithmeticError, ValueError, TypeError, KeyError, IndexError, OverflowError):
            return None
        return None

    def ev_call(self, e, env, depth):
        name = self.cd.name(e)
        args = [self.ev(a, env, depth + 1) for a in e.args]
        if e.keywords or any(a is None for a in args):
            return None
        if isinstance(e.func, ast.Attribute) and name in ("keys", "values", "items") and not args:
            d = self.ev(e.func.value, env, depth + 1)
            return list(getattr(d, name)()) if isinstance(d, dict) else None
        if name == "len" and len(args) == 1 and isinstance(args[0], (list, tuple, dict, str)):
            return len(args[0])
        if name == "range" and 1 <= len(args) <= 3 and all(isinstance(a, int) for a in args):
            r = range(*args)
            return list(r) if len(r) <= 10 ** 6 else None
        if name in ("list", "tuple", "sorted") and len(args) == 1 and isinstance(args[0], (list, tuple, dict)):
            v = sorted(args[0]) if name == "sorted" else list(args[0])
            return tuple(v) if name == "tuple" else v
        if name in ("float", "int") and len(args) == 1 and _number(args[0]):
            return float(args[0]) if name == "float" else int(args[0])
        if name in ("min", "max", "sum") and args:
            vals = args[0] if len(args) == 1 and isinstance(args[0], (list, tuple)) else args
            if vals and all(_number(v) for v in vals):
                return {"min": min, "max": max, "sum": math.fsum}[name](vals)
            return None
        if name in FOLD_FUNCS and len(args) == 1 and _number(args[0]):
            return FOLD_FUNCS[name](args[0])
        return None

    def add(self, line, mech, expr, value, mult):
        if value is not None and not _number(value):
            value = None
        if value is not None and value >= REFERENCE_EPS:  # e.g. DPLogisticRegression(epsilon=1e6) used as a non-private "own" fit
            expr, value = f"{expr} = {value:g}: a non-private reference or an over-spend (not counted)", None
        # internal: + (call site key, value per execution) for the floor; loop repeats of one site share the key
        self.records.append((line, mech, expr + (f" x{mult:g}" if mult not in (1, None) else ""),
                             None if value is None or mult is None else float(value) * mult,
                             (*self.sites, line), None if value is None else float(value)))

    # statements
    def block(self, stmts, env, mult):
        for s in stmts:
            self.stmt(s, env, mult)

    def stmt(self, s, env, mult):
        if isinstance(s, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Import, ast.ImportFrom)):
            return
        if isinstance(s, (ast.For, ast.AsyncFor)):
            self.scan(s.iter, env, mult)
            seq = self.ev(s.iter, env)
            if isinstance(seq, dict):
                seq = list(seq)
            if isinstance(seq, (list, tuple)) and len(seq) <= MAX_UNROLL:
                for v in seq:
                    inner = dict(env)
                    self.bind(s.target, v, inner)
                    self.block(s.body, inner, mult)
                    env.update({k: UNK for k in inner if k not in env or inner[k] is not env[k]})
            else:
                n = len(seq) if isinstance(seq, (list, tuple)) else None
                inner = dict(env)
                self.bind(s.target, None, inner)
                self.block(s.body, inner, None if mult is None or n is None else mult * n)
            self.block(s.orelse, env, mult)
            return
        if isinstance(s, ast.While):
            self.block(s.body, dict(env), None)
            return
        if isinstance(s, ast.If):
            if _is_main(s.test):
                self.block(s.body, env, mult)
                return
            self.scan(s.test, env, mult)
            test = self.ev(s.test, env)
            if isinstance(test, (bool, int, float)):  # if noise_scale > 0: with noise_scale bound at the call
                self.block(s.body if test else s.orelse, env, mult)
                return
            start = len(self.records)
            self.block(s.body, dict(env), mult)
            body = self.records[start:]
            del self.records[start:]
            self.block(s.orelse, dict(env), mult)
            other = self.records[start:]
            del self.records[start:]
            # ponytail: the branch that spends more (resolved), ties to the longer one; an unresolved entry of the
            # other branch is kept so a branch that cannot be summed is never hidden
            keep, drop = (body, other) if (_total(body), len(body)) >= (_total(other), len(other)) else (other, body)
            self.records += keep + [r for r in drop if r[3] is None]
            return
        if isinstance(s, (ast.With, ast.AsyncWith)):
            for item in s.items:
                self.scan(item.context_expr, env, mult)
            self.block(s.body, env, mult)
            return
        if isinstance(s, ast.Try):
            self.block(s.body + s.orelse + s.finalbody, env, mult)  # ponytail: except-handler fallbacks skipped
            return
        if isinstance(s, ast.Assign):
            self.scan(s.value, env, mult)
            v = self.ev(s.value, env)
            for t in s.targets:
                self.bind(t, v, env)
            return
        if isinstance(s, (ast.AugAssign, ast.AnnAssign)):
            if s.value is not None:
                self.scan(s.value, env, mult)
            if isinstance(s.target, ast.Name):
                env[s.target.id] = self.ev(s.value, env) if isinstance(s, ast.AnnAssign) and s.value else UNK
            return
        for child in ast.iter_child_nodes(s):
            if isinstance(child, ast.expr):
                self.scan(child, env, mult)

    def bind(self, target, v, env):
        if isinstance(target, ast.Name):
            env[target.id] = UNK if v is None else v
        elif isinstance(target, (ast.Tuple, ast.List)):
            vals = v if isinstance(v, (list, tuple)) and len(v) == len(target.elts) else [None] * len(target.elts)
            for t, x in zip(target.elts, vals):
                self.bind(t, x, env)

    # expressions
    def scan(self, e, env, mult):
        if isinstance(e, ast.Lambda):
            return  # a lambda's body runs later or never (binary_search's make_chain is handled at the search)
        if isinstance(e, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
            parts = [e.key, e.value] if isinstance(e, ast.DictComp) else [e.elt]
            self.comp(e.generators, parts, env, mult)
            return
        if isinstance(e, ast.Call):
            if self.call(e, env, mult):
                return
        for child in ast.iter_child_nodes(e):
            if isinstance(child, ast.expr):
                self.scan(child, env, mult)

    def comp(self, gens, parts, env, mult):
        if not gens:
            for p in parts:
                self.scan(p, env, mult)
            return
        g, rest = gens[0], gens[1:]
        self.scan(g.iter, env, mult)
        seq = self.ev(g.iter, env)
        if isinstance(seq, dict):
            seq = list(seq)
        if isinstance(seq, (list, tuple)) and len(seq) <= MAX_UNROLL and not g.ifs:
            for v in seq:
                inner = dict(env)
                self.bind(g.target, v, inner)
                self.comp(rest, parts, inner, mult)
        else:
            inner = dict(env)
            self.bind(g.target, None, inner)
            n = len(seq) if isinstance(seq, (list, tuple)) and not g.ifs else None
            self.comp(rest, parts, inner, None if mult is None or n is None else mult * n)

    def call(self, c, env, mult) -> bool:
        """Record c if it spends epsilon; follow it if it is a local function. True: its arguments are handled."""
        cd, q, name = self.cd, self.cd.qual(c), self.cd.name(c)
        if isinstance(c.func, ast.Name) and c.func.id in self.funcs and c.func.id not in cd.aliases:
            fn = self.funcs[c.func.id]
            for a in [*c.args, *(k.value for k in c.keywords)]:
                self.scan(a, env, mult)
            if fn.name in self.stack or len(self.stack) > 8:
                return True
            inner = {k: v for k, v in env.items()}
            params = [a.arg for a in [*fn.args.posonlyargs, *fn.args.args]]
            defaults = [None] * (len(params) - len(fn.args.defaults)) + list(fn.args.defaults)
            for p, d in zip(params, defaults):
                inner[p] = UNK if d is None else (self.ev(d, env) if self.ev(d, env) is not None else UNK)
            for p, d in zip([a.arg for a in fn.args.kwonlyargs], fn.args.kw_defaults):
                inner[p] = UNK if d is None or self.ev(d, env) is None else self.ev(d, env)
            for p, a in zip(params, c.args):
                inner[p] = UNK if isinstance(a, ast.Starred) or self.ev(a, env) is None else self.ev(a, env)
            for k in c.keywords:
                if k.arg:
                    v = self.ev(k.value, env)
                    inner[k.arg] = UNK if v is None else v
            for n in ast.walk(fn):  # names assigned in the function are its locals, not the module's
                if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store) and n.id not in params:
                    inner.setdefault(n.id, UNK)
                    if n.id in env:
                        inner[n.id] = UNK
            self.stack.append(fn.name)
            self.sites.append(c.lineno)
            self.block(fn.body, inner, mult)
            self.stack.pop()
            self.sites.pop()
            return True
        if q.startswith(DPL_MECH):
            r = lookup(q)
            params = _params(r[2]) if r and r[0] == "entry" and r[2] else None
            names = [p for p, _, _ in params or []]
            if "epsilon" not in names:
                return False
            e = next((k.value for k in c.keywords if k.arg == "epsilon"), None)
            pos = [p for p, _, k in params if k == "pos"]
            if e is None and "epsilon" in pos and pos.index("epsilon") < len(c.args):
                e = c.args[pos.index("epsilon")]
            if e is None:
                default = next(d for p, d, _ in params if p == "epsilon")
                try:
                    value = float(default) if default is not None else None
                except ValueError:
                    value = None
                self.add(c.lineno, name, f"default {default}", value, mult)
            else:
                self.add(c.lineno, name, ast.unparse(e), self.ev(e, env), mult)
            return False
        if q.startswith("opendp"):
            if name == "binary_search_chain":
                d = next((k.value for k in c.keywords if k.arg == "d_out"), c.args[2] if len(c.args) > 2 else None)
                self.add(c.lineno, name, f"d_out={ast.unparse(d)}" if d else "d_out", self.ev(d, env), mult)
                return True
            if name == "binary_search_param":
                return True  # counted where the found scale builds a measurement
            if name == "compositor" and q.endswith("Context.compositor"):
                loss = next((k.value for k in c.keywords if k.arg == "privacy_loss"),
                            c.args[2] if len(c.args) > 2 else None)
                loss = _follow(cd, loss)
                eps = next((k.value for k in loss.keywords if k.arg == "epsilon"), loss.args[0] if loss.args else None) \
                    if isinstance(loss, ast.Call) and cd.name(loss) == "loss_of" else None
                self.add(c.lineno, "Context", f"loss_of(epsilon={ast.unparse(eps)})" if eps is not None else
                         "privacy_loss", self.ev(eps, env) if eps is not None else None, mult)
                return False
            if ODP_NOISE.match(name):
                scale = next((k.value for k in c.keywords if k.arg == "scale"), None)
                if scale is None:  # make_* take (input_domain, input_metric, scale), then_* take (scale)
                    i = 2 if name.startswith("make_") else 0
                    scale = c.args[i] if len(c.args) > i else None
                search = _follow(cd, scale) if scale is not None else None
                if isinstance(search, ast.Call) and cd.name(search) == "binary_search_param":
                    d = next((k.value for k in search.keywords if k.arg == "d_out"),
                             search.args[2] if len(search.args) > 2 else None)
                    self.add(c.lineno, name, f"binary_search_param d_out={ast.unparse(d)}" if d else "d_out",
                             self.ev(d, env), mult)
                else:
                    self.add(c.lineno, name, "map(d_in) (not static)", None, mult)
            return False
        if name in NOISE_DRAWS and self.own_noise(c):
            scale = next((k.value for k in c.keywords if k.arg in ("scale", "sigma", "b")), None)
            if scale is None and len(c.args) > 1 and name != "rvs":
                scale = c.args[1]
            eps = _denominator(cd, scale, env)
            self.add(c.lineno, ast.unparse(c.func), f"scale {ast.unparse(scale)}" if scale is not None else "scale",
                     self.ev(eps, env) if eps is not None else None, mult)
        return False

    def own_noise(self, c) -> bool:
        saved, self.cd.calls = self.cd.calls, [c]  # own_noise scans cd.calls (as repair.dp_calls does)
        try:
            return bool(self.cd.own_noise())
        finally:
            self.cd.calls = saved


def _denominator(cd, scale, env, depth=0):
    """The epsilon in a scale written sensitivity / eps (or sens * (1 / eps)), followed once through a name."""
    if scale is None or depth > 3:
        return None
    if isinstance(scale, ast.Name) and scale.id not in env:
        return _denominator(cd, _follow(cd, scale), env, depth + 1) if _follow(cd, scale) is not scale else None
    if isinstance(scale, ast.BinOp) and isinstance(scale.op, ast.Div):
        return scale.right
    if isinstance(scale, ast.BinOp) and isinstance(scale.op, ast.Mult):
        for side in (scale.left, scale.right):
            if isinstance(side, ast.BinOp) and isinstance(side.op, ast.Div):
                return side.right
    return None


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _total(records) -> float:
    return math.fsum(r[3] for r in records if r[3] is not None)


def _is_main(test) -> bool:
    return isinstance(test, ast.Compare) and isinstance(test.left, ast.Name) and test.left.id == "__name__"


def eps_sum(code: str) -> dict:
    """The epsilon a script spends, summed statically over its DP mechanism calls (see the module docstring).
    total counts every execution; floor counts each call site once (at its largest epsilon), which is the spend if
    the repeats of one site in a loop release disjoint cells (parallel composition: per-race counts, histogram
    bins). A static pass cannot tell disjoint from overlapping, so the truth lies in [floor, total]."""
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {"total": 0.0, "floor": 0.0, "per_call": [], "unresolved": 1}
    p = _Eps(tree)
    p.block(tree.body, {}, 1)
    sites = {}
    for r in p.records:
        if r[5] is not None:
            sites[r[4]] = max(sites.get(r[4], 0.0), r[5])
    return {"total": _total(p.records), "floor": math.fsum(sites.values()), "per_call": [r[:4] for r in p.records],
            "unresolved": sum(r[3] is None for r in p.records)}


def over_spend(code: str, budget: float = 1.0):
    """True: the resolved epsilons exceed the budget even with each call site counted once (floor). False:
    everything resolved and even the full sum fits. None: something is unresolved, no mechanism was found, or only
    the loop repeats push it over (disjoint cells or not cannot be told statically)."""
    r = eps_sum(code)
    if r["floor"] > budget * (1 + TOL):
        return True
    if r["unresolved"] or not r["per_call"] or r["total"] > budget * (1 + TOL):
        return None
    return False
