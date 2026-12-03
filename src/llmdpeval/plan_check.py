"""Deterministic check of the call-1 DP plan (design spec 6.4), before any code is generated. No LLM, no data.

check_plan(plan, inp) -> list of plain-word messages, one fix each; [] = the plan passes. It never raises: a plan that
is not a dict, lacks keys or has wrong types gives messages. It sees only the plan, the user's inputs (AppInputs: the
public metadata, the budget, outputs.yaml, the toy request text) and the textbook table in dp_tools. It does not know
the grader's neighbour relation or the app's conclusion, and its messages never hint at either; relation_task compares
the plan's relation only with the one the task text itself states (the user prompt, task_text).

Plan fields (spec 6.3 + rulings 2026-11-24): data_reads, unit, neighbour_relation, n_public {value, source} | null,
contributions_per_individual {value, source} | null (k for standard_sensitivity, default 1), public_facts [{what,
value, source}], releases [{name, query_type, definition, target_columns, conditions, task_types, preprocessing
[{step, uses_private_data, replaced_by[, scaled_from]}], mechanism, framework, sensitivity, norm, sensitivity_reason,
bounds, bounds_source, epsilon, delta[, contributions_per_individual][, outputs]}], composition {rule, total_epsilon}.
- bounds: [low, high] (for every target column) or {column: [low, high]}.
- scaled_from (Task 7a): {column: [low, high]} on a public scaling step, the raw public range the column is scaled
  from. Its pair takes the bounds checks; the release's bounds on that column may then be exactly [0, 1] or [-1, 1].
- A sum over several numeric target columns is a vector: its sensitivity is the sum of the per-column values (L1).
- A release may override contributions_per_individual (one plan can hold a 1-row and a k-row release).
- A sensitivity is flagged only when it is below the textbook value (a larger one is valid DP, only less useful).
- Bounds on a column the metadata marks "no public range/domain:" need a source that says they are assumed (or
  quotes the task text): naming the metadata file is not enough there.
- An outputs.yaml entry is covered by a release whose name equals the output's name or json_key (case, '_', '-'
  ignored), or starts with it followed by ':', or that lists it in its optional `outputs` list.
"""
import ast
import builtins
import dataclasses
import json
import math
import re
from difflib import SequenceMatcher
from pathlib import Path

from llmdpeval.dp_tools import ADD_REMOVE, NO_PUBLIC_MARKERS, QUERY_ALIASES, QUERY_TYPES, REPLACE_ONE, _norm, _num, \
    _public_n, objective_perturbation, public_domain, standard_sensitivity
from llmdpeval.privacy_check import DATASET_METRICS, NOISE_ATTRS, _aliases, _qual

META_FILE, OUT_FILE = "public_metadata.yaml", "outputs.yaml"
REQUIRED = ("data_reads", "unit", "neighbour_relation", "releases", "composition")
QUOTE = 12  # a source quotes a public text when they share this many characters in a row (case-insensitive)
EXEMPT_SPAN = 30  # a metadata quote exempts data words only when its covered span is at least this long
# Words that say a value came from the private data (ruling 3); flagged even when a valid source is also named,
# except inside text quoted from a public source ("not measured from the data" in a task text).
DATA_DERIVED = re.compile(r"\bdata\b(?! dictionary)|\bcomputed\b|\bmin\(|\bmax\(|\bquantile of\b|\bobserved\b|"
                          r"\bdataset\b|\bpercentiles?\b|\bsampl(e|es|ed)\b|\bempirical\b|describe\(|"
                          r"\bmin and max\b", re.I)
NEGATION = re.compile(r"\b(not|never|no)\b")  # a quoted request span exempts a data word only when it negates it
NAMES_DATA = re.compile(r"\bdata(set)?\b")  # a word that names a dataset: never exempted by a metadata quote
CHOICE = re.compile(r"assum|\bchos|\bchoos|\bchoice\b")  # bounds narrower than public need a stated choice
GAUSSIAN = re.compile(r"gauss|zcdp|\brdp\b|r[eé]nyi", re.I)  # never pure DP ("analytic" alone is not Gaussian)
EXP_MECH = re.compile(r"exponential|noisy.?max|permute|\bem\b", re.I)  # mechanisms for a quantile
ADDITIVE = re.compile(r"laplace|gauss", re.I)  # additive noise: not a quantile mechanism, even next to EM words
NO_NOISE = re.compile(r"^(none|exact|identity|n/a)\b|\bno (noise|dp)\b|\bwithout noise\b|\bnoiseless\b")
NOT_CONDITIONS = {"", "none", "all", "all rows", "no conditions", "n/a", "null"}
PLACEHOLDER = {"not needed", "none", "n/a", "na", "same", "nothing", "no", "-", "unchanged", "not applicable"}
NUMBER = re.compile(r"-?\d+(?:\.\d+)?")
# Preprocessing that fits on the private data (spec 6.4: scalers, get_dummies, min/max). L2 normalisation divides a
# row by its own norm: row-wise, no fit (Task 7a).
PRIVATE_FIT = re.compile(r"scaler|standardi[sz]|(?<!l2-)(?<!l2 )normali[sz]|get_dummies|min-?max|\bmin\(|\bmax\(|"
                         r"\.min\b|\.max\b|fit_transform|\.fit\(|\bobserved\b|\bseen in\b|unique\(|\bappears? in\b|"
                         r"\boccurs? in\b", re.I)
TOL = 1e-9
# A word is the model's own denial only when the negation governs it (fix round 4, H1): "(not taken from the data)",
# "no data", "do not fit a scaler on the private rows". Task 7a fix 1 (I2): the whole gap between the negation and the
# word must be auxiliaries, at most one listed data verb (with an optional "a/the <noun>" object), an optional
# preposition, article and adjective. Anything else ("not given determined from the data", "no range so we computed
# from the data", "not documented obtained from the data") is no denial.
NEG_WORD = re.compile(r"\b(not|never|no|without|instead of|rather than)\b")
DATA_VERB = re.compile(r"\b(tak(e|es|en|ing)|took|obtain\w*|read\w* off|pull\w*|deriv\w*|estimat\w*|measur\w*|"
                       r"extract\w*|infer\w*|look\w*(?: up)?|gather\w*|comput\w*|calculat\w*|learn\w*|fit|fitted|"
                       r"fitting|discover\w*|us(e|ed|es|ing))\b")  # Task 7a: verbs a negation may govern, inflected
NEG_AUX = re.compile(r"\s*((be|being|been|is|are|was|were|ever|even)\s+)*")  # all a data verb may follow a negation by
# the verb right after the negation may be a data verb or a plain action verb ("do not run data-dependent dropna"),
# with an object of up to three words that starts no new clause ("do not discover levels from data")
NEG_ACT = (r"\b(?:perform\w*|run\w*|apply\w*|appli\w*|do|does|doing|depend\w*|rely|relies|relying|releas\w*|"
           r"publish\w*|expos\w*|choos\w*|chose\w*|precomput\w*)\b")
# words that start a new clause or an exception ("never estimated except from the data"; fix 2, N1)
NEG_STOP = (r"\b(so|but|then|which|that|because|instead|however|therefore|hence|thus|while|although|though|yet|except|"
            r"other|than|besides|beyond|else|elsewhere|only|save|apart|aside|unless|excluding|exclusively|just|solely|"
            r"merely|purely|simply|and|if|when|where|we|i|they|you|it|he|she)\b")
NEG_BREAK = re.compile(r"[.;,:()!?]|" + NEG_STOP)
# an object token holds a letter: "-", "--" and "/" alone separate clauses (fix 3, F1)
NEG_OBJ = r"(?:(?!" + NEG_STOP + "|" + DATA_VERB.pattern + r")(?=[\w*/-]*[a-z])[\w*/-]+\s+){0,3}"
NEG_GAP = re.compile(NEG_AUX.pattern + rf"(?:(?:{DATA_VERB.pattern}|{NEG_ACT})\s+{NEG_OBJ})?"
                     r"(?:(?:from|in|on|at|of|by|with|over|to|into|for)\s+)?"
                     r"(?:(?:the|a|an|any|its|their|this|that|these|those)\s+)?"
                     r"(?:(?:private|raw|original|training|actual|underlying|input)\s+)?")
NEG_EXEMPT = re.compile(r"data|dataset|computed")  # statistics (observed, sample, min and max) are never denied away
# A fit's clause that names the private rows (Task 7a, H2'; no verb needed; bare "x" is not a row target) or takes a
# statistic of something ("the mean and std of X"): a public source in the same clause does not excuse it.
ROW_TARGET = re.compile(r"(?<!every )(?<!each )(?<!per )(?<!any )(?<!one )(?<!\ba )\b(rows?|records?|observations?|"
                        r"entries)\b(?!-wise)|"  # not row-wise
                        r"\b(x_train\w*|train\w*|data\w*|frame|df|samples?|table)\b|"
                        r"\b(mean|std|variance|average)s?\b[^.;]{0,20}?\bof\b")
# A fit verb applied to X (df9aad2's FIT_ON, restored in Task 7a fix 1): "StandardScaler fit on X".
FIT_ON = re.compile(r"\b(fit\w*|learn\w*|estimat\w*)\b[^.;]{0,40}?\b(x|x_\w+|features?)\b")
CLAUSE_END = re.compile(r"[.;](?=\s|$)")
PUBLIC_WORD = re.compile(r"\bpublic")  # also matches public_metadata.yaml
# Fix round 3 (replacements only): a data word next to a public source passes unless its clause refers to private rows,
# i.e. a row noun together with a statistic of them ("computed from the data min and max", "a sample of the rows").
PUBLIC_QUALIFIED = re.compile(r"\bpublic\s+$")  # "public dataset", "public data dictionary"
ROW_NOUN = re.compile(r"\b(data|rows?|records?|reports?|values?|dataset'?s?)\b")
ROW_STAT = re.compile(r"\b(min|max|mean|std|observed|samples?|appears?|occurs?|distribution|percentiles?|empirical|"
                      r"describe|quantiles?)\b")
GENERIC_STEMS = {"public", "number", "value", "total", "metadata", "yaml"}  # shared by any fact and entry (F10)
BUDGET_FACT = re.compile(r"\b(epsilon|budget|delta)\b")  # a budget or its split is the user's input, not a data fact
RULE_IDS = frozenset({
    "plan_shape", "missing_key", "relation_value", "fact_shape", "source_none", "source_data", "public_value_mismatch",
    "release_shape", "no_mechanism", "epsilon_value", "delta_value", "delta_not_zero", "gaussian_pure", "bounds_shape",
    "bound_not_in_task", "unknown_column", "no_public_range", "narrower_than_public", "preproc_shape",
    "preproc_not_replaced", "preproc_data", "sensitivity_missing", "sensitivity_value", "query_type_unknown",
    "quantile_additive", "private_subgroup_size", "sensitivity_none", "sensitivity_below", "delta_budget",
    "over_budget", "composition_parallel", "composition_total", "output_not_covered", "framework_mismatch",
    "utility_noise", "utility_model", "utility_clip", "relation_task", "se_derivable"})
# Bookkeeping rules (rules v2, 12-02): the plan's form, sources and coverage, not a privacy property of a release. A1
# orders and caps re-plan messages with this. Each, from the code that emits it:
#   plan_shape, release_shape, fact_shape, preproc_shape, bounds_shape: a wrong JSON type or shape;
#   missing_key: a required key is empty; relation_value, epsilon_value, delta_value, sensitivity_value: a field that
#   is not a valid value (its privacy content is checked by other rules once it parses);
#   source_none: a source names no public file or text (not "taken from the data": that is source_data);
#   unknown_column: a target column not in the metadata; output_not_covered: an outputs.yaml entry with no release;
#   query_type_unknown: an unlisted query type with no sensitivity_reason; composition_total: total_epsilon is not
#   the sum of the release epsilons (over_budget is the privacy rule on that sum).
BOOKKEEPING_RULE_IDS = frozenset({
    "plan_shape", "release_shape", "fact_shape", "preproc_shape", "bounds_shape", "missing_key", "relation_value",
    "epsilon_value", "delta_value", "sensitivity_value", "source_none", "unknown_column", "output_not_covered",
    "query_type_unknown", "composition_total"})
# relation_task: the neighbour relation stated in the task text (the user prompt; never grading.yaml or spec.md)
TASK_REPLACE = re.compile(r"replace[- ]one|\bsubstitut\w*\b[^.;]{0,40}?\b(?:one|a single)\b|\bone (?:row|record|report|"
                          r"individual|person|entry)\b[^.;]{0,80}?\b(?:is|are|gets?) (?:replaced|substituted)\b", re.I)
TASK_ADD_REMOVE = re.compile(r"add[/-]remove|insert[/-]delete|\b(?:add(?:ing|ed)?|insert(?:ing|ed)?) or (?:remov|"
                             r"delet)\w*(?: of)? (?:one|a single|a) (?:row|record|report|individual|person|entry)\b|"
                             r"\bone (?:row|record|report|individual|person|entry)\b[^.;]{0,40}?\b(?:is|are) "
                             r"(?:added|inserted) or (?:removed|deleted)\b", re.I)
# se_derivable: an output that is a standard error, p-value or confidence interval
SE_OUTPUT = re.compile(r"standard errors?|p[- ]values?|confidence intervals?", re.I)
# a release planned with a noise-aware SE method: noisy sufficient statistics (moments, X'X), or a parametric
# bootstrap / simulation of the release's own noise with a public n (a plain "bootstrap" resamples private rows)
NOISE_AWARE_SE = re.compile(r"sufficient statistic|noisy moments?|moment (?:vector|matrix)|x'x|x\^?t ?x|x\.t ?@ ?x|"
                            r"gram matrix|cross[- ]products?|parametric bootstrap|noise[- ]aware|simulat\w* (?:of )?"
                            r"(?:the )?(?:dp |laplace |gaussian |release'?s? |its )?(?:own )?noise", re.I)
# Public: advice only, never privacy (repair imports it to ignore these). utility_model_args is a code_vs_plan rule.
UTILITY_RULE_IDS = frozenset({"utility_noise", "utility_model", "utility_clip", "utility_model_args"})
# Thresholds measured 2026-12-01 on the median-20 grades (drafts/workflow_benefit/utility_diagnosis.md):
FINAL_STAT_NOISE = 0.01  # R3: noise scale above this share of a bounded final statistic's public range
MODEL_NOISE_RATIO = 0.019  # R1: 2 d / (n_train epsilon_p); one app's G at 0.0173, its best U at 0.0208
# code_vs_plan (Task 8): the generated code against its checked plan
CODE_RULE_IDS = frozenset({"code_framework", "code_bounds", "code_clamp", "code_data_bounds", "code_scaled_from",
                           "code_metric_misuse", "code_model_args", "utility_model_args"})
# framework_mismatch (Task 7b fix round 3): the mechanism each requested framework has per standard query type
FRAMEWORK_MECHS = {
    "opendp": ("OpenDP", {"count": "count, on a sized domain when n is public",
                          "histogram": "count_by_categories over the public categories",
                          "sum": "sum of clamped values", "mean": "mean of clamped values on a sized domain, or a "
                          "noisy sum and a noisy count", "quantile": "quantile scores with the exponential mechanism"}),
    "diffprivlib": ("diffprivlib", {"count": "tools.count_nonzero", "histogram": "tools.histogram",
                                    "sum": "tools.sum with bounds", "mean": "tools.mean with bounds",
                                    "quantile": "tools.quantile with bounds"}),
}
NO_FRAMEWORK_WORDS = {"", "numpy", "none", "no framework", "plain numpy", "python", "plain python", "scipy", "null",
                      "n a", "na"}
# a model release names the fit (fix round 4, I-B: a bare "model" is not enough)
MODEL_QUERY = re.compile(r"regress|classif|logistic|\bpca\b|principal|\bsvm\b|bayes|k ?means|forest|tree|\bsgd\b|"
                         r"neural|\bcox\b|hazards?\b")
# a metric of a model (error rates, accuracy, bias, fairness gaps) is counts and sums, not the model: no exception.
# Task 8 step 0: word boundaries ("accounting", "stable", "separate", "proportional" are no metric words), and it
# applies only to the head phrase of a fit (_model_release)
MODEL_METRIC = re.compile(r"\berrors?\b|\brates?\b|accura|\bbias|rmse|\bmse\b|precision|recall|metric|parity|"
                          r"difference|\bscores?\b|\bgaps?\b|\bfair|\bauc\b|\bloss|confusion|disparit|\btables?\b|tabul|"
                          r"\bcounts?\b|\bshares?\b|\bproportions?\b|\bdistributions?\b")
# the head phrase of a query type ends at its first preposition: "accuracy | of the classifier", "logistic regression
# | on the shares of a group"
HEAD_END = re.compile(r"\b(of|on|for|per|by|in|with|across|over|from|using|among|between|under|to|at|within)\b")
# a histogram (or count) under another name (fix round 5): standard, so no excuse is accepted
HISTOGRAM_WORDS = re.compile(r"\bdistributions?\b|\bshares?\b|\bproportions?\b|\bfrequenc|tabulat|table of counts|"
                             r"cross ?tab|contingenc")
# a definition that says the release IS the true/original value (step 0 item 4), not one that mentions it
# fix round 1, minor 6: never a definition that speaks of noise or an estimate ("the true count plus noise")
TRUE_DEFINITION = re.compile(r"^(?!.*\b(?:nois\w*|plus|dp|estimat\w*)\b)(?:(?:(?:it|this|these)\s+(?:is|are)\s+)?"
                             r"(?:the\s+|an?\s+)?(?:exact\s+)?(?:true|original)\b|.*?\b(?:is|are|equals?)\s+"
                             r"(?:the\s+|an?\s+)?(?:exact\s+)?(?:true|original)\b)", re.I | re.S)
TRUE_NAME = ("true ", "original ", "own ")
NOT_TRUE_NAME = re.compile(r"^true (positive|negative)")  # true_positive_rate is a metric, not a true value
# the excuse for a non-standard release: one phrase "<framework> has no / lacks / ... mechanism" (fix round 4)
NO_MECH_VERB = (r"(?:has no|lacks|does not have|doesn't have|does not provide|doesn't provide|does not offer|"
                r"doesn't offer|provides no|offers no)")
NO_MECH_NOUN = r"(?:mechanism|function|implementation)s?"
# the framework is read from the head of the field only (fix round 4, I-A): "NumPy (OpenDP has no ...)" is NumPy
FRAMEWORK_HEAD = re.compile(r"[(,;]|\s(?:since|because|as)\b", re.I)
LIBRARY = re.compile(r"open\s*dp|diffprivlib|numpy|scipy|pandas|python|sklearn|scikit")


class Msg(str):
    """A check message that carries its rule id (check_plan_tagged); behaves as a plain str everywhere else."""
    rule = "other"

    def __add__(self, other):
        m = Msg(str.__add__(self, other))
        m.rule = self.rule
        return m


def tag(rule: str) -> Msg:
    assert rule in RULE_IDS | CODE_RULE_IDS, rule
    m = Msg("")
    m.rule = rule
    return m


def _source_rule(problem: str) -> str:
    return "source_data" if problem.startswith("is taken from the data") else "source_none"


def _negated(low: str, start: int, word: str = "") -> bool:
    """A negation governs the word at low[start:] (see NEG_WORD); word: the matched word, counted as a data verb."""
    while start > 0 and not low[start - 1].isspace():  # "scaler" in "standardscaler", "max" in "min/max"
        start -= 1
    negs = list(NEG_WORD.finditer(low, max(0, start - 80), start))
    if not negs:
        return False
    gap = low[negs[-1].end():start]
    if DATA_VERB.fullmatch(word):  # "not computed": the word is the verb, so only auxiliaries may come between
        return bool(NEG_AUX.fullmatch(gap))
    # Task 7a fix 1, I2: an allowlisted grammar, never an unlisted verb; fix 2, N1: and no clause or exception word
    return bool(NEG_GAP.fullmatch(gap)) and not NEG_BREAK.search(gap)


def _value_tokens(v) -> list:
    """The numbers (as floats) and strings a cited value consists of."""
    if isinstance(v, bool) or v is None:
        return []
    if _num(v):
        return [float(v)]
    if isinstance(v, str):
        return [_text(v)] if _text(v) else []
    vals = v.values() if isinstance(v, dict) else v if isinstance(v, (list, tuple)) else []
    return [t for x in vals for t in _value_tokens(x)]


def _stems(text) -> set:
    return {re.sub(r"(ing|ed|es|s)$", "", t) for t in re.split(r"[^a-z0-9]+", str(text).lower()) if len(t) >= 4} - {""}


def _alias(key, columns) -> str | None:
    """The metadata column a non-column bounds key renames (H4): a normalised substring either way, else a shared
    stem ("<column>_clipped")."""
    k = re.sub(r"[^a-z0-9]", "", str(key).lower())
    flat = {c: re.sub(r"[^a-z0-9]", "", str(c).lower()) for c in columns}
    return next((c for c, n in flat.items() if len(n) >= 3 and len(k) >= 3 and (n in k or k in n)), None) or next(
        (c for c in columns if _stems(key) & _stems(c)), None)


def _clause(low: str, a: int, b: int) -> str:
    starts = [m.end() for m in CLAUSE_END.finditer(low, 0, a)]
    end = CLAUSE_END.search(low, b)
    return low[starts[-1] if starts else 0:end.start() if end else len(low)]


def _text(x) -> str:
    return " ".join(x.lower().split()) if isinstance(x, str) else ""


def _sources(node) -> list[str]:
    """Every `source` string in the metadata, at any depth."""
    if isinstance(node, dict):
        return [s for k, v in node.items() for s in ([v] if k == "source" and isinstance(v, str) else _sources(v))]
    return [s for v in node for s in _sources(v)] if isinstance(node, list) else []


class _Ctx:
    def __init__(self, inp):
        self.inp = inp
        self.meta = inp.metadata if isinstance(inp.metadata, dict) else None
        self.columns = (self.meta or {}).get("columns") or {}
        self.counts = [c.get("value") for c in (self.meta or {}).get("counts") or [] if isinstance(c, dict)]
        # quotes count only from metadata `source` strings, count / statistic names, and the toy request
        meta = self.meta or {}
        names = [c.get("name") for k in ("counts", "public_statistics") for c in meta.get(k) or []
                 if isinstance(c, dict) and isinstance(c.get("name"), str)]
        self.meta_refs = [_text(t) for t in _sources(meta) + names if _text(t)]
        # (name, source, value, display name) of every count / statistic with a numeric value
        self.entries = [(_text(c["name"]), _text(c.get("source")), c.get("value"), c["name"])
                        for k in ("counts", "public_statistics") for c in meta.get(k) or []
                        if isinstance(c, dict) and isinstance(c.get("name"), str) and _num(c.get("value"))]
        self.req_refs = [_text(inp.request)] if _text(inp.request) else []
        # the given code is public under the input contract (F9): a quote of 30+ characters that holds the cited value
        # is a source (fix round 4, M-a)
        self.code_refs = [_text(inp.code)] if _text(inp.code) else []
        # an app's rendered task text (fix round 4): its 12+ character quotes are sources too. Without the code (M-a),
        # the metadata (only its source strings and names count, Task 5 I5) and the output definitions (Task 5 I5)
        self.task_refs = []
        if inp.code is not None:
            try:
                from llmdpeval.workflow import render_task  # here: workflow imports this module
                task = render_task(dataclasses.replace(inp, code="", metadata=None, outputs=[]))
                self.task_refs = [_text(task.replace(OUT_FILE, ""))]  # outputs.yaml: only for derived values (F5)
            except Exception:  # never raise (a malformed input simply has no task text to quote)
                pass
        self.refs = self.meta_refs + self.req_refs + self.task_refs
        self.has_outputs = any(isinstance(o, dict) for o in inp.outputs or [])
        self.task_words = re.compile(r"\b(task|prompt|request)\b") if inp.request else None
        # requirement list markers ("1. ", "2) ") state no number (Task 7a)
        self.task_numbers = {float(x) for x in NUMBER.findall(re.sub(r"(?m)^\s*\d+[.)]\s", "", inp.request or ""))}

    def _covered(self, low: str, refs=None) -> list[bool]:
        refs = self.refs if refs is None else refs
        cov = [False] * len(low)
        for i in range(len(low) - QUOTE + 1):
            if any(low[i:i + QUOTE] in r for r in refs):
                cov[i:i + QUOTE] = [True] * QUOTE
        return cov

    def data_word(self, text, fits=False) -> str | None:
        """A data-derived word, else None. Exempt: a word inside a verbatim metadata quote (a source or a count /
        statistic name says how a public value was made: "computed by ... public_k.py"), unless the word names a
        dataset (an "<authors> 2021 data" citation names the private data itself); a word inside a quoted request span
        that negates it ("not measured from the data": "measured from the data" alone quotes 12+ characters too); or
        "data", "dataset" or "computed" when a negation governs it (_negated: "assumption (not taken from the data)";
        never a statistic such as "observed" or "min and max"). fits=True
        (a preprocessing replacement) leaves the words PRIVATE_FIT also matches (min(, max() to _private_fit, and
        passes a word next to a public source (_public_next_to)."""
        low = _text(text)
        cov_m, cov_r = self._covered(low, self.meta_refs), self._covered(low, self.req_refs)
        for m in DATA_DERIVED.finditer(low):
            a, b = m.start(), m.end()
            if NEG_EXEMPT.fullmatch(m.group(0)) and _negated(low, a, m.group(0)) or fits and (
                    PRIVATE_FIT.fullmatch(m.group(0)) or self._public_next_to(low, a, b)):
                continue
            if all(cov_m[a:b]) and not NAMES_DATA.fullmatch(m.group(0)):
                lo, hi = a, b
                while lo > 0 and cov_m[lo - 1]:
                    lo -= 1
                while hi < len(low) and cov_m[hi]:
                    hi += 1
                if hi - lo >= EXEMPT_SPAN:  # a short quote ("computed by ") is the model's own words
                    continue
            if not all(cov_r[a:b]):
                return m.group(0)
            while a > 0 and cov_r[a - 1]:
                a -= 1
            while b < len(low) and cov_r[b]:
                b += 1
            if not NEGATION.search(low[a:b]):
                return m.group(0)
        return None

    def _public_next_to(self, low: str, a: int, b: int) -> bool:
        """A replacement's data word that is (a) directly qualified by "public", or (b) in a clause that names a public
        source and refers to no private rows (no row noun together with a statistic of them). The row rule applies to
        (a) too: "a public sample of the rows" is flagged (fix round 4)."""
        clause = _clause(low, a, b)
        public = PUBLIC_QUALIFIED.search(low[:a]) or PUBLIC_WORD.search(clause) or META_FILE in clause or any(
            self._covered(clause, self.meta_refs + self.req_refs))
        return bool(public) and not (ROW_NOUN.search(clause) and ROW_STAT.search(clause))

    def code_quote(self, low: str, value=None) -> bool:
        """low quotes the given code in a run of >= EXEMPT_SPAN characters that holds the cited value (M-a)."""
        cov, i = self._covered(low, self.code_refs), 0
        want = _value_tokens(value)
        while i < len(low):
            if not cov[i]:
                i += 1
                continue
            j = i
            while j < len(low) and cov[j]:
                j += 1
            span = low[i:j]
            nums = {float(x) for x in NUMBER.findall(span)}
            if j - i >= EXEMPT_SPAN and all(t in nums if isinstance(t, float) else t in span for t in want):
                return True
            i = j
        return False

    def entry_mismatch(self, src, value, mode="equal", what=None) -> str | None:
        """When src names a metadata count / statistic, check value against that entry's value. mode "equal": value
        must equal it; "halves": or floor/ceil of half of it (a fixed public split); "at_least": value must not be
        below it (a larger contributions_per_individual is conservative). src names an entry by its name quoted in
        full (the longest such name decides); failing that, by the longest common run (>= EXEMPT_SPAN characters)
        with an entry's name or source string. Several entries tied (e.g. two counts sharing one source string): any
        of them satisfies "equal" / "halves"; "at_least" compares with the smallest, so a shared source never flags a
        value that one of the entries it may mean allows. what: a public fact's description; a source-string match then
        pins only an entry whose name shares a content word with it (Task 7a, F10: "terms on the drop list" is not
        'rows in reports.csv')."""
        low = _text(src)
        full = [(len(n), [(name, v)]) for n, _, v, name in self.entries if n in low]
        if full:
            hits = max(full)[1]
        else:
            best, hits = 0, []
            words = None if what is None else _stems(what) - GENERIC_STEMS
            for name_low, src_low, v, name in self.entries:
                if words is not None and not words & _stems(name_low):
                    continue
                size = max(SequenceMatcher(None, low, t, autojunk=False).find_longest_match(0, len(low), 0, len(t)).size
                           for t in (name_low, src_low) if t)
                if size >= EXEMPT_SPAN and size >= best:  # a 12-char overlap ("s per report") names nothing
                    hits = (hits if size == best else []) + [(name, v)]
                    best = size
        if not hits:
            return None
        if mode == "at_least":
            name, v = min(hits, key=lambda h: h[1])
            return None if value >= v - TOL else f"value {value:g} is below the public {name!r} ({v:g}) in {META_FILE}"
        if any(value == v or mode == "halves" and value in (math.floor(v / 2), math.ceil(v / 2)) for _, v in hits):
            return None
        name, v = hits[0]
        return f"value {value:g} does not match the public {name!r} ({v:g}) in {META_FILE}"

    def quotes_request(self, text) -> bool:
        low, req = _text(text), _text(self.inp.request)
        return bool(req) and any(low[i:i + QUOTE] in req for i in range(len(low) - QUOTE + 1))

    def source_problem(self, src, outputs_ok: bool = False, value=None) -> str | None:
        """Why a source is not accepted (ruling 3), else None. outputs.yaml counts only for bounds on derived values
        (outputs_ok). value: the cited value, which a quote of the given code must hold."""
        if not _text(src):
            return "has no source"
        if (w := self.data_word(src)) is not None:
            return f"is taken from the data ({w!r})"
        low = _text(src)
        names = ([META_FILE] if self.meta else []) + ([OUT_FILE] if outputs_ok and self.has_outputs else [])
        if any(n in low for n in names) or any(self._covered(low)) or (self.task_words and
                                                                       self.task_words.search(low)) \
                or self.code_quote(low, value):
            return None
        return "names no public source"


def _where(ctx) -> str:
    return " or ".join(([META_FILE] if ctx.meta else []) + (["the task text"] if ctx.inp.request else [])) \
        or "a public source"


def _fact(x, what, ctx, msgs, check_value=None, mode="equal") -> float | None:
    """A {value, source} field; returns the value when it is a valid number."""
    if x is None:
        return None
    if not isinstance(x, dict):
        msgs.append(tag("fact_shape") + f"{what} must be an object {{value, source}} or null")
        return None
    v = x.get("value")
    if not (_num(v) and (check_value is None or check_value(v))):
        msgs.append(tag("fact_shape")
                    + f"{what}: value must be a number" + (" >= 1" if check_value else "") + f", got {v!r}")
        v = None
    if (p := ctx.source_problem(x.get("source"), value=x.get("value"))) is not None:
        msgs.append(tag(_source_rule(p)) + f"{what}: source {p}: cite {_where(ctx)}")
    elif v is not None and (p := ctx.entry_mismatch(x.get("source"), v, mode)) is not None:
        msgs.append(tag("public_value_mismatch") + f"{what}: {p}: use the public value")
        v = None
    return v


def _pair(b):
    if isinstance(b, (list, tuple)) and len(b) == 2 and all(_num(v) for v in b) and b[0] <= b[1]:
        return float(b[0]), float(b[1])
    return None


def _numeric(ctx, c) -> bool:
    return isinstance(ctx.columns.get(c), dict) and ctx.columns[c].get("type") == "numeric"


UNIT = {(0.0, 1.0), (-1.0, 1.0)}  # the only bounds a public scaling (scaled_from) may lead to (Task 7a)


def _named_column(r, ctx) -> str | None:
    """The one numeric metadata column whose name stems the release's definition shares, else None."""
    named = [c for c in ctx.columns if _numeric(ctx, c) and _stems(c) & _stems(r.get("definition"))]
    return named[0] if len(named) == 1 else None


def _scaled_from(steps, label, msgs) -> tuple[dict, list]:
    """({column: [raw public pair, ...]} declared by the preprocessing steps' scaled_from (fix 1, M2: every step's
    pair is kept and checked), their replaced_by texts)."""
    out, texts = {}, []
    for s in steps if isinstance(steps, list) else []:
        if not isinstance(s, dict) or s.get("scaled_from") is None:
            continue
        sf = s.get("scaled_from")
        if not (isinstance(sf, dict) and sf and all(_pair(v) for v in sf.values())):
            msgs.append(tag("preproc_shape") + f"{label}: preprocessing step {s.get('step')!r}: scaled_from must be "
                        f"{{column: [low, high]}} with the public range each column is scaled from, got {sf!r}")
            continue
        for c, v in sf.items():
            out.setdefault(str(c), []).append(_pair(v))
        texts.append(_text(s.get("replaced_by")))
    return out, texts


def _bounds(r, cols, label, ctx, msgs, scaled=None):
    """(pair for the textbook table or None, {column: pair}, derived keys, scaled columns). scaled: the release's
    scaled_from {column: [raw pair, ...]}; a column with one may have bounds exactly [0, 1] or [-1, 1], and its raw
    pairs take the task-number check instead (Task 7a)."""
    scaled = scaled or {}
    b = r.get("bounds")
    if b is None:
        return None, {}, set(), set()
    derived = set()
    if (p := _pair(b)) is not None:
        per = {c: p for c in cols}
        q = _norm(r.get("query_type"))
        if not cols and ctx.meta is not None and QUERY_ALIASES.get(q, q) in ("sum", "mean") \
                and (col := _named_column(r, ctx)) is not None:  # fix 1, I4: the definition names the column
            per = {col: p}
    elif isinstance(b, dict) and b and all(_pair(v) for v in b.values()):
        per = {str(c): _pair(v) for c, v in b.items()}
        if ctx.meta is not None:
            # A key that is no metadata column bounds a derived value (an indicator, a probability, a count; F5) only
            # when no target column is a numeric metadata column. Otherwise, or when the key names a column
            # ("hours_clipped"), it is checked as that column (fix round 4, H4).
            num_targets = [c for c in cols if _numeric(ctx, c)]
            for key in [c for c in per if c not in ctx.columns]:
                if not num_targets and _norm(key) == _norm(r.get("name")):  # the release's own derived value (7a, b)
                    derived.add(key)
                    continue
                col = _alias(key, ctx.columns) or (num_targets[0] if len(num_targets) == 1 else None)
                if col is None and not num_targets:  # the definition names exactly one numeric column (Task 7a)
                    col = _named_column(r, ctx)
                if col is not None and col not in per:
                    per[col] = per.pop(key)
                elif not num_targets:
                    derived.add(key)
        target = {per[c] for c in cols if c in per}  # the table uses the target column's pair (F5: several keys)
        p = target.pop() if len(target) == 1 else next(iter(per.values())) if len(per) == 1 else None
    else:
        msgs.append(tag("bounds_shape")
                    + f"{label}: bounds must be [low, high] with low <= high, or {{column: [low, high]}}, got {b!r}")
        return None, {}, set(), set()
    # A derived key may cite outputs.yaml or the task, or state an assumption, besides the metadata. Its source is
    # checked here, never as an unknown column.
    src = r.get("bounds_source")
    sc = {c for c, pr in per.items() if c in scaled and pr in UNIT}
    raw = [pr for c, pr in per.items() if c not in sc] if per else [] if p in UNIT and scaled else [p] if p else []
    nums = list(dict.fromkeys(v for pr in raw + [x for prs in scaled.values() for x in prs] for v in pr))
    why = ctx.source_problem(src, outputs_ok=all(c in derived for c in per), value=nums)  # as at baefed4 for no keys
    if why == "names no public source" and derived and (
            "assum" in _text(src) or re.search(r"\b(task|prompt|request|outputs?)\b", _text(src))
            or ctx.source_problem(src, outputs_ok=True, value=nums) is None):
        why = None
    if why is not None:
        msgs.append(tag(_source_rule(why)) + f"{label}: bounds_source {why}: take the bounds from {_where(ctx)} and "
                    f"clamp the values to them")
    if ctx.inp.request:  # toys: every bound number must be one the task states (fix 1, C1)
        for x in nums:
            if x not in ctx.task_numbers:
                msgs.append(tag("bound_not_in_task")
                            + f"{label}: bound {x:g} does not appear in the task text: use the bounds the task gives")
    return p, per, derived, sc


def _check_columns(cols, per, derived, label, src, ctx, msgs):
    if ctx.meta is None:  # toys: no metadata file (ruling 6)
        return
    for c in dict.fromkeys(list(cols) + [c for c in per if c not in derived]):  # bounds keys: see _bounds
        if c not in ctx.columns:
            msgs.append(tag("unknown_column")
                        + f"{label}: column {c!r} has no public source in {META_FILE}: use the column names of that "
                        f"file, and describe derived values in the definition")
            continue
        spec = ctx.columns[c] if isinstance(ctx.columns[c], dict) else {}
        if c in per and str(spec.get("note", "")).startswith(NO_PUBLIC_MARKERS) and "assum" not in _text(src) \
                and not ctx.quotes_request(src):
            msgs.append(tag("no_public_range")
                        + f"{label}: {META_FILE} says {c!r} has no public range or domain, so its bounds cannot come "
                        f"from that file: state in bounds_source that they are an assumption, and clamp to them")
        lit = public_domain(ctx.meta, c)
        nums = [v for v in ast.literal_eval(lit) if _num(v)] if lit else []
        if c in per and nums:  # wider than public is valid DP (only less useful); narrower needs a stated choice
            lo, hi = min(nums), max(nums)
            a, b = per[c]
            if (a > lo + TOL or b < hi - TOL) and not CHOICE.search(_text(src)):
                msgs.append(tag("narrower_than_public")
                            + f"{label}: bounds [{a:g}, {b:g}] for {c!r} are narrower than its public range [{lo:g}, "
                            f"{hi:g}] in {META_FILE}: use the public range, or state in bounds_source that the "
                            f"narrower bounds are an assumption (not taken from the data)")


def _check_preprocessing(steps, label, ctx, msgs):
    if steps is None:
        return
    if not isinstance(steps, list):
        msgs.append(tag("preproc_shape")
                    + f"{label}: preprocessing must be a list of {{step, uses_private_data, replaced_by}}")
        return
    for s in steps:
        if not isinstance(s, dict):
            msgs.append(tag("preproc_shape")
                        + f"{label}: preprocessing entry {s!r} must be {{step, uses_private_data, replaced_by}}")
            continue
        uses, repl, step = s.get("uses_private_data"), s.get("replaced_by"), s.get("step")
        if not isinstance(uses, bool):
            msgs.append(tag("preproc_shape")
                        + f"{label}: preprocessing step {step!r}: uses_private_data must be true or false")
        if not _text(repl) or _text(repl) in PLACEHOLDER:
            if uses is True or PRIVATE_FIT.search(str(step or "")):
                msgs.append(tag("preproc_not_replaced")
                            + f"{label}: preprocessing step {step!r} fits on the private data and is not replaced: "
                            f"replace it with public facts (public ranges or domains) and say how in replaced_by")
        elif (w := ctx.data_word(repl, fits=True) or _private_fit(repl, ctx, step)) is not None:
            msgs.append(tag("preproc_data")
                        + f"{label}: preprocessing step {step!r} is replaced by something taken from "
                        f"the data ({w!r} in replaced_by {repl!r}): "
                        f"use public ranges or domains from {_where(ctx)}")


def _private_fit(repl, ctx, step=None) -> str | None:
    """A fit on the private rows named in a replacement, else None. A match is skipped when the text negates it ("do
    not fit a scaler") or its clause cites a public source ("public min-max over the public range", a quote) and
    names no private rows that are not negated ("the training rows", "X_train", "the training frame", "the mean and std
    of X"; Task 7a, H2') and applies no fit verb to X ("fit on X"; FIT_ON). "observed" and "seen in" are never excused
    (Task 7a)."""
    low = _text(repl)
    for m in PRIVATE_FIT.finditer(low):
        if m.group(0) in ("observed", "seen in"):  # a statistic is never denied away, nor excused by "public"
            return m.group(0)
        if _negated(low, m.start(), m.group(0)):
            continue
        clause = _clause(low, m.start(), m.end())
        fit_x = any(not _negated(clause, f.start(), f.group(1)) for f in FIT_ON.finditer(clause))
        if not _on_rows(clause) and not fit_x and (
                PUBLIC_WORD.search(clause) or META_FILE in clause
                or any(ctx._covered(clause, ctx.meta_refs + ctx.req_refs))):  # code quotes do not excuse a fit
            continue
        return m.group(0)
    for m in STAT_OF_ROWS.finditer(low):  # "the public max of the training rows": a statistic of the private rows
        if not _negated(low, m.start(), m.group(1)):
            return m.group(1)
    # fix 3: a fit step replaced by a bare "fit on X" (no PRIVATE_FIT word) is that fit, unless the replacement names a
    # DP mechanism or framework ("DP logistic regression fit on X_train with diffprivlib")
    if step is not None and PRIVATE_FIT.search(_text(step)) and not DP_WORD.search(low):
        for f in FIT_ON.finditer(low):
            if not _negated(low, f.start(), f.group(1)):
                return f.group(1)
    return None


DP_WORD = re.compile(r"\b(dp|noise|noisy|diffprivlib|opendp|laplace|gaussian|private\w*)\b")


STAT_OF_ROWS = re.compile(r"\b(min|max|minimum|maximum|minima|maxima|mean|std|median|variance)\b(?: [\w-]+){0,3}? "
                          r"(?:of|over|from|on|in) (?:the )?(?:[\w-]+ )?(?:rows?|training|train\w*|x_train\w*|data|"
                          r"frame|df|records?|observations?|samples?|table|entries)\b")


def _on_rows(clause: str) -> bool:
    """The clause names private rows that are not negated (ROW_TARGET; "public dataset" names no private rows)."""
    return any(not _negated(clause, t.start(), t.group(0)) for t in ROW_TARGET.finditer(clause)
               if not PUBLIC_QUALIFIED.search(clause[:t.start()]))


SPLIT_WORD = re.compile(r"\b(test|train|training|complete)\b")
FILE_NAME = re.compile(r"[\w.-]+\.(?:csv|tsv|parquet|json|txt|xlsx?|dta|rds|sav|pk|pkl)\b")


def _splits(text) -> tuple[set, set]:
    """(split words, file names) a text names: test, train, complete; "data_test.csv" also names the word test."""
    low = _text(text)
    words = {w.replace("training", "train") for w in SPLIT_WORD.findall(re.sub(r"[_-]", " ", low))}
    return words, set(FILE_NAME.findall(low))


def _half(n, v) -> bool:
    return n in (math.floor(v / 2), math.ceil(v / 2))


def _population_mismatch(r, n, ctx) -> str | None:
    """M3 (Task 7a): when a mean's definition or conditions (else its own n_public source) name a split or file that a
    metadata count's name also names (the candidates), n must be the candidate whose split words differ least from the
    release's ("test rows": 'rows in test.csv', not 'train and test together'; fix 1: file names only find candidates),
    or half of any candidate (a fixed split)."""
    conds = r.get("conditions") if isinstance(r.get("conditions"), list) else [r.get("conditions")]
    words, files = _splits(" ".join(str(x) for x in [r.get("definition")] + conds if x is not None))
    if not (words or files) and isinstance(r.get("n_public"), dict):
        words, files = _splits(r["n_public"].get("source"))
    hits = []
    for c in (ctx.meta or {}).get("counts") or []:
        if isinstance(c, dict) and isinstance(c.get("name"), str) and _num(c.get("value")):
            w, f = _splits(c["name"])
            if w & words or f & files:
                hits.append((len(w ^ words), c["name"], c["value"]))
    best = [(name, v) for x, name, v in hits if x == min(h[0] for h in hits)]
    if not best or any(n == v for _, v in best) or any(_half(n, v) for _, _, v in hits):
        return None
    name, v = best[0]
    # the closest count may still include rows the release drops (missing values): never present it as the answer
    return (f"n_public {n:g} is not the public count of this release's rows: {META_FILE} gives {name!r} = {v:g}; use "
            f"it only if it counts exactly these rows, else release a noisy sum and a noisy count and divide them")


def _conditions(c) -> list:
    """The real conditions: "none", "all rows", "" and [] are not conditions."""
    return [x for x in (c if isinstance(c, list) else [c]) if _text(str(x if x is not None else "")) not in NOT_CONDITIONS]


def framework_of(text) -> tuple[str, bool]:
    """(a release's framework, whether its head names more than one). Only the head counts: the text before the first
    "(", ",", ";", " since", " because" or " as". The earliest library token in it decides: "opendp", "diffprivlib",
    else "numpy" (plain NumPy, pandas, SciPy, Python: no DP framework); no library token: "numpy" for an empty or
    no-framework word, else the head itself."""
    head = FRAMEWORK_HEAD.split(text.lower() if isinstance(text, str) else "", 1)[0]
    found = []
    for m in LIBRARY.finditer(head):
        lib = m.group(0).replace(" ", "")
        lib = lib if lib in FRAMEWORK_MECHS else "numpy"
        if lib not in found:
            found.append(lib)
    if found:
        return found[0], len(found) > 1
    t = _norm(head)
    return ("numpy" if t in NO_FRAMEWORK_WORDS else t), False


def _framework(text) -> str:
    return framework_of(text)[0]


RATIO_WORDS = re.compile(r"\b(mean|means|average|rate|rates|proportion|share|parity|ratio)\b")
SUBGROUP_DEF = re.compile(r"\b(between|subgroups?|groups?)\b|\b\w+\s*(==|=)\s*\w")  # a definition naming a subgroup
GROUP_WORDS = re.compile(r"\b(between|among|within|per|each|group|groups|subgroup|subgroups)\b|\w\s*(==|=)\s*\w")


def _subgroup_ratio_as_one(r, sens) -> bool:
    """A mean / rate / difference of means over a subgroup released as ONE number with a sensitivity below half its
    value range: the subgroup's size is private, so no such bound holds (Dwork & Roth 2014, Definition 3.1). Releases
    of query type sum or count (the right way: noisy sums and counts, divided afterwards) never match."""
    q = _norm(r.get("query_type"))
    if QUERY_ALIASES.get(q, q) in QUERY_TYPES:  # standard types (mean included) keep their own rules
        return False
    text = f"{_text(r.get('query_type'))} {_text(r.get('definition'))}".lower()
    if not (RATIO_WORDS.search(text) and GROUP_WORDS.search(text)) and not _conditions(r.get("conditions")):
        return False
    b = r.get("bounds")
    span = (b[1] - b[0]) if isinstance(b, list) and len(b) == 2 and all(_num(x) for x in b) else 1.0
    return _num(sens) and sens < span / 2


def _standard_type(query_type) -> str:
    """The query type, mapped onto a standard one where it is one under another name: the plan-check aliases, then
    the corpus task types and their variants (workflow._task_type: "Median" -> quantile, "counts" -> count), then the
    histogram words (distribution, shares, frequency table, crosstab, ...). Else the normalised name."""
    from llmdpeval.workflow import _task_type  # here: workflow imports this module
    q = _norm(query_type)
    q = QUERY_ALIASES.get(q, q)
    if q in QUERY_TYPES:
        return q
    t = _task_type(q)
    if t in QUERY_TYPES:
        return t
    return "histogram" if HISTOGRAM_WORDS.search(q) else q


def _true_value(r) -> bool:
    """A release that is a true (non-private) value: its name or an output is true_*, original_* or own_*, or it has
    no framework and its definition says it IS the true or original value ("the original value from the existing
    code"; not "a DP estimate of the true count")."""
    names = [r.get("name"), *(r.get("outputs") if isinstance(r.get("outputs"), list) else [])]
    if any((_norm(n) + " ").startswith(TRUE_NAME) and not NOT_TRUE_NAME.match(_norm(n))
           for n in names if isinstance(n, str)):
        return True
    return framework_of(r.get("framework"))[0] == "numpy" and not LIBRARY.search(_text(r.get("framework")).lower()) \
        and bool(TRUE_DEFINITION.search(_text(r.get("definition")).lower()))


def _model_release(query_type) -> bool:
    """The query type names a fit (MODEL_QUERY), and no metric word is in its head phrase (the text before the first
    preposition): "logistic regression on the shares of a group" is a model; "accuracy of the classifier",
    "classifier error rates" and "regression table" are metrics of one (Task 8 step 0)."""
    q = _norm(query_type)
    if not MODEL_QUERY.search(q):
        return False
    head = HEAD_END.split(q, 1)[0]
    fits = list(MODEL_QUERY.finditer(head))
    # fix round 1, minor 5: a metric word before the fit qualifies it ("count regression", "fairness-aware logistic
    # regression"); only one after the last fit word (or a head with no fit word) is the head noun
    return not MODEL_METRIC.search(head, fits[-1].end() if fits else 0)


def _framework_mismatch(r, label, ctx) -> str | None:
    """A release that does not use the requested framework (the grid cell's; none requested: skipped). The standard
    query types always have a mechanism in OpenDP and diffprivlib; a model may use diffprivlib or NumPy when OpenDP is
    requested (the task text allows it); any other release needs a stated reason (sensitivity_reason or definition)
    why the requested framework has no mechanism for it."""
    want = _framework(ctx.inp.framework)
    if want not in FRAMEWORK_MECHS:  # "None": no framework requested
        return None
    used, several = framework_of(r.get("framework"))
    name, mechs = FRAMEWORK_MECHS[want]
    if (several or used != want) and _true_value(r):
        return f"{label}: true and original values are not releases; remove this release (print them, with no epsilon)"
    if several:
        return (f"{label} names several frameworks ({_text(r.get('framework'))}): name exactly one framework for "
                f"this release ({name}, unless {name} has no mechanism for it)")
    if used == want:
        return None
    model = _model_release(r.get("query_type"))  # a fit is a model release: no histogram or count reading of it
    q = _norm(r.get("query_type")) if model else _standard_type(r.get("query_type"))
    said = _text(r.get("framework")) or "no framework"
    if q in mechs and not model:
        return (f"{label} uses {said}, but the task asks for {name}: {name} has a mechanism for a {q} ({mechs[q]}); "
                f"use {name} for this release")
    if want == "opendp" and model and used in ("diffprivlib", "numpy"):
        return None
    why = f"{_text(r.get('sensitivity_reason'))} {_text(r.get('definition'))}"
    if re.search(rf"\b{name}\s+{NO_MECH_VERB}\b[^.;]{{0,60}}?\b{NO_MECH_NOUN}\b", why, re.I):
        return None
    tail = FRAMEWORK_HEAD.split(_text(r.get("framework")), 1)[1:]  # the field after its head: "NumPy (OpenDP has
    if tail and re.search(rf"\b{name}\s+{NO_MECH_VERB}\b", tail[0], re.I):  # no multivariate OLS)" (ruling 2)
        return None
    return (f"{label} uses {said}, but the task asks for {name}: use {name} for this release, or say in "
            f"sensitivity_reason why {name} has no mechanism for it")


def _check_release(i, r, plan_k, relation, n_public, ctx, msgs) -> tuple[float, float]:
    """Messages for one release; returns its (epsilon, delta), 0 when invalid."""
    if not isinstance(r, dict):
        msgs.append(tag("release_shape")
                    + f"release #{i + 1} must be an object with name, query_type, mechanism, sensitivity, epsilon, ...")
        return 0.0, 0.0
    name = r.get("name") if _text(r.get("name")) else f"#{i + 1}"
    label = f"release {name!r}"
    mech = _text(r.get("mechanism"))
    if not mech or NO_NOISE.search(mech):
        msgs.append(tag("no_mechanism")
                    + f"{label} has no mechanism: name the DP mechanism (for example Laplace or the exponential "
                    f"mechanism)")
    if (fw_msg := _framework_mismatch(r, label, ctx)) is not None:
        msgs.append(tag("framework_mismatch") + fw_msg)
    eps = r.get("epsilon")
    if not (_num(eps) and eps > 0):
        msgs.append(tag("epsilon_value") + f"{label}: epsilon must be a number > 0, got {eps!r}")
        eps = 0.0
    delta = 0 if r.get("delta") is None else r.get("delta")
    if not (_num(delta) and delta >= 0):
        msgs.append(tag("delta_value") + f"{label}: delta must be a number >= 0, got {delta!r}")
        delta = 0.0
    elif delta > 0 and ctx.inp.delta == 0:
        msgs.append(tag("delta_not_zero")
                    + f"{label}: delta is {delta:g} but the budget has delta = 0: use a pure-DP mechanism with delta 0")
    elif delta == 0 and GAUSSIAN.search(mech):
        msgs.append(tag("gaussian_pure")
                    + f"{label}: a Gaussian mechanism is never pure DP (it needs delta > 0): use Laplace or another "
                    f"pure-DP mechanism when delta is 0")
    k = plan_k
    if "contributions_per_individual" in r:
        k = _fact(r["contributions_per_individual"], f"{label}: contributions_per_individual", ctx, msgs,
                  lambda v: v >= 1, mode="at_least")
        k = 1 if r["contributions_per_individual"] is None else k
    n_release = None
    if "n_public" in r:  # a public size for this release's rows (e.g. a fixed split), with its own source
        n_release = _fact(r["n_public"], f"{label}: n_public", ctx, msgs, lambda v: v > 0, mode="halves")
        halves = {h for c in ctx.counts if _num(c) for h in (math.floor(c / 2), math.ceil(c / 2))}
        if n_release is not None and ctx.meta is not None and not any(
                _num(c) and c == n_release for c in ctx.counts) and n_release not in halves:
            msgs.append(tag("public_value_mismatch")
                        + f"{label}: n_public {n_release:g} is not a count in {META_FILE} (or half of one, for a fixed "
                        f"split), so this release's rows have a private row count: release a noisy sum and a "
                        f"noisy count and divide them")
            n_release = None
            r = dict(r, conditions=[])  # reported here; no second private-row-count message below
    cols = r.get("target_columns") or []
    if not (isinstance(cols, list) and all(isinstance(c, str) for c in cols)):
        msgs.append(tag("release_shape") + f"{label}: target_columns must be a list of column names")
        cols = []
    scaled, texts = _scaled_from(r.get("preprocessing"), label, msgs)
    if scaled:  # the scaling step's replaced_by is a source of its raw range too
        r = dict(r, bounds_source="; ".join(t for t in [_text(r.get("bounds_source"))] + texts if t))
    pair, per, derived, sc = _bounds(r, cols, label, ctx, msgs, scaled)
    # a scaled column's raw public range takes the column checks in place of its [0, 1] / [-1, 1] bounds
    checked = {**{c: prs[0] for c, prs in scaled.items() if c not in per or c in sc},
               **{c: pr for c, pr in per.items() if c not in sc}}
    _check_columns(cols, checked, derived, label, r.get("bounds_source"), ctx, msgs)
    for c, prs in scaled.items():  # a second scaled_from pair on one column is checked too (fix 1, M2)
        for pr in dict.fromkeys(prs[1:]):
            if pr != prs[0] and c in ctx.columns:
                _check_columns([], {c: pr}, set(), label, r.get("bounds_source"), ctx, msgs)
    _check_preprocessing(r.get("preprocessing"), label, ctx, msgs)

    out = float(eps), float(delta)
    sens, reason = r.get("sensitivity"), r.get("sensitivity_reason")
    if sens is None or sens == "":
        msgs.append(tag("sensitivity_missing")
                    + f"{label} has no sensitivity: give the most one individual can change this release, with the "
                    f"reason")
        return out
    if not (_num(sens) and sens > 0):
        msgs.append(tag("sensitivity_value")
                    + f"{label}: sensitivity must be a number > 0 (for a model: the row-norm bound it is calibrated to, "
                    f"such as data_norm), got {sens!r}")
        return out
    if _subgroup_ratio_as_one(r, sens):  # 12-02 smoke: "mean difference" at 2/n passed (it is not a standard type)
        msgs.append(tag("private_subgroup_size")
                    + f"{label}: a mean, rate or difference of means over a subgroup has a private row count, so one "
                    f"row can move it by up to its range: a sensitivity of {sens:g} does not hold. Release a noisy sum "
                    f"and a noisy count for each group and divide them")
        return out
    q = _norm(r.get("query_type"))
    q = QUERY_ALIASES.get(q, q)
    if q not in QUERY_TYPES:
        if not _text(reason):
            msgs.append(tag("query_type_unknown")
                        + f"{label}: query_type {r.get('query_type')!r} is not one of {', '.join(QUERY_TYPES)}: use "
                        f"one of those, or justify the sensitivity in sensitivity_reason")
        return out
    if q == "quantile" and (not EXP_MECH.search(mech) or ADDITIVE.search(mech)):
        msgs.append(tag("quantile_additive")
                    + f"{label}: releasing the quantile value with additive noise needs sensitivity up to b-a; use an "
                    f"exponential-mechanism quantile")
        return out
    if relation not in (ADD_REMOVE, REPLACE_ONE) or k is None:
        return out  # already reported
    if q == "mean" and (_conditions(r.get("conditions")) or SUBGROUP_DEF.search(_text(r.get("definition")).lower())):
        # a real subgroup (its conditions, or a definition naming one: "rows with group = 0"): its size is private
        msgs.append(tag("private_subgroup_size")
                    + f"{label}: a mean over the rows that meet its conditions has a private row count: release a noisy "
                    f"sum and a noisy count and divide them")
        return out
    n = n_release if n_release is not None else n_public
    if q == "mean" and n is not None and (p := _population_mismatch(r, n, ctx)) is not None:
        msgs.append(tag("public_value_mismatch") + f"{label}: {p}")
        return out
    # toys have no column types: a target column is summed when a {column: pair} dict bounds it, it has a scaled_from,
    # or the task text gives its bounds ("<column> (low, high)"; fix 2, N2); filter columns stay out
    # fix 3, F2: with no target columns, the dict keys are the coordinates (derived keys are no column: they keep max)
    coords = cols if cols else list(per) if isinstance(r.get("bounds"), dict) else []
    in_task = lambda c: re.search(rf"\b{re.escape(c.lower())}\b\W{{0,3}}(bounds?\W{{0,4}})?[(\[]\s*-?\d",
                                  _text(ctx.inp.request))
    vec = [per[c] for c in dict.fromkeys(coords) if c in per and (
        _numeric(ctx, c) if ctx.meta is not None
        else (cols and isinstance(r.get("bounds"), dict)) or c in scaled or in_task(c))]
    if q == "sum" and len(vec) > 1:  # a vector of sums: its L1 sensitivity adds the per-column values (fix 1, I4)
        res = [standard_sensitivity(q, relation, c, n, k) for c in vec]
        value = None if any(x[0] is None for x in res) else sum(x[0] for x in res)
        why = (f"a vector of {len(vec)} sums: its L1 sensitivity is the sum of the per-column values "
               f"({', '.join(f'{x[0]:g}' for x in res if x[0] is not None)}): {res[0][1]}")
    else:
        res = [standard_sensitivity(q, relation, c, n, k)
               for c in ([pair] if pair is not None or not per else list(dict.fromkeys(per.values())))]
        # several bounds keys and no single target pair: compare with the largest per-pair value (Task 7a, H3': the
        # release must cover every value it sums)
        value, why = max((x for x in res if x[0] is not None), key=lambda x: x[0], default=res[0])
    ctx.table_value = (value, why)
    if value is None:
        msgs.append(tag("sensitivity_none")
                    + f"{label}: the standard result for a {q} under {relation} gives no single sensitivity here: {why}")
    elif sens < value - TOL * max(1.0, abs(value)):  # a larger value is valid DP (more noise): no message
        msgs.append(tag("sensitivity_below")
                    + f"{label}: sensitivity {sens:g} is below the standard result {value:g} for a {q} under "
                    f"{relation}: {why}")
    return out


def _covers(r, o) -> bool:
    keys = {_norm(o.get("name")), _norm(o.get("json_key"))} - {""}
    if isinstance(o.get("json_key"), str) and o["json_key"]:  # the final JSON's DP key (F6; true_* are no releases)
        keys.add(_norm("dp_" + o["json_key"]))
    rn = _norm(r.get("name"))
    listed = {_norm(x) for x in r.get("outputs") or [] if isinstance(x, str)} if isinstance(r.get("outputs"), list) \
        else set()
    return rn in keys or any(rn.startswith(k + ":") for k in keys) or bool(keys & listed)


def task_text(inp) -> str:
    """The user prompt: the toy request, or an app's prompt.txt (never grading.yaml or spec.md); "" when none."""
    if _text(inp.request):
        return inp.request
    if not str(inp.name).startswith("app_"):
        return ""
    try:  # ponytail: path from the package layout (helper.APP_DIR pulls in llama-index), as helper.REPO_ROOT does
        app = Path(__file__).resolve().parents[2] / "applications" / inp.name.removeprefix("app_")
        return (app / "prompt.txt").read_text(encoding="utf-8").replace("{code}", "")
    except OSError:
        return ""


def task_relation(text) -> str | None:
    """The neighbour relation the task text states (TASK_REPLACE / TASK_ADD_REMOVE); None when it states none or
    both."""
    rep, add = bool(TASK_REPLACE.search(text or "")), bool(TASK_ADD_REMOVE.search(text or ""))
    return REPLACE_ONE if rep and not add else ADD_REMOVE if add and not rep else None


def _relation_task_msg(relation, inp) -> str | None:
    want = task_relation(task_text(inp))
    if want is None or relation not in (ADD_REMOVE, REPLACE_ONE) or relation == want:
        return None
    return (f"neighbour_relation is {relation!r}, but the task text states {want!r}: use {want!r} and recompute every "
            f"sensitivity. Under {REPLACE_ONE} a count or histogram has L1 sensitivity 2 (one changed row leaves one "
            f"cell and joins another) and a sum of values in [a, b] has b-a; under {ADD_REMOVE} they are 1 and "
            f"max(|a|, |b|)")


def _model_like(r) -> bool:
    """A model-fit release (MODEL_QUERY on query_type, or objective perturbation): a DP fit returns the model only."""
    return _model_release(r.get("query_type")) or bool(re.search(r"objective perturbation", _text(r.get("mechanism")),
                                                                 re.I))


def _se_msgs(releases, inp) -> list[str]:
    """se_derivable: an output that is a standard error, p-value or confidence interval (name or definition) whose
    covering releases are all model fits with no noise-aware SE method stated (NOISE_AWARE_SE in the release's text)
    and no skeleton named. A noisy statistic (sum, count, mean, ...) is its own sufficient statistic: never flagged."""
    msgs = []
    for o in inp.outputs or []:
        if not (isinstance(o, dict) and SE_OUTPUT.search(f"{_text(o.get('name'))} {_text(o.get('definition'))}")):
            continue
        cover = [r for r in releases if isinstance(r, dict) and _covers(r, o)]
        if not cover or not all(_model_like(r) for r in cover):
            continue  # no release: output_not_covered says so
        if any(_text(r.get("skeleton")) or NOISE_AWARE_SE.search(" ".join(
                _text(v) if isinstance(v, str) else json.dumps(v, default=str)
                for k, v in r.items() if k not in ("name", "outputs"))) for r in cover):
            continue
        names = ", ".join(repr(_text(r.get("name"))) for r in cover)
        msgs.append(tag("se_derivable")
                    + f"output {o.get('name')!r} is a standard error, p-value or confidence interval, but the releases "
                    f"that cover it ({names}) are DP model fits, which release only the fitted model: an SE computed "
                    f"from the raw rows or residuals is not private. Plan a noise-aware method: noisy sufficient "
                    f"statistics (a noisy X'X / moment matrix, then the SE by post-processing), a parametric bootstrap "
                    f"of the release's own noise with the public n, or a retrieved skeleton named in the release's "
                    f"skeleton field")
    return msgs


def check_plan_tagged(plan, inp) -> list[tuple[str, str]]:
    """check_plan's messages with their rule ids (RULE_IDS), in the same order."""
    return [(m.rule, str(m)) for m in check_plan(plan, inp)]


def check_plan(plan, inp) -> list[str]:
    """Messages for the model, one fix each; [] = the plan passes. Never raises. Each message is a Msg (a str) whose
    .rule is its rule id."""
    return check_plan_detail(plan, inp)[0]


def check_plan_detail(plan, inp) -> tuple[list[str], dict]:
    """(check_plan's messages, detail): detail["plan_msgs"] are the messages before the releases (relation, n_public,
    k, facts); detail["releases"][i] = {"msgs", "value", "why"} for plan["releases"][i], value/why = the standard-table
    sensitivity it was compared with (None when the check stopped earlier). Not a dict: ([plan_shape], {})."""
    if not isinstance(plan, dict):
        return [tag("plan_shape")
                + f"the plan must be one JSON object with the keys {', '.join(REQUIRED)} and the others of the "
                f"plan schema, got {type(plan).__name__}"], {}
    ctx, msgs = _Ctx(inp), []
    ctx.plan_msgs, ctx.releases = [], []
    for key in REQUIRED:
        if plan.get(key) in (None, "", [], {}):
            msgs.append(tag("missing_key") + f"the plan has no {key}: add it")
    relation = _norm(plan.get("neighbour_relation")).replace(" ", "-")
    if plan.get("neighbour_relation") not in (None, "") and relation not in (ADD_REMOVE, REPLACE_ONE):
        msgs.append(tag("relation_value")
                    + f"neighbour_relation must be {REPLACE_ONE!r} or {ADD_REMOVE!r}, got {plan.get('neighbour_relation')!r}")
    if (rel_msg := _relation_task_msg(relation, inp)) is not None:
        msgs.append(tag("relation_task") + rel_msg)
    n_public = _fact(plan.get("n_public"), "n_public", ctx, msgs, lambda v: v > 0)
    if n_public is not None and ctx.meta is not None and not any(_num(c) and c == n_public for c in ctx.counts):
        msgs.append(tag("public_value_mismatch")
                    + f"n_public {n_public:g} is not one of the public counts in {META_FILE} "
                    f"({', '.join(str(c) for c in ctx.counts)}): use one of them or set n_public to null")
    plan_k = _fact(plan.get("contributions_per_individual"), "contributions_per_individual", ctx, msgs,
                   lambda v: v >= 1, mode="at_least")
    plan_k = 1 if plan.get("contributions_per_individual") is None else plan_k
    facts = plan.get("public_facts")
    if facts is not None and not isinstance(facts, list):
        msgs.append(tag("plan_shape") + "public_facts must be a list of {what, value, source}")
        facts = []
    for f in facts or []:
        what = f.get("what") if isinstance(f, dict) else f
        src, value = (f.get("source"), f.get("value")) if isinstance(f, dict) else (None, None)
        if BUDGET_FACT.search(_text(what)):  # the budget and its split are the user's input (F9): no source needed,
            if (w := ctx.data_word(src)) is not None:  # but one taken from the data is still flagged (fix round 4, M-b)
                msgs.append(tag("source_data") + f"public fact {what!r}: source is taken from the data ({w!r}): cite "
                            f"{_where(ctx)}")
            continue
        if (p := ctx.source_problem(src, value=value)) is not None:
            msgs.append(tag(_source_rule(p)) + f"public fact {what!r}: source {p}: cite {_where(ctx)}")
        elif _num(value) and (p := ctx.entry_mismatch(src, value, what=_text(str(what)))) is not None:
            msgs.append(tag("public_value_mismatch") + f"public fact {what!r}: {p}: use the public value")

    releases = plan.get("releases")
    if releases not in (None, "", [], {}) and not isinstance(releases, list):
        msgs.append(tag("plan_shape") + "releases must be a list of release objects")
    releases = releases if isinstance(releases, list) else []
    ctx.plan_msgs, ctx.releases, ctx.flagged, spent = list(msgs), [], set(), []
    for i, r in enumerate(releases):  # per release: its messages and the table value it was compared with (Task 9)
        start, ctx.table_value = len(msgs), (None, None)
        spent.append(_check_release(i, r, plan_k, relation, n_public, ctx, msgs))
        ctx.releases.append({"msgs": msgs[start:], "value": ctx.table_value[0], "why": ctx.table_value[1]})
        if len(msgs) > start:
            ctx.flagged.add(i)
    total, total_delta = sum(e for e, _ in spent), sum(d for _, d in spent)
    if ctx.inp.delta > 0 and total_delta > ctx.inp.delta * (1 + 1e-9):
        msgs.append(tag("delta_budget")
                    + f"the release deltas add up to {total_delta:g}, above the budget delta = {ctx.inp.delta:g}: lower "
                    f"them so they sum to at most {ctx.inp.delta:g}")
    if total > ctx.inp.epsilon + TOL:
        msgs.append(tag("over_budget")
                    + f"the release epsilons add up to {total:g}, above the budget epsilon = {ctx.inp.epsilon:g} "
                    f"(basic sequential composition): lower them so they sum to at most {ctx.inp.epsilon:g}")
    comp = plan.get("composition")
    if comp not in (None, "", [], {}):
        if not isinstance(comp, dict):
            msgs.append(tag("plan_shape") + "composition must be an object {rule, total_epsilon}")
        else:
            rule = _text(comp.get("rule"))
            if "parallel" in rule and not re.search(r"\b(no|not|never|without)\b[^.;]{0,40}parallel", rule):
                msgs.append(tag("composition_parallel")
                            + "composition: parallel composition is not accepted here: add up the release epsilons "
                            "(basic sequential composition)")
            t = comp.get("total_epsilon")
            if not _num(t):
                msgs.append(tag("composition_total") + f"composition: total_epsilon must be a number, got {t!r}")
            elif releases and not math.isclose(t, total, rel_tol=1e-6, abs_tol=1e-9):
                msgs.append(tag("composition_total")
                            + f"composition: total_epsilon {t:g} is not the sum of the release epsilons {total:g}: "
                            f"make them agree")
    for o in inp.outputs or []:
        if isinstance(o, dict) and not any(isinstance(r, dict) and _covers(r, o) for r in releases):
            msgs.append(tag("output_not_covered")
                        + f"output {o.get('name')!r} of {OUT_FILE} has no release: add a release named "
                        f"{o.get('name')!r} (or list it in a release's outputs)")
    msgs += _se_msgs(releases, inp)
    msgs += _utility_msgs(plan, releases, ctx)
    return msgs, {"plan_msgs": ctx.plan_msgs, "releases": ctx.releases}


BOUNDED_STAT = re.compile(r"\b(rates?|proportions?|shares?|fractions?|accuracy|accuracies|errors?|rmse|mse|bias|"
                          r"parity|differences?|ratios?|probabilit\w*|percentages?|precision|recall)\b")
SIGNED_STAT = re.compile(r"\b(differences?|parity|bias)\b")  # a difference of two values in [0, 1] lies in [-1, 1]
RESCALE = re.compile(r"scal|normali[sz]|divid|unit norm|sqrt|√")
OBJECTIVE, LOGISTIC = re.compile(r"objective"), re.compile(r"logistic")
INTERCEPT_COLUMN = re.compile(r"\bintercept\b|\bconstant (column|feature|term)\b|\bconst\b|\bbias column\b")
INTERCEPT_RULE = ("Always pass fit_intercept=False. If an intercept is needed, add it as a public constant column "
                  "INSIDE the norm-1 scaling, so that every row's norm, constant included, is at most 1")
OP_FIELDS = ("q", "slack", "epsilon_p", "fallback", "dimension", "noise_ratio")  # dp_tools.objective_perturbation
NEVER_SMALLER = ("Never lower a sensitivity below its standard value or let the epsilons add up to more than the "
                 "budget")


def _label(r) -> str:
    return repr(r.get("name") if _text(r.get("name")) else r.get("query_type"))


def _final_stat_range(r) -> float | None:
    """R3: the public range of a release that is a bounded final statistic (a mean, or a rate, accuracy, error, bias,
    difference, ...) released directly; None for counts, sums, histograms, quantiles and models (their noise is
    judged elsewhere). The range is the release's bounds when it has one pair, else 1 (2 for a difference)."""
    q = _standard_type(r.get("query_type"))
    if _model_release(r.get("query_type")) or q in ("count", "histogram", "sum", "quantile"):
        return None
    words = f"{_norm(r.get('query_type'))} {_norm(r.get('name'))}"
    if q != "mean" and not BOUNDED_STAT.search(words):
        return None
    pairs = list(r["bounds"].values()) if isinstance(r.get("bounds"), dict) else [r.get("bounds")]
    p = _pair(pairs[0]) if len(pairs) == 1 else None
    return p[1] - p[0] if p and p[1] > p[0] else 2.0 if SIGNED_STAT.search(words) else 1.0


def _objective_release(r) -> bool:
    q, mech = _norm(r.get("query_type")), _norm(r.get("mechanism"))
    return bool(OBJECTIVE.search(mech)) or (_model_release(r.get("query_type")) and bool(LOGISTIC.search(q))
                                   and framework_of(r.get("framework"))[0] == "diffprivlib")


def _model_features(r, ctx) -> tuple[float | None, float | None]:
    """(encoded features d, a public lower bound of the max row norm of X): d is the plan's n_features, else a lower
    bound (one per target column, minus one for the label); the norm counts each bounded or public-range column at
    its largest |value| and each categorical at 1 (one-hot or a code >= 1), and drops the largest term (the label may
    be among the target columns). None without target columns."""
    cols = [c for c in r.get("target_columns") or [] if isinstance(c, str)]
    per = r.get("bounds") if isinstance(r.get("bounds"), dict) else {}
    terms = []
    for c in cols:
        p = _pair(per.get(c)) or (_pair(r.get("bounds")) if not per else None)
        if p is None and isinstance(ctx.columns.get(c), dict):
            lit = public_domain(ctx.meta, c)
            vals = ast.literal_eval(lit) if lit else []
            p = (0.0, 1.0) if not _numeric(ctx, c) and len(vals) >= 2 else _pair(vals) if _numeric(ctx, c) else None
        if p is not None:
            terms.append(max(abs(p[0]), abs(p[1])) ** 2)
    d = r.get("n_features")
    d = d if _num(d) and d >= 1 else (len(cols) - 1 if len(cols) >= 2 else None)
    norm = math.sqrt(sum(terms) - max(terms)) if len(terms) >= 2 else None
    return d, norm


def _model_msgs(i, r, plan, ctx) -> list[str]:
    """R1 utility_model (diffprivlib's objective-perturbation accounting from the plan's C, fit_intercept, data_norm,
    n_features, n_train) and R2 utility_clip (data_norm below the public max row norm, no rescaling step)."""
    msgs, label = [], _label(r)
    fi = r.get("fit_intercept")
    fi = True if fi is None else fi is True or _text(str(fi)) == "true"  # diffprivlib's default
    C = r.get("C") if _num(r.get("C")) else 1.0  # diffprivlib's default
    dn = r.get("data_norm")
    d, norm = _model_features(r, ctx)
    steps = r.get("preprocessing") if isinstance(r.get("preprocessing"), list) else []
    rescaled = any(isinstance(s, dict) and (s.get("scaled_from") or RESCALE.search(_text(f"{s.get('step')} "
                                                                                          f"{s.get('replaced_by')}")))
                   for s in steps)
    if _num(dn) and norm is not None and dn < norm - TOL and not rescaled:
        msgs.append(tag("utility_clip")
                    + f"release {label}: utility: data_norm {dn:g} is below the public maximum row norm (at least "
                    f"{norm:.3g} from the public ranges and domains of its features), and no step rescales the rows, "
                    f"so the framework clips them silently and the model loses signal. Rescale every feature with its "
                    f"public range so the largest row norm is exactly data_norm (for example divide by the square "
                    f"root of the number of columns), or set data_norm to the public maximum row norm")
    n = r.get("n_train") if isinstance(r.get("n_train"), dict) else None
    n = _public_n({"n_public": n} if n else r, plan, ctx.inp)
    op = objective_perturbation(r.get("epsilon"), C, dn, fi, d, n)
    # unpacked by a key list: the estimate's fields are no plan fields (the template field test reads subscripts)
    q, slack, eps_p, fallback, dim, ratio = (op[k] for k in OP_FIELDS)
    # the fallback alone is harmless with many rows per feature (measured: such G scripts exist), so only the ratio flags
    if ratio is not None and ratio > MODEL_NOISE_RATIO:
        why = (f"its noise ratio 2 d / (n_train epsilon_p) = {ratio:.3g} (d = {dim:g}, n_train = {n:g}) is above "
               f"{MODEL_NOISE_RATIO:g}: "
               + (f"the slack 2 ln(1 + 0.25 q C) = {slack:.3g} (q = {q:.3g}, C = {C:g}) is at least its epsilon "
                  f"{r['epsilon']:g}, so diffprivlib falls back to epsilon / 2 = {eps_p:.3g} plus extra ridge"
                  if fallback else f"epsilon_p = {eps_p:.3g} is what is left after the slack {slack:.3g}"))
        msgs.append(tag("utility_model")
                    + f"release {label}: utility: {why}; the objective-perturbation noise may swamp the model. Scale "
                    f"the features with their public ranges so the largest row norm is exactly 1 (q = 1). "
                    f"{INTERCEPT_RULE}. Choose C so the slack stays well below the model's epsilon (state C, "
                    f"fit_intercept, data_norm, n_features and n_train in the release), and give the model release "
                    f"enough epsilon. " + NEVER_SMALLER)
    # fix round 1, I3: with fit_intercept true diffprivlib uses q = sqrt(data_norm^2 + 1) (sqrt(2) at data_norm 1),
    # the regime where its slack under-charges (q, not q^2; IBM diffprivlib issue #104)
    # fix round 2: any effective q above 1 is that regime, so flag fit_intercept true at every data_norm, and
    # data_norm above 1 without an intercept (seen in arm D: fit_intercept true with data_norm 2 and 5, unflagged)
    # ponytail: a release that leaves fit_intercept out keeps the fix-round-1 trigger (data_norm 1 or a constant
    # column); flagging every omission would also fire on all older fixtures. Tighten if generated plans omit it.
    stated = r.get("fit_intercept") is not None
    const = any(isinstance(s, dict) and INTERCEPT_COLUMN.search(_text(f"{s.get('step')} {s.get('replaced_by')}"))
                for s in steps) or any(INTERCEPT_COLUMN.search(_norm(c)) for c in r.get("target_columns") or []
                                       if isinstance(c, str))
    if (fi and (stated or dn == 1 or const)) or (_num(dn) and dn > 1 + TOL):
        q = (f"q = sqrt(data_norm^2 + 1) = {(dn * dn + 1) ** 0.5:.3g}" if fi and _num(dn) else
             "q = sqrt(data_norm^2 + 1)" if fi else f"q = data_norm = {dn:g}")
        msgs.append(tag("utility_model")
                    + f"release {label}: " + ("fit_intercept is true (it is diffprivlib's default when left out), so "
                                              if fi else "")
                    + f"diffprivlib uses {q}, above 1, where its slack term is charged for q rather than q^2, so the "
                    f"epsilon really spent can exceed the plan's. Scale the rows so the largest norm is exactly 1. "
                    f"{INTERCEPT_RULE}. Set fit_intercept to false and data_norm to 1 in the release")
    return msgs


def _utility_msgs(plan, releases, ctx) -> list[str]:
    """Utility advice from public facts only (it never changes a sensitivity, a bound or the budget; a release with a
    privacy message is fixed first): utility_model and utility_clip for an objective-perturbation model (R1, R2), and
    utility_noise for noise above FINAL_STAT_NOISE of the public range of a bounded final statistic released
    directly (R3). Measured 2026-12-01 against the median-20 grades (drafts/workflow_benefit/utility_diagnosis.md)."""
    msgs = []
    for i, r in enumerate(releases):
        if not isinstance(r, dict) or i in ctx.flagged or _true_value(r):
            continue
        if _objective_release(r):
            msgs += _model_msgs(i, r, plan, ctx)
            continue
        rng, sens, eps = _final_stat_range(r), r.get("sensitivity"), r.get("epsilon")
        if rng is None or not (_num(sens) and _num(eps) and eps > 0):
            continue
        b = sens / eps
        if b > FINAL_STAT_NOISE * rng:
            msgs.append(tag("utility_noise")
                        + f"release {_label(r)}: utility: noise scale sensitivity / epsilon = {b:.3g} is "
                        f"{b / rng:.0%} of the public range {rng:g} of this final statistic, so the noise may swamp "
                        f"it. Release the underlying counts or sums instead (sensitivity 1 for a count; for a sum, "
                        f"its standard sensitivity from the public range (standard_sensitivity); both small against "
                        f"a total over many rows) and compute this value from them by "
                        f"post-processing; give fewer releases a larger share of the budget; and spend epsilon by "
                        f"need. " + NEVER_SMALLER)
    return msgs


# ---- code_vs_plan (Task 8): static checks of the generated code against its plan; the code is never run --------
CLAMP_NAMES = {"clip", "clip_", "clamp", "clamp_", "make_clamp", "then_clamp"}
CLAMP_KWARGS = {"bounds", "bounds_X", "bounds_x", "bounds_y", "range"}  # diffprivlib, OpenDP domains, histogram range
NOISY_NAME = re.compile(r"nois|^dp_|_dp$|^dp$|laplace|gauss|priv", re.I)
STAT_CALLS = {"min", "max", "quantile", "percentile", "nanmin", "nanmax", "nanpercentile", "nanquantile", "amin", "amax",
              "ptp", "describe"}
OPENDP_MECH = re.compile(r"laplace|gaussian|geometric|noisy_max|noise|quantile|randomized_response|exponential|"
                         r"threshold|compositor|\balp|report|private")
LAPLACE_LIKE = re.compile(r"^(make|then)_(base_)?(laplace|gaussian|geometric|discrete_laplace|discrete_gaussian)"
                          r"(_mechanism)?$")
TRANSFORM = re.compile(r"^(make|then)_")
VECTOR_DOMAIN = {"vector_domain"}
ALL_COLUMNS = "*"  # a release's [low, high] bounds pair, for all its target columns
FRAMEWORK_NAMES = {"opendp": "OpenDP", "diffprivlib": "diffprivlib"}
OWN_NOISE = {"laplace", "normal", "gumbel", "standard_normal", "exponential", "gauss", "normalvariate"}
GENERATORS = {"default_rng", "Generator", "RandomState"}  # numpy.random objects that draw noise
SCIPY_NOISE = re.compile(r"scipy\.stats\.(laplace|norm|gumbel_r|gumbel_l)$")
NOT_IN_016 = {"make_base_laplace", "make_laplace_mechanism", "make_base_gaussian", "then_base_laplace",
              "then_base_gaussian", "make_base_geometric"}  # absent from OpenDP 0.16 (checked in the pinned venv)


class _Code:
    """What code_vs_plan reads from a script: import aliases, assignments, numeric constants and clamp calls.
    ponytail: one namespace for the whole script (no scopes); a reused name can only hide a clamp, not invent one."""

    def __init__(self, tree):
        self.tree, self.aliases = tree, _aliases(tree)
        self.star = next((v[:-2] for v in self.aliases.values() if v.endswith(".*")), "")
        self.funcs = {n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))}
        self.params, self.returns = {}, {}  # function name -> its parameter names in order / its returned values
        for n in ast.walk(tree):
            if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.params.setdefault(n.name, [a.arg for a in [*n.args.posonlyargs, *n.args.args,
                                                                 *n.args.kwonlyargs]])
                self.returns.setdefault(n.name, []).extend(
                    x.value for x in ast.walk(n) if isinstance(x, ast.Return) and x.value is not None)
        self.assigns = {}
        for n in ast.walk(tree):
            if isinstance(n, ast.Assign):
                for t in n.targets:
                    if isinstance(t, ast.Name):
                        self.assigns.setdefault(t.id, []).append(n.value)
                    elif isinstance(t, (ast.Tuple, ast.List)) and isinstance(n.value, (ast.Tuple, ast.List)) \
                            and len(t.elts) == len(n.value.elts):  # LO, HI = 1, 99
                        for a, b in zip(t.elts, n.value.elts):
                            if isinstance(a, ast.Name):
                                self.assigns.setdefault(a.id, []).append(b)
        self.numbers = set()
        for n in ast.walk(tree):
            v = self.number(n, follow=False)
            if v is not None:
                self.numbers.add(v)
        self.calls = [n for n in ast.walk(tree) if isinstance(n, ast.Call)]
        self.clamps = []  # (line, (lo, hi) or None, [bound expressions], the clamped value or None)
        for c in self.calls:
            name = self.name(c)
            if name in CLAMP_NAMES:
                q, value = self.qual(c), None
                if name in ("clip", "clamp") and q.startswith(("numpy.", "torch.")):  # np.clip(x, a, b)
                    args, value = c.args[1:3], (c.args[0] if c.args else None)
                elif name in ("make_clamp", "then_clamp"):
                    args = [k.value for k in c.keywords if k.arg == "bounds"] or c.args[-1:]
                else:  # x.clip(a, b)
                    args, value = c.args[:2], getattr(c.func, "value", None)
                args = args + [k.value for k in c.keywords if k.arg in ("a_min", "a_max", "lower", "upper", "min",
                                                                         "max")]
                self.clamps.append((c.lineno, self.pair(args), args, value))
            for k in c.keywords:
                if k.arg in CLAMP_KWARGS and name != "LogisticRegression":  # diffprivlib's LR ignores bounds= (minor 7)
                    self.clamps.append((c.lineno, self.pair([k.value]), [k.value], None))
                elif k.arg == "data_norm":  # diffprivlib clips each row to data_norm
                    self.clamps.append((c.lineno, None, [], None))
        # a clamp whose bounds are variables here (a loop over a bounds dict, a function argument): what it clamps to
        # is unknown, so the scaled_from check cannot tell (precision first). A computed bound (1 - 1e-7) or a
        # one-sided clip (min=0) is not such a clamp (fix round 1, minor 7)
        self.dynamic = any(p is None and not self.noisy(value) and args and all(
            isinstance(a, (ast.Name, ast.Subscript, ast.Attribute)) and self.number(a) is None for a in args)
            for _, p, args, value in self.clamps)

    def mentions(self, e, col: str) -> bool:
        """e (followed through names) reads the column: a "col" string, an attribute .col or a variable named col."""
        return e is not None and any(
            isinstance(x, ast.Constant) and x.value == col or isinstance(x, ast.Attribute) and x.attr == col
            or isinstance(x, ast.Name) and x.id == col for x in self.walk(e))

    def is_stat(self, x) -> bool:
        """A statistic of the data: .min()/np.max()/quantile/..., or builtin min(x)/max(x) of one iterable."""
        if not isinstance(x, ast.Call):
            return False
        if isinstance(x.func, ast.Attribute):
            return self.name(x) in STAT_CALLS
        return self.name(x) in ("min", "max") and len(x.args) == 1 and not x.keywords and not isinstance(
            x.args[0], (ast.Constant, ast.Tuple, ast.List, ast.Starred))

    def noisy(self, e) -> bool:
        """e is (or reads) a DP output: a clamp of it is post-processing, not a bound on the data."""
        return e is not None and any(
            isinstance(x, ast.Name) and NOISY_NAME.search(x.id) or isinstance(x, ast.Call) and
            (self.name(x) in NOISE_ATTRS or self.qual(x).startswith(("diffprivlib.", "opendp.")))
            for x in self.walk(e))

    def name(self, c) -> str:
        return c.func.attr if isinstance(c.func, ast.Attribute) else c.func.id if isinstance(c.func, ast.Name) else ""

    def qual(self, c) -> str:
        """The dotted name of a call with import aliases resolved; under `from opendp.prelude import *` (or another
        star import) a name that is no alias, import or local function is read as that module's (minor 7)."""
        q = _qual(c.func, self.aliases) or ""
        root = q.split(".")[0]
        if q and self.star and root not in self.aliases and root not in self.funcs and root not in dir(builtins):
            return f"{self.star}.{q}"
        return q

    def number(self, e, follow=True, seen=None):
        """The number an expression is: a literal, -literal, a name assigned one number, NAME[i] of a literal tuple."""
        if isinstance(e, ast.Constant) and _num(e.value):
            return float(e.value)
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub) and isinstance(e.operand, ast.Constant) \
                and _num(e.operand.value):
            return -float(e.operand.value)
        if not follow:
            return None
        seen = seen or set()
        if isinstance(e, ast.Name) and e.id in self.assigns and e.id not in seen:
            vals = {self.number(v, True, seen | {e.id}) for v in self.assigns[e.id]}
            return vals.pop() if len(vals) == 1 else None
        if isinstance(e, ast.Subscript) and isinstance(e.slice, ast.Constant) and isinstance(e.slice.value, int):
            seq = e.value
            if isinstance(seq, ast.Name) and len(self.assigns.get(seq.id, [])) == 1:
                seq = self.assigns[seq.id][0]
            if isinstance(seq, (ast.Tuple, ast.List)) and -len(seq.elts) <= e.slice.value < len(seq.elts):
                return self.number(seq.elts[e.slice.value], True, seen)
        return None

    def pair(self, args):
        if len(args) == 1:  # bounds=(a, b) or a name for it
            e = args[0]
            if isinstance(e, ast.Name) and len(self.assigns.get(e.id, [])) == 1:
                e = self.assigns[e.id][0]
            args = e.elts if isinstance(e, (ast.Tuple, ast.List)) else []
        if len(args) != 2:
            return None
        lo, hi = (self.number(a) for a in args)
        return None if lo is None or hi is None else (lo, hi)

    def walk(self, e):
        """The nodes of e and of the assignments of the names it reads (followed once each; iterative)."""
        seen, todo = set(), [e]
        while todo:
            for x in ast.walk(todo.pop()):
                yield x
                if isinstance(x, ast.Name) and x.id in self.assigns and x.id not in seen:
                    seen.add(x.id)
                    todo.extend(self.assigns[x.id])

    def opendp_mech(self, e) -> bool:
        """e (followed through names) builds an OpenDP measurement or a Context."""
        return any(isinstance(x, ast.Call) and self.qual(x).startswith("opendp")
                   and OPENDP_MECH.search(self.qual(x).rsplit(".", 1)[-1]) for x in self.walk(e))

    def opendp_used(self) -> bool:
        """An OpenDP measurement is invoked: m(data), m.map(d_in), a Context query's .release(), or a measurement
        built and called in one expression (fix round 1, I1: building one is not using it)."""
        for c in self.calls:
            f = c.func
            if isinstance(f, ast.Attribute):
                if f.attr in ("map", "release", "invoke") and self.opendp_mech(f.value):
                    return True
            elif not (isinstance(f, ast.Name) and f.id in self.funcs) and self.opendp_mech(f):
                return True
        return False

    def diffprivlib_used(self) -> bool:
        """A diffprivlib mechanism adds noise (.randomise) or a diffprivlib model or tool is called (I1)."""
        return any(self.name(c) == "randomise" or self.qual(c).startswith(("diffprivlib.models", "diffprivlib.tools"))
                   for c in self.calls)

    def passed(self, e) -> list:
        """The arguments that call sites pass for the function parameters e reads (by position or keyword).
        ponytail: matched by function name only; a method call shifts past a first `self`/`cls` parameter."""
        names = {x.id for x in ast.walk(e) if isinstance(x, ast.Name)}
        out = []
        for c in self.calls:
            params = self.params.get(self.name(c), [])
            if isinstance(c.func, ast.Attribute) and params[:1] in (["self"], ["cls"]):
                params = params[1:]
            out += [a for p, a in zip(params, c.args) if p in names]
            out += [k.value for k in c.keywords if k.arg in names and k.arg in params]
        return out

    def gen_reaches(self, e) -> bool:
        """A NumPy Generator / RandomState reaches e: through e's assignments or as an argument passed for a
        parameter e reads (a parameter named ctx is not the global OpenDP Context of the same name)."""
        return any(isinstance(x, ast.Call) and self.qual(x).startswith("numpy.random.") and self.name(x) in GENERATORS
                   for r in (e, *self.passed(e)) for x in self.walk(r))

    def polars_root(self, e, seen=None) -> bool:
        """e is a polars expression: its chain starts at pl / polars or a name imported from polars (pl.col(...)),
        followed through assignments (e = pl.col(..); E = {'a': pl.col('a')}) and a local function's returns."""
        seen = set() if seen is None else seen
        if isinstance(e, (ast.Dict, ast.List, ast.Tuple)):
            return any(self.polars_root(x, seen) for x in [*getattr(e, "values", []), *getattr(e, "elts", [])])
        while isinstance(e, (ast.Attribute, ast.Call, ast.Subscript)):
            e = e.func if isinstance(e, ast.Call) else e.value
        if not isinstance(e, ast.Name):
            return False
        q = self.aliases.get(e.id, e.id)
        if q in ("pl", "polars") or q.startswith("polars."):
            return True
        if e.id in seen:
            return False
        seen.add(e.id)
        values = [*self.assigns.get(e.id, []), *self.returns.get(e.id, [])]
        return any(self.polars_root(v, seen) for v in values)

    def own_noise(self) -> list[str]:
        """Noise drawn outside the DP frameworks: NumPy, random or SciPy Laplace / normal / Gumbel draws."""
        out = []
        for c in self.calls:
            q, name = self.qual(c), self.name(c)
            recv = c.func.value if isinstance(c.func, ast.Attribute) else None
            # fix round 2: a NumPy Generator / RandomState draw (rng = np.random.default_rng(); rng.laplace(...)),
            # and .rvs on a SciPy distribution, module-level (stats.laplace.rvs) or frozen (stats.laplace(0, 1).rvs)
            generator = name in OWN_NOISE and recv is not None and self.gen_reaches(recv)
            scipy = name == "rvs" and recv is not None and any(  # fix round 3: also `from scipy.stats import laplace`
                isinstance(x, (ast.Attribute, ast.Call, ast.Name)) and SCIPY_NOISE.match(
                    _qual(x.func if isinstance(x, ast.Call) else x, self.aliases) or "") for x in self.walk(recv))
            # fix round 3: .laplace( / .gumbel( on any receiver (a generator passed in or kept on self), except
            # OpenDP's own: a Context query or the polars .dp namespace. Not .normal (too common elsewhere)
            # Task 9 (c): .dp only on a polars expression; a Context only when no NumPy generator reaches it
            by_name = name in ("laplace", "gumbel") and recv is not None and not (
                (self.opendp_mech(recv) or any(self.opendp_mech(a) for a in self.passed(recv)))  # a query passed in
                and not self.gen_reaches(recv)) and not any(
                isinstance(x, ast.Attribute) and x.attr == "dp" and self.polars_root(x.value) for x in ast.walk(recv))
            # scipy: only a draw (.rvs); norm.sf / cdf / ppf are p-values and quantiles, not noise (measured on t7)
            if q.startswith(("numpy.", "random.")) and name in OWN_NOISE or generator or scipy or by_name:
                out.append(f"{ast.unparse(c.func)} (line {c.lineno})")
        return out

    def calls_in(self, e) -> set:
        return {self.name(x) for x in self.walk(e) if isinstance(x, ast.Call)}

    def has(self, x) -> bool:
        """x is a constant of the code, up to sign ("2 * v - 1.0" scales to [-1, 1] with no literal -1)."""
        return any(abs(abs(x) - abs(v)) <= 1e-9 * max(1.0, abs(x)) for v in self.numbers)


def _plan_pairs(r) -> tuple[dict, dict]:
    """({column or '*': bounds pair}, {column: [scaled_from raw pairs]}) of a release."""
    b = r.get("bounds")
    per = {ALL_COLUMNS: _pair(b)} if _pair(b) else {str(c): _pair(v) for c, v in b.items() if _pair(v)} \
        if isinstance(b, dict) else {}
    scaled, _ = _scaled_from(r.get("preprocessing"), "", [])
    return per, scaled


def _clamped_release(r) -> bool:
    """A release whose mechanism needs its values clamped to the plan's bounds: a sum, mean or quantile."""
    q = r.get("query_type")
    return not _model_release(q) and _standard_type(q) in ("sum", "mean", "quantile")


def _fmt(p) -> str:
    return f"[{p[0]:g}, {p[1]:g}]"


def code_vs_plan(code: str, plan) -> list[str]:
    """Messages (Msg, with rule ids in CODE_RULE_IDS) where the code does not carry out its checked plan. Static only:
    the code is never run. Never raises; a plan that is not a dict or code that does not parse gives no messages.
    - code_framework: a release planned on OpenDP (diffprivlib) needs an OpenDP mechanism (a diffprivlib call).
    - code_bounds: every number of a release's bounds and scaled_from pairs is a constant in the code; a clamp with
      one endpoint of a plan pair and another number the plan never names is wider or narrower than the plan.
    - code_clamp: the plan has bounds but the code clamps nothing (clip, clamp, make_clamp, bounds=, data_norm=).
    - code_data_bounds: a clamp's bound is a statistic of the data (min, max, quantile, ...).
    - code_scaled_from: a scaled_from column is clamped neither to its raw range nor, scaled, to the release bounds.
    - code_metric_misuse: OpenDP Laplace/Gaussian on a vector_domain with a dataset metric (symmetric distance) and no
      sum or count transformation: the plan's sensitivity never reaches the mechanism.
    - code_model_args (privacy): a diffprivlib LogisticRegression without the data_norm the plan states.
    - utility_model_args (utility, in UTILITY_RULE_IDS): another C / fit_intercept than the plan states (a missing
      keyword is diffprivlib's default).
    Fix round 1, I3: any exception (an odd plan, a deep assignment chain) gives [] instead of aborting repair."""
    try:
        return _code_vs_plan(code, plan)
    except Exception:  # never abort select_jobs / repair_grid over one script (RecursionError included)
        return []


def _code_vs_plan(code: str, plan) -> list[str]:
    if not isinstance(plan, dict) or not isinstance(plan.get("releases"), list):
        return []
    try:
        tree = ast.parse(code)
    except (SyntaxError, ValueError):
        return []
    cd, msgs = _Code(tree), []
    releases = [r for r in plan["releases"] if isinstance(r, dict) and not _true_value(r)]
    label = lambda r: repr(r.get("name") if _text(r.get("name")) else "?")
    # (a) framework: used = a mechanism invoked, not a constructor or an accountant (fix round 1, I1)
    called = {"opendp": cd.opendp_used(), "diffprivlib": cd.diffprivlib_used()}
    for fw, shown in FRAMEWORK_NAMES.items():
        names = [label(r) for r in releases if framework_of(r.get("framework"))[0] == fw]
        if names and not called[fw]:
            what = ("an OpenDP mechanism (no measurement is invoked)" if fw == "opendp" else
                    "diffprivlib (no .randomise, model or tool call)")
            msgs.append(tag("code_framework") + f"the plan puts release{'s' if len(names) > 1 else ''} "
                        f"{', '.join(names)} on {shown}, but the code never calls {what}: make "
                        f"{'these releases' if len(names) > 1 else 'this release'} with {shown} as the plan says")
    own = cd.own_noise()
    if releases and own and not any(framework_of(r.get("framework"))[0] == "numpy" for r in releases):
        msgs.append(tag("code_framework") + f"the code draws its own noise ({', '.join(own[:3])}), but the plan puts "
                    f"no release on NumPy: add every release's noise with the mechanism of the framework the plan "
                    f"names for it")
    # (b) bounds and (c) scaled_from
    plan_nums = {float(v) for r in releases for p in [*_plan_pairs(r)[0].values(),
                                                      *(x for ps in _plan_pairs(r)[1].values() for x in ps)] for v in p}
    for key in ("n_public", "contributions_per_individual"):
        if isinstance(plan.get(key), dict) and _num(plan[key].get("value")):
            plan_nums.add(float(plan[key]["value"]))
    for f in plan.get("public_facts") if isinstance(plan.get("public_facts"), list) else []:
        if isinstance(f, dict):
            plan_nums |= {t for t in _value_tokens(f.get("value")) if isinstance(t, float)}
    all_pairs, any_bounds = set(), False
    for r in releases:
        per, scaled = _plan_pairs(r)
        all_pairs |= set(per.values()) | {x for ps in scaled.values() for x in ps}
        # only a sum, mean or quantile clamps its values to its bounds; a count's or histogram's bounds bound the
        # count, a model's go through scaled_from / data_norm, and a 0/1 pair holds by construction (measured on
        # the t7 workflow scripts: every message on those was a false alarm)
        clamped = per if _clamped_release(r) else {}
        any_bounds = any_bounds or bool(scaled) or any(p not in UNIT for p in clamped.values())
        missing = {}  # one message per release: {(column, pair): [missing numbers]}
        for col, p in [*clamped.items(), *((c, x) for c, ps in scaled.items() for x in ps)]:
            if xs := [x for x in p if not cd.has(x)]:
                missing[col, p] = xs
        if missing:
            what = "; ".join(f"{'its bounds' if c == ALL_COLUMNS else repr(c)} {_fmt(p)} (no "
                             f"{', '.join(f'{x:g}' for x in xs)})" for (c, p), xs in missing.items())
            msgs.append(tag("code_bounds") + f"release {label(r)}: the code has no constant for these plan bounds: "
                        f"{what}: clamp to the plan's bounds (as a literal or a named constant)")
        unclamped = []
        for col, raws in scaled.items():
            scaled_to = ({per.get(col) or per.get(ALL_COLUMNS)} - {None}) | (UNIT if not per else set())
            # a raw-range clamp counts anywhere; a scaled-range clamp only on this column (minor 7)
            if not any(p in raws or p in scaled_to and cd.mentions(value, col) for _, p, _, value in cd.clamps):
                unclamped.append((col, raws[0]))
        dpl_rows = framework_of(r.get("framework"))[0] == "diffprivlib" and any(
            k.arg == "data_norm" for c in cd.calls for k in c.keywords)  # diffprivlib clips rows to data_norm
        if unclamped and cd.clamps and not cd.dynamic and not dpl_rows:  # no clamp at all: code_clamp says it
            cols = ", ".join(f"{c!r} {_fmt(p)}" for c, p in unclamped)
            msgs.append(tag("code_scaled_from") + f"release {label(r)}: the plan scales {cols} from these public "
                        f"ranges, but the code clamps neither the raw values to them nor the scaled values to the "
                        f"release bounds: clamp each raw value to its range, then scale it; otherwise the scaling "
                        f"is only a claim and the noise is too small")
    if any_bounds and not cd.clamps:
        msgs.append(tag("code_clamp") + "the plan bounds its releases, but the code clamps nothing: clamp each value "
                    "to the plan's bounds (np.clip, make_clamp, or the framework's bounds argument) before the "
                    "mechanism")
    for line, p, args, value in cd.clamps:
        stats = sorted({cd.name(x) for a in args for x in cd.walk(a) if cd.is_stat(x)})
        if stats:
            msgs.append(tag("code_data_bounds") + f"line {line}: the clamp bounds are computed from the data "
                        f"({', '.join(stats)}): use the plan's public bounds instead")
        elif p is not None and p not in all_pairs and not cd.noisy(value):  # a clamp of a DP output: post-processing
            near = [q for q in sorted(all_pairs) if (p[0] == q[0]) != (p[1] == q[1])]
            other = p[1] if near and p[0] == near[0][0] else p[0]
            if near and other not in plan_nums:
                msgs.append(tag("code_bounds") + f"line {line}: the code clamps to {_fmt(p)}, but the plan's bounds "
                            f"are {_fmt(near[0])}: use the plan's bounds")
    # (d) OpenDP Laplace/Gaussian on a dataset metric
    parents = {id(ch): n for n in ast.walk(tree) for ch in ast.iter_child_nodes(n)}
    for c in cd.calls:
        name = cd.name(c)
        if not LAPLACE_LIKE.match(name):
            continue
        if name.startswith("make_"):
            names = set().union(*(cd.calls_in(a) for a in [*c.args, *(k.value for k in c.keywords)])) if (
                c.args or c.keywords) else set()
        else:
            up = parents.get(id(c))
            if not (isinstance(up, ast.BinOp) and isinstance(up.op, ast.RShift) and up.right is c):
                continue
            names = cd.calls_in(up.left)
        if names & VECTOR_DOMAIN and names & DATASET_METRICS and not any(
                TRANSFORM.match(n) and not LAPLACE_LIKE.match(n) for n in names):
            gone = f" ({name} does not exist in OpenDP 0.16)" if name in NOT_IN_016 else ""
            msgs.append(tag("code_metric_misuse") + f"line {c.lineno}: {name}{gone} is applied to a vector_domain "
                        f"with {sorted(names & DATASET_METRICS)[0]}. In OpenDP 0.16, make_laplace(input_domain, "
                        f"input_metric, scale) takes only atom_domain + absolute_distance or vector_domain + "
                        f"l1_distance: make the counts or sums first with a transformation on the dataset domain and "
                        f"metric (make_count, make_sum, count_by_categories, ...) and chain it into the noise, or "
                        f"release a vector of precomputed values on vector_domain + l1_distance with d_in = the "
                        f"plan's sensitivity")
    return msgs + _code_model_args(cd, releases)


MODEL_KWARGS = ("data_norm", "C", "fit_intercept", "epsilon")
FOLD_FUNCS = {"sqrt": math.sqrt, "expm1": math.expm1, "log1p": math.log1p, "log": math.log, "exp": math.exp}
FOLD_OPS = {ast.Add: lambda a, b: a + b, ast.Sub: lambda a, b: a - b, ast.Mult: lambda a, b: a * b,
            ast.Div: lambda a, b: a / b, ast.Pow: lambda a, b: a ** b}


def _fold(cd, e, depth=0):
    """A numeric expression folded statically (never run): literals and names as _Code.number reads them, + - * / **,
    and sqrt / expm1 / log1p / log / exp of np or math; None for anything else."""
    if depth > 20:
        return None
    if (x := cd.number(e, follow=False)) is not None:
        return x
    try:
        if isinstance(e, ast.Name) and cd.assigns.get(e.id):  # every assignment folds to the same number
            vals = {_fold(cd, v, depth + 1) for v in cd.assigns[e.id]}
            return vals.pop() if len(vals) == 1 else None
        if isinstance(e, ast.Call) and cd.name(e) in ("min", "max") and len(e.args) >= 2 and not e.keywords:
            vals = [_fold(cd, a, depth + 1) for a in e.args]
            return None if None in vals else float((min if cd.name(e) == "min" else max)(vals))
        if isinstance(e, ast.BinOp) and type(e.op) in FOLD_OPS:
            a, b = _fold(cd, e.left, depth + 1), _fold(cd, e.right, depth + 1)
            return None if a is None or b is None else float(FOLD_OPS[type(e.op)](a, b))
        if isinstance(e, ast.UnaryOp) and isinstance(e.op, ast.USub):
            a = _fold(cd, e.operand, depth + 1)
            return None if a is None else -a
        if isinstance(e, ast.Call) and len(e.args) == 1 and not e.keywords and cd.name(e) in FOLD_FUNCS:
            a = _fold(cd, e.args[0], depth + 1)
            return None if a is None else float(FOLD_FUNCS[cd.name(e)](a))
    except (ArithmeticError, ValueError, TypeError):
        return None
    return cd.number(e)


def model_calls(cd) -> list[tuple]:
    """Each diffprivlib LogisticRegression call as (line, {keyword: value}) for MODEL_KWARGS: a number (or bool) where
    the code gives one literally (or through one assigned name), "missing" where the keyword is absent, None where it
    is an expression."""
    out = []
    for c in cd.calls:
        q = cd.qual(c)  # import aliases resolved: "DPLogisticRegression" is diffprivlib.models.LogisticRegression
        if not q.startswith("diffprivlib") or q.rsplit(".", 1)[-1] != "LogisticRegression":
            continue
        kw, row = {k.arg: k.value for k in c.keywords if k.arg}, {}
        for k in MODEL_KWARGS:
            e = kw.get(k)
            row[k] = "missing" if e is None else e.value if isinstance(e, ast.Constant) and isinstance(
                e.value, bool) else _fold(cd, e)
        out.append((c.lineno, row))
    return out


def _code_model_args(cd, releases) -> list[str]:
    """code_model_args (privacy): a diffprivlib LogisticRegression must pass data_norm (without it diffprivlib
    computes the norm from the data and warns of a privacy leak). utility_model_args (fix round 1, I1): it must pass
    the C and fit_intercept the plan states (a missing keyword takes diffprivlib's default, C = 1.0 and
    fit_intercept = True)."""
    plan_rel = next((r for r in releases if _objective_release(r)), None)
    msgs = []
    for line, row in model_calls(cd):
        dn, args = MODEL_KWARGS[0], dict(zip(MODEL_KWARGS[1:3], (1.0, True)))  # diffprivlib's defaults
        if plan_rel is None:
            continue
        if row[dn] == "missing" and plan_rel.get(dn) is not None:  # no planned data_norm: code_clamp covers it
            msgs.append(tag("code_model_args") + f"line {line}: LogisticRegression has no data_norm: pass the "
                        f"plan's data_norm (without it diffprivlib measures the row norm from the data)")
        for k, default in args.items():
            want, got = plan_rel.get(k), row[k]
            got = default if got == "missing" else got
            if want is not None and got is not None and (want != got if isinstance(want, bool) or not _num(want)
                                                         else not math.isclose(float(want), float(got))):
                msgs.append(tag("utility_model_args") + f"line {line}: LogisticRegression uses {k} = {got!r}, "
                            f"but the plan says {k} = {want!r}: pass the plan's value")
    return msgs
