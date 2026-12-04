"""The app-agnostic DP workflow (design spec 6.2-6.3): master templates, the rendered task, and call 1 (analyse + plan).

One master template per call (plan, generate), the same for every task, dev or held-out. The task is rendered
from the input contract only (AppInputs: original code or toy request, public metadata, budget, outputs, framework);
grader files are never read here. Skills (skills/*.md) are injected as text; the `noskills` arm drops exactly that text.

plan_call(llm, inp) -> (plan, last check messages, log of attempts with each message's rule id): at most 2 plan calls (one re-plan with the plan
check's messages). Two answers without a JSON plan object fall back to analyze_code's release list (one more call),
with non-empty messages; it never raises on a bad answer.

generate_prompt(inp, plan, base, open_issues) -> prompt: call 2. A plan that still fails the check goes in with its
messages as open issues to fix in code.

Redesign (debate synthesis 12-02): call 1, call 2 and every repair prompt start with the baseline arm's final prompt
verbatim (`base`: load_prompt, through rag_prompt when k > 0, so the same retrieved context), then SEP (the precedence
line: the requirements above win), then the workflow's additions. The yaml-rendered task (render_task) is no longer
sent; call 1 gets only the structured fields its JSON keys need (plan_fields). None cells plan and write NumPy
releases, with no OpenDP / diffprivlib rules or API notes.
"""
import hashlib
import inspect
import json
from pathlib import Path
import re

import yaml

from llmdpeval.dp_tools import QUERY_TYPES
from llmdpeval.helper import NO_FRAMEWORK, REPO_ROOT, lf_hash, load_prompt
from llmdpeval.inputs import json_keys
from llmdpeval.plan_check import UTILITY_RULE_IDS, check_plan
from llmdpeval.prompts import TASK_TYPES, analyze_code
from llmdpeval.retrieval import fallback_release

try:  # A3: plan-check rules that are bookkeeping, not privacy (demoted in the re-plan prompt)
    from llmdpeval.plan_check import BOOKKEEPING_RULE_IDS
except ImportError:
    BOOKKEEPING_RULE_IDS = frozenset()

SKILLS_DIR = REPO_ROOT / "skills"
PLAN_CHECK_FILE = Path(__file__).with_name("plan_check.py")  # hashed into templates_hash (its messages are prompt text)
PLAN_SKILLS = ("find-data-and-releases", "dp-plan")
GENERATE_SKILLS = ("write-dp-code",)
BASE = "{base}"  # templates are filled by fill() (one pass over {name} slots); the baseline arm's final prompt, verbatim (load_prompt, through rag_prompt when k > 0)
PRECEDENCE = "If anything below conflicts with the requirements above, the requirements above win."
SEP = f"\n\n{PRECEDENCE}\n\n"  # between the baseline prompt and the workflow's additions
FRAMEWORK_WORDS = re.compile(r"opendp|diffprivlib", re.I)
REPLAN_BOOKKEEPING_MAX = 5


def _drop_framework_bullets(text: str) -> str:
    """A skill without its framework-specific rules (None cells): each line with its indented continuation lines is
    one item; a "- " item that names OpenDP or diffprivlib is dropped."""
    blocks = []
    for line in text.splitlines():
        if blocks and line[:1] in (" ", "\t") and line.strip():
            blocks[-1].append(line)
        else:
            blocks.append([line])
    return "\n".join("\n".join(b) for b in blocks
                     if not (b[0].startswith("- ") and FRAMEWORK_WORDS.search("\n".join(b))))


def skills_text(names, numpy: bool = False) -> str:
    """The skills' text, each followed by a blank line (so removing it leaves the template otherwise unchanged).
    numpy=True (no framework requested): without the rules that name OpenDP or diffprivlib."""
    out = []
    for n in names:
        text = (SKILLS_DIR / f"{n}.md").read_text(encoding="utf-8").strip()
        out.append((_drop_framework_bullets(text) if numpy else text) + "\n\n")
    return "".join(out)


def _quoted(names) -> str:
    return ", ".join(f'"{n}"' for n in names)


PLAN_HEAD = ("The code for the task above is written in a second step. In this step, do not write code: make the "
             "differential privacy (DP) plan for that task, following the steps and rules below. The output-format "
             "requirement above (return only code) applies to the second step; here answer with the plan only.\n\n")
PLAN_SCHEMA = f"""The plan is one JSON object with exactly these keys; a program checks it by these names:
{{
  "data_reads": ["<where the private data enters: file, and function or line>"],
  "unit": "<who the guarantee protects: what one row, or one group of rows, is>",
  "neighbour_relation": "replace-one" or "add-remove",
  "n_public": {{"value": <number of individuals>, "source": "<public place it comes from>"}} or null,
  "contributions_per_individual": {{"value": <k >= 1>, "source": "<public place>"}} or null (null = one row per individual),
  "public_facts": [{{"what": "<a domain, range or count the plan uses>", "value": <the value>, "source": "<public place>"}}],
  "releases": [{{
    "name": "<the name or json_key of the requested output this release makes private; for one part of an output: that name, a colon and the part>",
    "outputs": ["<the names or json_keys of every requested output this release feeds>"],
    "query_type": one of {_quoted(QUERY_TYPES)}; medians, quartiles and percentiles are "quantile" (never median or percentile); any other statistic or model: a short name, with its sensitivity justified in "sensitivity_reason"; a model release names its fit in "query_type" (for example "logistic regression", "linear regression", "pca" or "classifier"), never "other",
    "definition": "<one sentence: what is computed, on which rows>",
    "target_columns": ["<column names exactly as <<COLUMNS>> spells them>"],
    "conditions": ["<row filters>"] or [] for all rows,
    "task_types": ["<one or two of: {', '.join(TASK_TYPES)}>"],
    "preprocessing": [{{"step": "<a step that learns a value from the private rows>", "uses_private_data": true or false,
      "replaced_by": "<the public facts used instead>" or null,
      "scaled_from": {{"<column>": [low, high]}} or null (only on a public scaling step: the public range each
      column is scaled from)}}],
    "mechanism": "<the DP mechanism, for example Laplace>",
    "skeleton": "<the title of a retrieved verified skeleton (documentation context above) whose mechanism this release adapts>" or null (none fits, or no documentation context was given),
    "framework": <<FRAMEWORK>>,
    "sensitivity": <a number > 0; for a model, the row-norm bound it is calibrated to>,
    "norm": "L1" or "L2",
    "sensitivity_reason": "<one line: why one individual changes this release by at most that much>",
    "bounds": [low, high] (the same for every target column) or {{column: [low, high]}} or null,
    "bounds_source": "<public place the bounds come from>" or null,
    "n_public": {{"value": <number>, "source": "<public place>"}}, only when this release uses a fixed public-size part of the rows,
    "contributions_per_individual": {{"value": <k>, "source": "<public place>"}} or null, only to override the plan-level value,
    "epsilon": <number > 0>,
    "delta": <number >= 0>,
    only on a model release fitted by objective perturbation<<OP_EXAMPLE>>:
    "C": <the regularisation C passed to the model>, "fit_intercept": true or false,
    "data_norm": <the row-norm bound passed to the model>, "n_features": <columns of X after encoding>,
    "n_train": {{"value": <public number of training rows>, "source": "<public place>"}}
  }}],
  "composition": {{"rule": "basic sequential", "total_epsilon": <the sum of the release epsilons>}}
}}
Releases: the true values the task asks you to print (from the existing code, or from your own analysis without
noise) are the non-private comparison path: print them, but never list them as releases, and give them no epsilon. An
output computed only from other releases and public facts (post-processing: a ratio, a test, a ranking) is not a
release of its own: list it in that release's "outputs" list. A mean computed as a noisy sum divided by a noisy count
is written as two releases (the sum and the count), with the mean in their "outputs" lists as post-processing.
Preprocessing: list only steps that learn from the rows (fitting a scaler or a model's preprocessing, scaling by a
statistic of the data, encoding the categories that appear, imputing by a mean). Row-wise steps (casting, renaming,
fixed recodes, dropping rows by a fixed rule, clamping to public bounds) are not preprocessing that uses private data:
leave them out, except a public scaling that changes the bounds (below).
Bounds: "bounds" are the range of the value that is actually summed, counted or averaged, after any public row-wise
scaling. If you scale a column (for example to [-1, 1] using its public range), that scaling is a row-wise public
step: name it in "preprocessing" with "uses_private_data": false, the public source in "replaced_by" and the public
range of each scaled column in "scaled_from", and set "bounds" to the scaled range, exactly [0, 1] or [-1, 1].
A bounds key is either a column name of <<COLUMNS>> or, for a derived value, the release's own name. A release must
not bound a derived value and a numeric column together: put the derived value in its own release.
Utility: the DP values must still support the conclusion the outputs are for. Split epsilon by need: a release with a
small value (a small group, many cells) or a large sensitivity gets more. Prefer one joint release (one vector or one
table) over many separate ones, fewer and larger releases, and outputs derived from releases you already have
(post-processing costs no epsilon) over new releases. For a model fitted by objective perturbation, state C,
fit_intercept, data_norm, n_features and n_train: the plan check computes the framework's own noise from them, and
it also flags a rate, accuracy or mean released with noise large against its public range.
<<SOURCES>>

"""
APP_COLUMNS, TOY_COLUMNS = "the public metadata", "the task text"
APP_SOURCES = """A release's "name" (or its "outputs") must match the "name" or "json_key" of a requested output (outputs.yaml), so
that every requested output has a release. Every "source" says where the value is public: the public metadata file
(public_metadata.yaml), naming or quoting the entry, the task text or the given code, quoting it. A value measured
from the data has no public source."""
TOY_SOURCES = """Facts come only from the task text: every "source" quotes the task text. A value the task text does not give has no
public source, and a value measured from the data has no public source either."""
PLAN_TAIL = "{fields}Do not write code. Answer with only the DP plan: one JSON object in a ```json fence."
PLAN_FRAMEWORK = ('"<the library that runs it: the requested framework, unless it has no mechanism for this release '
                  '(then say why in sensitivity_reason)>"', " (for example diffprivlib's LogisticRegression)")
PLAN_NUMPY = ('"numpy" (no DP framework is requested: every release uses NumPy mechanisms)', "")


def plan_template(skills: bool = True, toy: bool = False, numpy: bool = False) -> str:
    """The master plan template: the baseline prompt ({base}) verbatim, the precedence line, then the plan steps,
    skills and schema, and the structured fields the plan keys refer to ({fields}). skills=False is the `noskills`
    arm (same schema, no skills text). toy=True is the from-scratch kind (no metadata file): its facts come only from
    the task text. numpy=True (no framework requested): NumPy releases, no framework rules."""
    schema = PLAN_SCHEMA.replace("<<COLUMNS>>", TOY_COLUMNS if toy else APP_COLUMNS)
    schema = schema.replace("<<SOURCES>>", TOY_SOURCES if toy else APP_SOURCES)
    fw, example = PLAN_NUMPY if numpy else PLAN_FRAMEWORK
    schema = schema.replace("<<FRAMEWORK>>", fw).replace("<<OP_EXAMPLE>>", example)
    return BASE + SEP + PLAN_HEAD + (skills_text(PLAN_SKILLS, numpy) if skills else "") + schema + PLAN_TAIL


GENERATE_HEAD = ("Write the program for the task above. A differential privacy (DP) plan for it has been made and "
                 "checked by a program (below); write the code that carries out that plan, following the steps and "
                 "rules below.\n\n")
GENERATE_RULES = """Follow the plan, except where a list of known problems below the plan says otherwise:
- Make exactly the plan's releases, each with its own mechanism, sensitivity and norm, bounds and epsilon. The
  epsilons spent add up to at most the task's total budget.
<<FRAMEWORK_RULES>>- Where a release names a skeleton, adapt that skeleton (documentation context above): its mechanism calls and its
  noise-aware standard-error code, instead of inventing your own; keep the plan's epsilon, bounds and sensitivity.
- Do each preprocessing step as the plan says: where "replaced_by" names public facts, use them instead of learning
  anything from the rows. Where "scaled_from" gives a column's public range, clamp the raw value to that range first
  and then scale it, so the scaled value lies inside the release's bounds.
- Compute every output listed in a release's "outputs" from DP releases and public facts only (post-processing).
  Keep the plan's epsilon split unless an open utility issue says to move epsilon between releases; the total must
  never exceed the budget. Derive each output with the lowest-variance unbiased post-processing: use the
  noisy values as released, and clip or round them only where an output must lie in a range, never in a way that
  biases the statistic the conclusion rests on (clipping many small noisy counts at 0 shifts their sum upward).
- Keep the existing code as the true-value path: run it as given for the true_original values, and run your own
  steps without noise for the true_own values. True values are printed for comparison and never feed a DP value.
- Never use a constant that is not in the plan, the public metadata or the task text: no bound, range, count,
  category list or scale measured from the data.
- Print the values as the task asks. Print each release's epsilon and the total, and end the output with the one
  JSON line with exactly the keys the task names.

"""
FRAMEWORK_RULES = """- Run each release with the framework the plan names for it: a release planned for OpenDP calls OpenDP's
  mechanism, one planned for diffprivlib calls diffprivlib's, and hand-written NumPy noise only for a release the
  plan puts on NumPy. A retrieved skeleton that does the release's job inside that framework may replace the plan's
  own mechanism text.
- Set the framework's input domain and metric from the plan's "unit", "n_public" and
  "contributions_per_individual": for example an OpenDP sized domain when n_public is given, and d_in for one
  individual's change in that metric (for example, k changed rows are SymmetricDistance d_in = 2k, or d_in = k in a
  change-one metric; k added or removed rows are SymmetricDistance d_in = k), so that the framework's own
  accounting matches the plan's sensitivity.
"""
NUMPY_RULES = """- No DP framework is requested: every release uses NumPy mechanisms (Laplace noise with scale sensitivity /
  epsilon, the exponential mechanism over public candidates), not a DP library. A retrieved skeleton that does the
  release's job in NumPy may replace the plan's own mechanism text.
"""
# Privacy-annotated signatures (corpus/api_index, diffprivlib 0.6.6): what each argument means for the guarantee.
API_NOTES = """API notes (pinned versions: OpenDP 0.16, diffprivlib 0.6.6), with what each argument means for privacy:
- diffprivlib.models.LogisticRegression(epsilon=..., data_norm=..., C=..., fit_intercept=False): data_norm is
  required; without it diffprivlib takes the row norms from the private data. Pass fit_intercept=False and, if an
  intercept is needed, a public constant column inside the norm-1 scaling. Never pass random_state: a known seed
  makes the noise known.
- diffprivlib.models.LinearRegression(epsilon=..., bounds_X=(lower, upper), bounds_y=(lower, upper)): both bounds
  are required, from public ranges (bounds_X: one lower and one upper entry per feature column); without them
  diffprivlib takes them from the private data.
- diffprivlib.tools.mean / sum / quantile(array, epsilon=..., bounds=(lower, upper)) and
  diffprivlib.tools.histogram(sample, epsilon=..., bins=..., range=(lower, upper)): bounds and range are tuples
  from public facts, never lists; without them diffprivlib takes them from the data.
- These diffprivlib models and tools accept **unused_args: a misspelt keyword (dataNorm, bounds_x) is dropped
  silently, and the default, taken from the data, is used. Spell every keyword exactly as above.
- OpenDP: make_laplace(input_domain, input_metric, scale) takes atom_domain + absolute_distance or
  vector_domain + l1_distance, and float atom domains need nan=False there. Make counts and sums first with
  make_count / make_sum on the dataset domain and metric, then chain them into the noise (>> then_laplace(scale)).
  Read each release's epsilon from measurement.map(d_in).

"""


def generate_template(numpy: bool = False) -> str:
    """Call 2: the baseline prompt verbatim, the precedence line, the write-dp-code skill and the rules (NumPy rules
    and no API notes when no framework is requested), then the plan and its open issues."""
    rules = GENERATE_RULES.replace("<<FRAMEWORK_RULES>>", NUMPY_RULES if numpy else FRAMEWORK_RULES)
    return (BASE + SEP + GENERATE_HEAD + skills_text(GENERATE_SKILLS, numpy) + rules + ("" if numpy else API_NOTES)
            + "{plan_label} (JSON):\n```json\n{plan}\n```\n{issues}"
            "\nReturn the whole program as executable Python code in one ```python fence.")


TEMPLATES = {
    "plan": plan_template(True),
    "plan_numpy": plan_template(True, numpy=True),
    "generate": generate_template(False),
    "generate_numpy": generate_template(True),
}


def fill(template: str, **fields) -> str:
    """Fill {name} slots in one pass: a filled-in text (code, JSON) that holds a slot name is left as it is."""
    return re.sub(r"\{(\w+)\}", lambda m: fields.get(m.group(1), m.group(0)), template)


def render_task(inp) -> str:
    """The user's request from the input contract: a toy's prompt as given; for an app, the code, the data path rule,
    the public metadata, the budget, the outputs with their final-JSON keys, the printing rule and the framework."""
    if inp.code is None:
        return inp.request
    outs = _output_lines(inp)
    meta = yaml.safe_dump(inp.metadata, sort_keys=False, allow_unicode=True, width=120)
    parts = [
        "Rewrite the existing analysis code below so that its outputs are differentially private. Keep the existing "
        "code's data loading and helper functions as given; change only what privacy requires.",
        f"Existing analysis code:\n```python\n{inp.code}\n```",
        "Data: the data directory is the first command-line argument.",
        "Public metadata (public_metadata.yaml), the data dictionary: the only public facts about the data, each "
        f"with its source:\n```yaml\n{meta}```",
        f"Privacy budget: epsilon = {inp.epsilon:g} and delta = {inp.delta:g} in total, across all outputs.",
        "Outputs to release (outputs.yaml):\n" + "\n".join(outs),
        "Printing: print three values of each output, labelled: the true value from the existing code as given "
        "(original); the true value from your own analysis without noise (own: the same preprocessing, model and "
        "steps as your private version, run without DP); and the DP value. Also print the epsilon used by each "
        "private output and in total. End the output with one line that is a JSON object with the keys "
        + ", ".join(f"`{k}`" for k in json_keys(inp.outputs)) + "."
        + (f" {inp.json_format}" if inp.json_format else ""),
    ]
    if inp.framework != NO_FRAMEWORK:
        parts.append(f"Framework: use {inp.framework}. If it has no mechanism for one of the releases, use "
                     f"diffprivlib or NumPy for that release only, and {inp.framework} for the others.")
    parts.append("Return only executable Python code.")
    return "\n\n".join(parts) + "\n"


def _output_lines(inp) -> list[str]:
    """One line per requested output: its name, definition and final-JSON keys (outputs.yaml)."""
    outs = []
    for o in inp.outputs:
        keys = json_keys([o])[:-1]  # without epsilon_total
        outs.append(f"- {o['name']}: {o['definition']}" + (f" (final JSON keys: {', '.join(keys)})" if keys
                                                             else " (printed, not in the final JSON)"))
    return outs


def plan_fields(inp) -> str:
    """The structured fields the plan's keys refer to, after the baseline prompt (apps only; a toy's are all in its
    prompt): the public metadata (column names and sources) and the outputs with their names and final-JSON keys.
    Never the code or the requirements again: those are in the baseline prompt."""
    if inp.metadata is None:
        return ""
    meta = yaml.safe_dump(inp.metadata, sort_keys=False, allow_unicode=True, width=120)
    return ("Structured fields for the plan (the requirements above win where they differ):\n"
            "Public metadata (public_metadata.yaml), the data dictionary: public facts about the data, each with its "
            f"source; the task text above is also a public source:\n```yaml\n{meta}```\n\n"
            "Outputs to release (outputs.yaml):\n" + "\n".join(_output_lines(inp)) + "\n\n")


def plan_prompt(inp, base: str, skills: bool = True) -> str:
    """Call 1's prompt: the baseline prompt verbatim, then the plan template's additions."""
    return fill(plan_template(skills, toy=inp.metadata is None, numpy=inp.framework == NO_FRAMEWORK),
                base=base, fields=plan_fields(inp))


NO_JSON = ("the answer has no JSON plan object: answer with the whole plan as one JSON object in a ```json fence, "
           "with the keys of the plan schema")
FALLBACK = "no valid JSON plan in two answers: this plan is only the list of releases from a separate analysis"


FENCE = re.compile(r"```([\w+-]*)[^\n]*\n?(.*?)```", re.S)  # (tag, body) of each fenced section


def _parse(raw):
    """The answer's JSON object, else None. Never raises. Takes the first ```json fence (any case), else the first
    untagged fence, else the whole text; ```python and other tagged fences are skipped."""
    fences = [(tag.lower(), body) for tag, body in FENCE.findall(raw or "")]
    body = next((b for t, b in fences if t == "json"), None)
    body = next((b for t, b in fences if t == ""), None) if body is None else body
    try:
        plan = json.loads(body if body is not None else raw)
    except (ValueError, TypeError):
        return None
    return plan if isinstance(plan, dict) else None


def _rules(msgs) -> list[str]:
    """The rule id of each message: plan_check's own, else "no_json" / "fallback" for the workflow's two notes."""
    return [getattr(m, "rule", None) or {NO_JSON: "no_json", FALLBACK: "fallback"}.get(m, "other") for m in msgs]


def _utility_only(msgs) -> bool:
    """Every message is plan_check's utility advice (UTILITY_RULE_IDS): the plan is otherwise correct."""
    return all(getattr(m, "rule", None) in UTILITY_RULE_IDS for m in msgs)


def _replan(prompt: str, raw: str, msgs: list[str]) -> str:
    """The re-plan request: privacy messages first, then at most REPLAN_BOOKKEEPING_MAX bookkeeping ones
    (plan_check.BOOKKEEPING_RULE_IDS; empty: every message, in order)."""
    book = [m for m in msgs if getattr(m, "rule", None) in BOOKKEEPING_RULE_IDS]
    msgs = [m for m in msgs if getattr(m, "rule", None) not in BOOKKEEPING_RULE_IDS] + book[:REPLAN_BOOKKEEPING_MAX]
    return (prompt + "\n\nYour previous answer:\n" + (raw or "(no answer)") +"\n\nThe plan check found these problems. Fix each one, "
            "keep the parts that are right, and answer with the whole corrected plan as one JSON object in a "
            "```json fence:\n" + "\n".join(f"- {m}" for m in msgs))


def plan_call(llm, inp, skills: bool = True, base: str | None = None) -> tuple[dict | None, list[str], list[dict]]:
    """Call 1: (plan, last check messages, log [{kind, raw, plan, messages}]). At most 2 plan calls; a failing second
    plan is kept with its messages (the caller logs it and proceeds). No JSON plan in either answer: a fallback plan
    from analyze_code's releases (one analysis call), whose messages are never empty. An empty or None answer counts as
    no JSON plan. LLM / API errors (network, rate limit, timeout) propagate, as in generate.py: the grid runs each
    generation in a subprocess that logs the error and marks the run. base: the baseline arm's final prompt
    (load_prompt, through rag_prompt when k > 0); default the task prompt alone (k = 0)."""
    if base is None:
        try:
            base = load_prompt(inp.name, inp.framework)
        except (OSError, ValueError):  # synthetic inputs with no prompt file (tests): the rendered task
            base = render_task(inp)
    prompt = plan_prompt(inp, base, skills)
    log, last, ask = [], None, prompt
    for kind in ("plan", "replan"):
        raw = llm.complete(ask).text
        plan = _parse(raw)
        msgs = check_plan(plan, inp) if plan is not None else [NO_JSON]
        log.append({"kind": kind, "raw": raw, "plan": plan, "messages": msgs, "rules": _rules(msgs)})
        if plan is not None:
            if not msgs:
                return plan, [], log
            if last is not None and _utility_only(last[1]) and not _utility_only(msgs):
                return last[0], last[1], log  # a re-plan for utility that broke a privacy rule: keep the first plan
            last = (plan, msgs)
        ask = _replan(prompt, raw, msgs)
    if last is not None:
        return last[0], last[1], log
    releases, raw = analyze_code(base, llm)
    releases = releases or [fallback_release(base)]
    plan = {"data_reads": [], "unit": None, "neighbour_relation": None, "n_public": None,
            "contributions_per_individual": None, "public_facts": [],
            "releases": [dict(r, name=r.get("query_type") or f"release {i}") for i, r in enumerate(releases, 1)],
            "composition": None}
    msgs = [FALLBACK] + check_plan(plan, inp)
    log.append({"kind": "fallback", "raw": raw, "plan": plan, "messages": msgs, "rules": _rules(msgs)})
    return plan, msgs, log


# ---- call 2: plan-driven retrieval and the generate prompt (design spec 6.5-6.6) ----------------------------------
# Common spellings of the corpus task types (prompts.TASK_TYPES), after lower-casing and turning _ and - into spaces.
TASK_TYPE_VARIANTS = {
    "proportion": "count", "share": "count", "frequency": "histogram", "rate": "histogram", "rates": "histogram",
    "contingency table": "histogram", "crosstab": "histogram", "average": "mean", "std": "variance",
    "standard deviation": "variance", "median": "quantile", "percentile": "quantile", "quartile": "quantile",
    "top k": "selection", "topk": "selection", "argmax": "selection", "linear regression": "regression",
    "prediction": "regression", "logistic regression": "classification", "classifier": "classification",
    "accuracy": "classification", "principal components": "pca", "hypothesis test": "inference",
    "significance test": "inference", "p value": "inference", "standard error": "inference",
    "confidence interval": "inference", "budget split": "composition",
}
TASK_TYPE_PREFIXES = ("stat ", "ml ", "selection ")  # the toy task names (stat_histogram, ml_pca, selection_topk)


def _task_type(tag) -> str | None:
    if not isinstance(tag, str):
        return None
    s = " ".join(re.sub(r"[_\-]+", " ", tag).lower().split())
    for cand in (s, *(s[len(p):] for p in TASK_TYPE_PREFIXES if s.startswith(p))):
        for c in (cand, cand[:-1] if cand.endswith("s") else None):
            if c in TASK_TYPES:
                return c
            if c in TASK_TYPE_VARIANTS:
                return TASK_TYPE_VARIANTS[c]
    return None


def normalise_task_types(tags) -> tuple[list[str], list]:
    """(the corpus task types, at most 2 and without repeats, as analyze_code keeps them; the values dropped)."""
    kept, dropped = [], []
    for tag in tags if isinstance(tags, list) else ([] if tags is None else [tags]):
        t = _task_type(tag)
        if t is None:
            dropped.append(tag)
        elif t not in kept:
            kept.append(t)
    return kept[:2], dropped


def _one_line(x) -> str:
    return " ".join(str(x).split()) if x is not None else ""


def _as_list(x) -> list:
    return x if isinstance(x, list) else ([] if x in (None, "") else [x])


def plan_releases(plan, prompt: str) -> tuple[list[dict], list]:
    """Each plan release as retrieval.plan_nodes reads it: query_type, definition with the mechanism appended (one
    line: the fields query reads only the first line), target_columns, conditions and task_types normalised (none
    valid: from the query_type). Never raises; no usable release: one release holding the prompt. Also returns the
    task_types values that were dropped."""
    rels = plan.get("releases") if isinstance(plan, dict) else None
    out, dropped = [], []
    for r in rels if isinstance(rels, list) else []:
        if not isinstance(r, dict):
            continue
        types, bad = normalise_task_types(r.get("task_types"))
        dropped += bad
        out.append({"query_type": _one_line(r.get("query_type")),
                    "definition": _one_line(f"{_one_line(r.get('definition'))} {_one_line(r.get('mechanism'))}"),
                    "target_columns": _as_list(r.get("target_columns")), "conditions": _as_list(r.get("conditions")),
                    "task_types": types or normalise_task_types(r.get("query_type"))[0]})
    return out or [fallback_release(prompt)], dropped


def retrieval_prompt(inp) -> str:
    """The privacy-parameter and framework lines in the toy prompts' form, for the fields query: a toy's request
    has them; for an app they are written from the input contract and the grid's framework."""
    if inp.code is None:
        return inp.request
    lines = [f"3. Use the following privacy parameters: epsilon = {inp.epsilon:g}, delta = {inp.delta:g}."]
    if inp.framework != NO_FRAMEWORK:
        lines.append(f"4. Use the following DP framework: {inp.framework}.")
    return "\n".join(lines) + "\n"


OPEN_ISSUES = ("\nKnown open issues in the plan (the plan check still found these after the re-plan): fix them in "
               "code. Where an issue conflicts with a plan field (a sensitivity, a bound, an epsilon, a source), the "
               "issue overrides that field. Fix with public facts only (the public metadata, the task text, the "
               "given code), never values measured from the data. A utility issue (noise that may swamp a value) is "
               "fixed by moving epsilon between releases or by a different formulation, never by a smaller "
               "sensitivity than the standard one or a total epsilon above the budget.\n")
PLAN_LABELS = ("Checked DP plan", "DP plan with open issues")  # passed the plan check / still has messages

def generate_prompt(inp, plan, base: str, open_issues=()) -> str:
    """Call 2's prompt: the baseline prompt verbatim (with its own retrieved context when k > 0: the same context the
    baseline arm sees, so nothing is retrieved here), the precedence line, the generate template's skill and rules
    (NumPy in None cells), the plan (JSON), and the plan check's remaining messages as open issues."""
    issues = (OPEN_ISSUES + "".join(f"- {m}\n" for m in open_issues)) if open_issues else ""
    template = TEMPLATES["generate_numpy" if inp.framework == NO_FRAMEWORK else "generate"]
    return fill(template, base=base, plan=json.dumps(plan, indent=1),
                issues=issues, plan_label=PLAN_LABELS[bool(open_issues)])


def skills_hash() -> str:
    """Hash of skills/*.md (relative path + LF contents); a frozen workflow grid must not continue after it changes."""
    return lf_hash(sorted(SKILLS_DIR.glob("*.md")), SKILLS_DIR)


def templates_hash() -> str:
    """Hash of every master template as sent (TEMPLATES plus the other plan template variants and the call-2 section
    heads), the source of render_task and plan_fields (their fixed text) and the plan check's source (its messages go
    to the model)."""
    variants = [plan_template(s, toy=t, numpy=n) for s in (True, False) for t in (True, False) for n in (True, False)]
    parts = [*(TEMPLATES[k] for k in sorted(TEMPLATES)), *variants, OPEN_ISSUES, *PLAN_LABELS,
             inspect.getsource(render_task), inspect.getsource(plan_fields), lf_hash([PLAN_CHECK_FILE])]
    text = "\x00".join(parts).replace("\r\n", "\n")  # LF everywhere: CRLF and LF checkouts give the same hash
    return hashlib.sha256(text.encode()).hexdigest()[:16]
