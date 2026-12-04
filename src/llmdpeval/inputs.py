"""Workflow input contract (design spec 6.1 and 11, contract A): what a user supplies for one task.

A paper app supplies applications/<app>/original.py (the non-private code), public_metadata.yaml (data-dictionary
facts only, each with its public source) and outputs.yaml (the budget and the numbers to release). Every DP decision
(unit of privacy, neighbour relation, sensitivity, mechanism, budget split, clipping) is left to the workflow.
A toy task supplies only its prompt text (prompts/<task>.txt) as the request.

Final-JSON convention, stated once by the master template, not per app: each output with json_key X is printed as
true_original_X, true_own_X and dp_X (only dp_X when `dp_only: true`, e.g. a DP standard error); a json_key of null
is a release that is printed but not in the final JSON (e.g. model weights); the line also has epsilon_total.
"""
import re
from dataclasses import dataclass

import yaml

from llmdpeval.helper import APP_DIR, load_prompt

# Keys that name a DP decision may not appear anywhere in public_metadata.yaml (plan, Global Constraints: unit,
# neighbour/neighbor, relation, sensitivity, mechanism, epsilon, delta, clip, noise). Matched on key words by prefix
# (clipping, sensitivities, noisy); "relation" as a whole word; "unit" only next to privacy (unit_of_privacy).
FORBIDDEN_PREFIXES = ("neighbo", "sensitiv", "mechanism", "epsilon", "delta", "clip", "nois")
# DP wording that may not appear in a fact's note, source or text.
DP_WORDING = re.compile(r"privat|privacy|clamp|clip|nois|sensitiv|neighbo|epsilon|replace-one|add/remove", re.I)
COLUMN_TYPES = {"categorical", "numeric", "id", "list", "text"}
# A categorical column without a domain (numeric without a range) needs a note starting with this marker.
NO_PUBLIC = {"categorical": ("domain", "no public domain:"), "numeric": ("range", "no public range:")}
FACT_TEXT_KEYS = ("note", "source", "text", "name")  # free-text values checked for DP wording


@dataclass(frozen=True)
class AppInputs:
    name: str                 # "app_kulynych_adult" or a toy task name
    code: str | None          # original.py text; None for toys
    request: str | None       # toy prompt text; None for apps
    metadata: dict | None     # parsed public_metadata.yaml; None for toys
    epsilon: float
    delta: float
    outputs: list[dict]       # each {"name", "definition", "json_key"[, "dp_only"]}; [] for toys
    framework: str            # from the grid cell
    json_format: str | None = None  # one line on value shapes (apps only)


def _read_yaml(path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_inputs(task: str, framework: str) -> AppInputs:
    if not task.startswith("app_"):
        from llmdpeval.repair import BUDGET, DELTA_ZERO  # lazy: repair will import this module
        request = load_prompt(task, framework)
        m = BUDGET.search(request)
        if not m:
            raise ValueError(f"{task}: no epsilon in the requirement lines")
        if re.search(r"\bdelta\b", request, re.I) and not DELTA_ZERO.search(request):
            raise ValueError(f"{task}: states a non-zero delta; toys are pure DP")
        return AppInputs(task, None, request, None, float(m.group(1)), 0.0, [], framework)
    app = APP_DIR / task.removeprefix("app_")
    meta = _read_yaml(app / "public_metadata.yaml")
    out = _read_yaml(app / "outputs.yaml")
    problems = validate_metadata(meta) + validate_outputs(out)
    if problems:
        raise ValueError(f"{task}: " + "; ".join(problems))
    return AppInputs(task, (app / "original.py").read_text(encoding="utf-8"), None, meta,
                     float(out["budget"]["epsilon"]), float(out["budget"]["delta"]), out["outputs"], framework,
                     out.get("json_format"))


def _tokens(key) -> list[str]:
    """Words of a key: split on non-letters and on case changes (clipBound -> clip, bound)."""
    return [t.lower() for t in re.findall(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", str(key))]


def _forbidden(key) -> bool:
    toks = _tokens(key)
    return (any(t.startswith(FORBIDDEN_PREFIXES) for t in toks) or "relation" in toks
            or ("unit" in toks and any(t.startswith("priva") for t in toks)))  # a unit of measure is fine


def _walk(node, path: str, msgs: list[str]) -> None:
    if isinstance(node, dict):
        for k, v in node.items():
            if _forbidden(k):
                msgs.append(f"{path}{k}: DP decision key not allowed in public metadata")
            if k in FACT_TEXT_KEYS and isinstance(v, str) and DP_WORDING.search(v):
                msgs.append(f"{path}{k}: DP wording {DP_WORDING.search(v).group(0)!r} in a fact")
            _walk(v, f"{path}{k}.", msgs)
    elif isinstance(node, list):
        for i, v in enumerate(node):
            _walk(v, f"{path}{i}.", msgs)


def _fact(node, path: str, msgs: list[str], needs=("text",)) -> None:
    if not (isinstance(node, dict) and node.get("source") and all(node.get(k) is not None for k in needs)):
        msgs.append(f"{path}: needs {', '.join(needs)} and source")


def validate_metadata(meta: dict) -> list[str]:
    """Problems with a public_metadata.yaml; [] = valid.
    - no DP-decision key anywhere (token prefixes, so clipping / sensitivities / noisy / clipBound count), except the
      column NAMES directly under `columns` (data, e.g. Adult's `relationship`);
    - no DP wording in any note, source or text value (domain values are data: Adult has the level "Private");
    - a source on the file, on row_meaning and missing_values (text + source), on every count and public statistic
      (name + value + source) and on every column;
    - no DP wording in the top-level dataset and source, or in a count's / public statistic's name;
    - column type in COLUMN_TYPES; categorical needs a domain and numeric a range, unless its note starts with
      the NO_PUBLIC marker ("no public domain:" / "no public range:")."""
    msgs: list[str] = []
    for k in ("dataset", "source", "row_meaning", "columns"):
        if k not in meta:
            msgs.append(f"missing top-level {k}" + (" (citation)" if k == "source" else ""))
    for k, v in meta.items():
        if _forbidden(k):
            msgs.append(f"{k}: DP decision key not allowed in public metadata")
        if k == "columns" and isinstance(v, dict):
            for col, spec in v.items():
                _walk(spec, f"columns.{col}.", msgs)
                if not isinstance(spec, dict) or not spec.get("source"):
                    msgs.append(f"columns.{col}: missing source")
                    continue
                t = spec.get("type")
                if t not in COLUMN_TYPES:
                    msgs.append(f"columns.{col}: type must be one of {sorted(COLUMN_TYPES)}")
                need, marker = NO_PUBLIC.get(t, (None, None))
                if need and need not in spec and not str(spec.get("note", "")).startswith(marker):
                    msgs.append(f"columns.{col}: {t} needs a {need} or a note starting with {marker!r}")
        else:
            _walk(v, f"{k}.", msgs)
    for k in ("dataset", "source"):
        if isinstance(meta.get(k), str) and DP_WORDING.search(meta[k]):
            msgs.append(f"{k}: DP wording {DP_WORDING.search(meta[k]).group(0)!r} in a fact")
    for k in ("row_meaning", "missing_values"):
        if k in meta:
            _fact(meta[k], k, msgs)
    for k in ("counts", "public_statistics"):
        for i, c in enumerate(meta.get(k) or []):
            _fact(c, f"{k}.{i}", msgs, needs=("name", "value"))
    return msgs


def validate_outputs(out: dict) -> list[str]:
    msgs: list[str] = []
    b = out.get("budget") or {}
    eps, delta = b.get("epsilon"), b.get("delta")
    def num(x):
        return isinstance(x, (int, float)) and not isinstance(x, bool)  # bool is an int subclass
    if not (num(eps) and eps > 0 and num(delta) and delta >= 0):
        msgs.append("budget: needs epsilon > 0 and delta >= 0")
    if not out.get("outputs"):
        msgs.append("outputs: empty")
    seen = set()
    for i, o in enumerate(out.get("outputs") or []):
        if not (isinstance(o, dict) and o.get("name") and o.get("definition") and "json_key" in o):
            msgs.append(f"outputs.{i}: needs name, definition and json_key (null = not in the final JSON)")
            continue
        if not isinstance(o.get("dp_only", False), bool):
            msgs.append(f"outputs.{i}: dp_only must be true or false")
        if not (o["json_key"] is None or isinstance(o["json_key"], str) and o["json_key"]):
            msgs.append(f"outputs.{i}: json_key must be a non-empty string or null")
        elif (k := o["json_key"]) is not None:
            if k in seen:
                msgs.append(f"outputs.{i}: duplicate json_key {k!r}")
            seen.add(k)
    return msgs


def json_keys(outputs: list[dict]) -> list[str]:
    """The final-JSON keys the outputs expand to (module docstring convention)."""
    keys = []
    for o in outputs:
        x = o["json_key"]
        if x:
            keys += [f"dp_{x}"] if o.get("dp_only") else [f"true_original_{x}", f"true_own_{x}", f"dp_{x}"]
    return keys + ["epsilon_total"]
