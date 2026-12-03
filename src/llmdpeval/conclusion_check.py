"""Grader-only privacy setup and conclusion check per app (design spec 5 and 10).

applications/<app>/grading.yaml holds what the model never sees: the neighbour relation and budget, one sentence
stating the paper's main conclusion, and the numeric checks that a DP release keeps it:
  checks: [{json_key, path, kind, value, tolerance}]
The checked number is dp_<json_key> followed by the dotted `path` ("" = the value itself). Kinds:
  sign         value * x > 0 (value is +1 or -1)
  within       |x - value| <= tolerance
  significant  x < value (x is a p-value)
  rank         x > (the number at path `value` under the same json_key) + tolerance
  overlap      |released & original| / |released| >= tolerance: the share of the release's own Top-k in the
               original's (lists; value: original; a release that is not exactly k distinct items fails)
  precision    |released & original| / |released| >= tolerance (lists; value: original; an empty release fails)
"original" lists come only from the grader's file applications/<app>/runs/original_lists.json (gitignored: the MedDRA
IDs stay out of git; rebuilt by applications/<app>/build_original_lists.py), never from the script's own true_*
values. A set check without that file raises: a missing ground truth must not pass as "unchecked". zhang_faers: built from runs/reference_run.txt true_significant / true_top100 (made
by original.py's own functions, reference_dp.py lines 124-129), Top-100 checked equal to runs/original_run.txt.
The pass rule (spec 5) applies it to the median of 20 runs. Only the grader reads grading.yaml: never inputs.py,
skills/ or the workflow (tests/test_workflow.py checks this).

  python -m llmdpeval.conclusion_check      # the reference DP's median must keep every conclusion
"""
import json

import yaml

from llmdpeval import privacy_check
from llmdpeval.helper import APP_DIR, is_number

KINDS = {"sign", "within", "significant", "rank", "overlap", "precision"}


def grading_setup(app: str) -> dict:
    """applications/<app>/grading.yaml ("app_" prefix optional): relation, epsilon, delta, conclusion and checks,
    each check of a kind in KINDS (sign, within, significant, rank, overlap, precision). A schema error raises."""
    s = yaml.safe_load((APP_DIR / app.removeprefix("app_") / "grading.yaml").read_text(encoding="utf-8"))
    for c in s.get("checks") or []:
        if not isinstance(c, dict) or not c.get("json_key") or c.get("kind") not in KINDS:
            raise ValueError(f"{app}: bad check {c!r} (needs json_key and a kind in {sorted(KINDS)})")
    return s


def _get(o: dict, key: str, path: str):
    v = o.get(f"dp_{key}")
    for p in filter(None, path.split(".")):
        v = v.get(p) if isinstance(v, dict) else None
    return v


def _original_list(app: str, key: str) -> set:
    """The original analysis's list from the grader's applications/<app>/runs/original_lists.json."""
    f = APP_DIR / app / "runs" / "original_lists.json"
    if not f.is_file():
        raise FileNotFoundError(f"{f} is missing (grader-only, gitignored); rebuild it with "
                                f"`python applications/{app}/build_original_lists.py`")
    return set(map(str, json.loads(f.read_text(encoding="utf-8"))[key]))


def _check(app: str, o: dict, c: dict) -> tuple[bool | None, str]:
    key, path, kind, ref, tol = c["json_key"], c.get("path") or "", c["kind"], c.get("value"), c.get("tolerance", 0)
    name = f"dp_{key}" + (f".{path}" if path else "")
    v = _get(o, key, path)
    if kind in ("overlap", "precision"):
        if not isinstance(v, list):
            return None, f"{name} missing or not a list"
        orig = _original_list(app, key)
        got = set(map(str, v))
        if kind == "overlap" and len(got) != len(orig):
            return False, f"{name} has {len(got)} distinct items, not {len(orig)}"
        frac = len(got & orig) / (len(got) or 1)
        return frac >= tol, f"{name} {kind} {frac:.2f} (>= {tol})"
    if not is_number(v):
        return None, f"{name} missing or not a finite number"
    if kind == "sign":
        return v * ref > 0, f"{name} {v:.4g} (sign {'+' if ref > 0 else '-'})"
    if kind == "within":
        return abs(v - ref) <= tol, f"{name} {v:.4g} (original {ref} +- {tol})"
    if kind == "significant":
        if not 0 <= v <= 1:
            return False, f"{name} {v:.3g} is not a p-value"
        return v < ref, f"{name} {v:.3g} (< {ref})"
    if kind == "rank":
        w = _get(o, key, ref)
        if not is_number(w):
            return None, f"dp_{key}.{ref} missing or not a finite number"
        return v > w + tol, f"{name} {v:.4g} > dp_{key}.{ref} {w:.4g}"
    raise ValueError(f"{app}: unknown check kind {kind!r}")


def conclusion_holds(app: str, final_json: dict | None) -> tuple[bool | None, str]:
    """(True, why) when every check passes, (False, why) when one fails, (None, why) when none fails but one is not
    numerically checkable (missing key, other shape, original list unknown): hand-judged."""
    app = app.removeprefix("app_")
    if not isinstance(final_json, dict):
        return None, "no final JSON object"
    return _combine([_check(app, final_json, c) for c in grading_setup(app).get("checks") or []])


def _combine(res: list) -> tuple[bool | None, str]:
    if not res:
        return None, "no checks"
    oks = [r for r, _ in res]
    verdict = False if False in oks else None if None in oks else True
    return verdict, "; ".join(f"{ {True: 'ok', False: 'FAIL', None: 'n/a'}[r]} {why}" for r, why in res)


def conclusion_over_runs(app: str, runs: list, median: dict | None) -> tuple[bool | None, str]:
    """The conclusion on N re-runs (the median pass). Numeric checks: on the median release, as conclusion_holds.
    List checks (overlap, precision): on each run, since a majority list over runs is not a release (it can have
    fewer than k items); they hold when they all hold in at least half the runs, and the detail gives the share."""
    app = app.removeprefix("app_")
    checks = grading_setup(app).get("checks") or []
    lists = [c for c in checks if c["kind"] in ("overlap", "precision")]
    if not lists:
        return conclusion_holds(app, median)
    runs = [r for r in runs if isinstance(r, dict)]
    if not runs:
        return None, "no final JSON object"
    per_run = [_combine([_check(app, r, c) for c in lists]) for r in runs]
    k = sum(v is True for v, _ in per_run)
    verdict = True if k >= len(runs) / 2 else False if any(v is False for v, _ in per_run) else None
    first_fail = next((why for v, why in per_run if v is not True), "")
    why = f"list checks hold in {k}/{len(runs)} runs (holds at >= half)" + (f"; e.g. {first_fail}" if first_fail else "")
    nums = [c for c in checks if c not in lists]
    return _combine([(verdict, why)] + [_check(app, median or {}, c) for c in nums])


def reference_runs(app: str) -> list[dict]:
    """The reference DP's outputs from applications/<app>/runs/ in the final-JSON keys of the prompt: the 20 ceiling
    runs, or for zhang_faers the one reference run (its ceiling runs keep only summary numbers)."""
    runs_dir = APP_DIR / app / "runs"
    if app == "zhang_faers":
        return [privacy_check.final_json((runs_dir / "reference_run.txt").read_text(encoding="utf-8"))]
    runs = json.loads((runs_dir / "ceiling.json").read_text(encoding="utf-8"))["runs"]
    if app in ("gopher_sqf", "kulynych_adult"):
        return runs
    if app == "imai_fl":
        return [{"dp_table1": r["table1"], "dp_table2": r["table2"]} for r in runs]
    if app == "frymer_cces":
        ms = ("model1", "model2", "model3")
        return [{"dp_union_coef": {m: r[m]["union_member"]["value"] for m in ms},
                 "dp_union_se": {m: r[m]["union_member"]["se_noise_aware"] for m in ms},
                 "dp_union_p": {m: r[m]["union_member"]["p_noise_aware"] for m in ms},
                 "dp_group_means": {"union": r["group_means"]["mean_union"]["value"],
                                    "nonunion": r["group_means"]["mean_nonunion"]["value"],
                                    "diff": r["group_means"]["diff"]["value"]},
                 "dp_diff_se": r["group_means"]["diff"]["se_noise_aware"],
                 "dp_diff_p": r["group_means"]["diff"]["p_noise_aware"]} for r in runs]
    raise ValueError(f"no reference layout for {app}")


def reference_median(app: str) -> dict:
    """The median release of the reference runs (app_grade.median_object), as the pass rule uses."""
    from llmdpeval.app_grade import median_object  # lazy: app_grade imports this module
    return median_object(reference_runs(app.removeprefix("app_")))


if __name__ == "__main__":
    for d in sorted(p for p in APP_DIR.iterdir() if (p / "grading.yaml").is_file()):
        runs = reference_runs(d.name)
        per_run = sum(conclusion_holds(d.name, r)[0] is True for r in runs)
        print(d.name, "median:", *conclusion_holds(d.name, reference_median(d.name)), f"| runs holding {per_run}/{len(runs)}")
