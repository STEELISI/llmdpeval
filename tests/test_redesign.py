"""The workflow prompt redesign (debate synthesis, agreed items 1-9): the baseline final prompt verbatim in call 1,
call 2 and every repair prompt; NumPy in None cells; privacy-annotated API notes; skeleton citation; the repair guard; re-plan message order. Fake LLM, fake retrieval, fake sandbox: no network, no code is run.

  PYTHONPATH=src python -m pytest tests/test_redesign.py
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llmdpeval import inputs, plan_check, prompts, repair, retrieval, workflow as wf
from llmdpeval.helper import load_prompt

APPS = ("frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers")
FRAMEWORKS = ("OpenDP", "Diffprivlib", "None")
PLANS = Path(__file__).parent / "fixtures" / "plans"
FW_WORDS = re.compile(r"opendp|diffprivlib", re.I)


def _plan(app):
    return json.loads((PLANS / f"app_{app}.json").read_text(encoding="utf-8"))


@pytest.fixture
def fake_rag(monkeypatch):
    """No embedding and no analysis call: retrieval returns two fixed outlines, analyze_code one release."""
    def nodes(*a, **kw):
        return [NS(node=NS(node_id=i, text=f"outline {i}", metadata={"title": f"Title {i}", "task_type": "count",
                                                                     "dp_notion": "pure"})) for i in ("n-a", "n-b")]
    monkeypatch.setattr(retrieval, "retrieve_nodes", nodes)
    monkeypatch.setattr(prompts, "retrieve_nodes", nodes, raising=False)
    monkeypatch.setattr(prompts, "analyze_code", lambda p, llm=None: (
        [{"query_type": "count", "definition": "rows", "target_columns": [], "conditions": [],
          "task_types": ["count"]}], "[]"))


def _base(app, fw, k):
    """The baseline arm's final prompt: load_prompt, through the RAG template when k > 0 (generate.rag_prompt)."""
    p = load_prompt(f"app_{app}", fw)
    return prompts.build_rag_prompt(object(), p, fw, k, "guided", None, True, False)[0] if k else p


class LLM:
    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return NS(text=self.answers.pop(0) if self.answers else "```python\nprint(1)\n```")


def _crash(err):
    return {"runnable": "False", "returncode": 1, "stdout": "",
            "stderr": f'Traceback (most recent call last):\n  File "s.py", line 3, in <module>\n{err}\n'}


# ---- item 1: the baseline prompt verbatim everywhere -------------------------------------------------------------
@pytest.mark.parametrize("k", (0, 3))
@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("app", APPS)
def test_baseline_prompt_in_call1_call2_and_repair(fake_rag, monkeypatch, tmp_path, app, fw, k):
    base = _base(app, fw, k)
    inp = inputs.load_inputs(f"app_{app}", fw)
    plan = _plan(app)
    bad = dict(plan, releases=[dict(plan["releases"][0], epsilon=5.0)])  # fails the check: one re-plan
    llm = LLM("```json\n" + json.dumps(bad) + "\n```", "```json\n" + json.dumps(plan) + "\n```")
    got, msgs, log = wf.plan_call(llm, inp, base=base)
    assert len(llm.prompts) == 2
    for p in llm.prompts:
        assert p.startswith(base + wf.SEP), (app, fw, k)
    call2 = wf.generate_prompt(inp, got, base, open_issues=msgs)
    assert call2.startswith(base + wf.SEP)
    # repair: every round's prompt carries the baseline prompt (the head of the call-2 prompt)
    cell = tmp_path / f"m_ragk{k}_{fw}_th_code_thinkon_wf" if k else tmp_path / f"m__{fw}_thinkon_wf"
    cell.mkdir()
    f = cell / f"app-{app.replace('_', '-')}_code_1.py"
    f.write_text("print(1/0)\n", encoding="utf-8")
    (cell / f.name.replace("_code_", "_plan_").replace(".py", ".json")).write_text(
        json.dumps({"final_plan": got}), encoding="utf-8")
    runs = iter([_crash("KeyError: 'a'")] * 3)
    monkeypatch.setattr(repair, "run_sandboxed", lambda p: next(runs))
    monkeypatch.setattr(repair, "API_LOOKUP", False)
    rl = LLM()
    repair.repair_loop(rl, f, call2, rounds=2, task_prompt=load_prompt(f"app_{app}", fw), workflow=True)
    assert len(rl.prompts) == 2
    assert all(base in p for p in rl.prompts)


def test_precedence_line_and_rendered_task_not_the_prompt(fake_rag):
    inp = inputs.load_inputs("app_zhang_faers", "OpenDP")
    base = _base("zhang_faers", "OpenDP", 0)
    p1 = wf.plan_prompt(inp, base)
    assert wf.PRECEDENCE == "If anything below conflicts with the requirements above, the requirements above win."
    assert p1.count(base) == 1 and "(replace-one)" in p1  # the expert's relation is in the prompt
    assert "Existing analysis code:" not in p1  # the yaml-rendered task does not replace (or repeat) the prompt
    assert "public_metadata.yaml" in p1 and "final JSON keys" in p1  # the structured fields the plan keys need


# ---- item 2: NumPy in None cells ---------------------------------------------------------------------------------
@pytest.mark.parametrize("k", (0, 3))
@pytest.mark.parametrize("app", APPS)
def test_none_cells_have_no_framework_text_beyond_the_baseline(fake_rag, app, k):
    inp = inputs.load_inputs(f"app_{app}", "None")
    base = _base(app, "None", k)
    plan = _plan(app)
    c2 = wf.generate_prompt(inp, plan, base)
    rest2 = c2.replace(base, "").replace(json.dumps(plan, indent=1), "")  # the plan's own content
    assert not FW_WORDS.search(rest2), FW_WORDS.search(rest2)
    assert "NumPy" in rest2 and "API notes" not in rest2
    rest1 = wf.plan_prompt(inp, base).replace(base, "")
    assert not FW_WORDS.search(rest1), FW_WORDS.search(rest1)
    assert '"numpy"' in rest1


def test_framework_cells_keep_annotated_api_notes(fake_rag):
    for fw in ("OpenDP", "Diffprivlib"):
        inp = inputs.load_inputs("app_gopher_sqf", fw)
        base = _base("gopher_sqf", fw, 0)
        rest = wf.generate_prompt(inp, _plan("gopher_sqf"), base).replace(base, "")
        for words in ("data_norm", "**unused_args", "fit_intercept=False", "random_state", "tuple"):
            assert words in rest, (fw, words)
        assert ".randomise" not in rest and "BudgetAccountant" not in rest
        assert "print each release's epsilon and the total" in rest.lower()


def test_skills_text_numpy_drops_framework_bullets():
    full = wf.skills_text(wf.PLAN_SKILLS + wf.GENERATE_SKILLS)
    numpy = wf.skills_text(wf.PLAN_SKILLS + wf.GENERATE_SKILLS, numpy=True)
    assert FW_WORDS.search(full) and not FW_WORDS.search(numpy)
    for kept in ("Count: sensitivity 1", "noisy sufficient statistics", "With no framework requested",
                 "Do not fix a random seed"):
        assert kept in numpy, kept
    assert "BudgetAccountant" not in full


# ---- item 4: skeletons cited by the plan -------------------------------------------------------------------------
def test_plan_schema_skeleton_field_and_generate_rule(fake_rag):
    inp = inputs.load_inputs("app_frymer_cces", "OpenDP")
    base = _base("frymer_cces", "OpenDP", 3)
    assert '"skeleton"' in wf.plan_prompt(inp, base)
    c2 = wf.generate_prompt(inp, _plan("frymer_cces"), base)
    low = c2.lower()
    assert "names a skeleton" in low and "noise-aware" in low
    assert "use exactly the framework named" not in low


# ---- item 6: the repair guard ------------------------------------------------------------------------------------
EPS1 = ("from diffprivlib.mechanisms import Laplace\n"
        "x = Laplace(epsilon=0.5, sensitivity=2).randomise(3)\nprint(1/0)\n")


def _loop(monkeypatch, tmp_path, runs, answers, rounds=2, static=None):
    runs = iter(runs)
    monkeypatch.setattr(repair, "run_sandboxed", lambda p: next(runs))
    if static is not None:
        monkeypatch.setattr(repair, "static_problems", static)
    f = tmp_path / "t_code_1.py"
    f.write_text(EPS1, encoding="utf-8")
    llm = LLM(*[f"```python\n{a}```" for a in answers])
    return repair.repair_loop(llm, f, "PROMPT", rounds=rounds, task_prompt="TASK", workflow=False), f, llm


def test_guard_rejects_a_changed_epsilon_the_error_does_not_name(monkeypatch, tmp_path):
    changed = EPS1.replace("epsilon=0.5", "epsilon=2.0").replace("print(1/0)", "print(x)")
    log, f, _ = _loop(monkeypatch, tmp_path, [_crash("ZeroDivisionError: division by zero")], [changed])
    assert f.read_text(encoding="utf-8") == EPS1  # the previous round's code is kept
    g = log[0]["guard"]
    assert g["decision"] == "rejected" and "epsilon" in g["changed"] and g["file"] == "t_code_1.round1.rejected.py"
    assert f.with_suffix(".round1.rejected.py").read_text(encoding="utf-8") == changed
    assert json.loads(f.with_suffix(".repair.json").read_text(encoding="utf-8"))[0]["guard"]["decision"] == "rejected"


def test_guard_accepts_a_change_the_error_names(monkeypatch, tmp_path):
    changed = EPS1.replace("epsilon=0.5", "epsilon=1.0").replace("print(1/0)", "print(x)")
    ok = {"runnable": "True", "returncode": 0, "stdout": "x\n", "stderr": ""}
    log, f, _ = _loop(monkeypatch, tmp_path, [_crash("ValueError: Epsilon must be at most 1"), ok], [changed])
    assert f.read_text(encoding="utf-8") == changed and "guard" not in log[0]
    # a static flag that names the sensitivity allows a sensitivity change
    d = tmp_path / "s"
    d.mkdir()
    flag = [{"rule": "add_remove_calibration", "line": 2, "detail": "sensitivity 2 is the add/remove value",
             "message": "histogram sensitivity under replace-one is 4"}]
    sens = EPS1.replace("sensitivity=2", "sensitivity=4")
    log, f, _ = _loop(monkeypatch, d, [{**ok, "stdout": "x\n"}, ok], [sens],
                      static=lambda *a, **k: flag if "sensitivity=2" in a[1] else [])
    assert f.read_text(encoding="utf-8") == sens and "guard" not in log[0]


def test_guard_ignores_same_values_and_flags_dropped_noise(monkeypatch, tmp_path):
    lst = "from diffprivlib.tools import mean\nm = mean([1], epsilon=0.5, bounds=[0, 1])\nprint(1/0)\n"
    tup = lst.replace("bounds=[0, 1]", "bounds=(0.0, 1.0)").replace("print(1/0)", "print(m)")
    assert repair.guard(lst, tup, "TypeError: bad") is None  # list -> tuple, same values
    assert repair.guard(EPS1, EPS1.replace("epsilon=0.5", "EPS = 0.5\nepsilon=EPS"), "KeyError") is None
    two = "import numpy as np\nv = np.random.laplace(0, 2)\nw = np.random.laplace(0, 2)\n"
    one = "import numpy as np\nv = 3 + np.random.laplace(0, 2)\nw = 4\n"
    g = repair.guard(two, one, "ZeroDivisionError: division by zero")
    assert g and g["dp_calls"] == {"before": 2, "after": 1} and not g["changed"]
    # the error names the call (a traceback shows the failing source line): dropping it is allowed
    assert repair.guard(two, one, "  w = np.random.laplace(0, 2)\nValueError: scale < 0") is None
    # a dropped release also drops its literals: rejected unless the error names those too
    assert repair.guard(EPS1, "x = 3\n", "KeyError: 'y'")["changed"].keys() == {"epsilon", "sensitivity"}


def test_guard_d_in_and_data_norm(monkeypatch):
    a = "import opendp.prelude as dp\nm = make()\nprint(m.map(1))\nclf = LogisticRegression(data_norm=1.0)\n"
    assert repair.guard(a, a.replace("m.map(1)", "m.map(2)"), "KeyError")["changed"].keys() == {"d_in"}
    assert repair.guard(a, a.replace("data_norm=1.0", "data_norm=2.0"), "KeyError")["changed"].keys() == {"data_norm"}
    assert repair.guard(a, a.replace("data_norm=1.0", "data_norm=2.0"), "rows above data_norm were clipped") is None


# ---- item 7: re-plan message order ---------------------------------------------------------------------------------
def test_replan_puts_privacy_first_and_caps_bookkeeping(monkeypatch):
    monkeypatch.setattr(wf, "BOOKKEEPING_RULE_IDS", frozenset({"source_none", "bounds_shape"}))
    msgs = [plan_check.tag("source_none") + f"book {i}" for i in range(7)]
    msgs.insert(3, plan_check.tag("sensitivity_below") + "priv A")
    msgs.append(plan_check.tag("bounds_shape") + "book last")
    msgs.append(plan_check.tag("over_budget") + "priv B")
    text = wf._replan("P", "RAW", msgs)
    lines = [ln[2:] for ln in text.splitlines() if ln.startswith("- ")]
    assert lines[:2] == ["priv A", "priv B"] and len(lines) == 2 + 5
    assert all(ln.startswith("book") for ln in lines[2:])
    monkeypatch.setattr(wf, "BOOKKEEPING_RULE_IDS", frozenset())  # A3 not landed: every message, in order
    assert len([ln for ln in wf._replan("P", "RAW", msgs).splitlines() if ln.startswith("- ")]) == len(msgs)
