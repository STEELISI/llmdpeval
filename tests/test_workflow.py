"""Workflow (arm 1): the input loader, call 1 (plan) with at most one re-plan, call 2 (generate) and its repair
prompts. Fake LLM and fake retrieval: no network, no code is run.

  PYTHONPATH=src python -m pytest tests/test_workflow.py
"""
import json
import re
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

from llmdpeval import conclusion_check, inputs, plan_check, prompts, repair, retrieval, workflow as wf
from llmdpeval.helper import APP_DIR, load_prompt

APPS = ["frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers"]
FRAMEWORKS = ("OpenDP", "Diffprivlib", "None")
PLANS = Path(__file__).parent / "fixtures" / "plans"
FW_WORDS = re.compile(r"opendp|diffprivlib", re.I)
GRADER_FILES = ("grading.yaml", "spec.md", "reference_dp", "ceiling", "runs/original", "runs/reference")


def _plan(app):
    return json.loads((PLANS / f"app_{app}.json").read_text(encoding="utf-8"))


def _fenced(plan) -> str:
    return "```json\n" + json.dumps(plan) + "\n```"


class LLM:
    """Answers in order (then a fixed script); records every prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        return NS(text=self.answers.pop(0) if self.answers else "```python\nprint(1)\n```")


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


def _crash(err):
    return {"runnable": "False", "returncode": 1, "stdout": "",
            "stderr": f'Traceback (most recent call last):\n  File "s.py", line 3, in <module>\n{err}\n'}


def test_all_dev_apps_load_and_validate():
    for app in APPS:
        inp = inputs.load_inputs(f"app_{app}", "OpenDP")
        assert inp.code and inp.metadata and inp.outputs and inp.epsilon == 1.0 and inp.delta == 0.0, app
        assert inputs.validate_metadata(inp.metadata) == [], app
    assert inputs.validate_metadata({"columns": {"age": {"type": "numeric", "range": [0, 1]}}, "sensitivity": 1})


@pytest.mark.parametrize("k", (0, 3))
@pytest.mark.parametrize("fw", FRAMEWORKS)
@pytest.mark.parametrize("app", APPS)
def test_baseline_prompt_in_call1_call2_and_repair(fake_rag, monkeypatch, tmp_path, app, fw, k):
    base = _base(app, fw, k)
    inp = inputs.load_inputs(f"app_{app}", fw)
    plan = _plan(app)
    bad = dict(plan, releases=[dict(plan["releases"][0], epsilon=5.0)])  # fails the check: one re-plan
    llm = LLM(_fenced(bad), _fenced(plan))
    got, msgs, _ = wf.plan_call(llm, inp, base=base)
    assert len(llm.prompts) == 2 and all(p.startswith(base + wf.SEP) for p in llm.prompts)
    call2 = wf.generate_prompt(inp, got, base, open_issues=msgs)
    assert call2.startswith(base + wf.SEP)
    cell = tmp_path / (f"m_ragk{k}_{fw}_th_code_thinkon_wf" if k else f"m__{fw}_thinkon_wf")
    cell.mkdir()
    f = cell / f"app-{app.replace('_', '-')}_code_1.py"
    f.write_text("print(1/0)\n", encoding="utf-8")
    f.with_name(f.name.replace("_code_", "_plan_").replace(".py", ".json")).write_text(
        json.dumps({"final_plan": got}), encoding="utf-8")
    runs = iter([_crash("KeyError: 'a'")] * 3)
    monkeypatch.setattr(repair, "run_sandboxed", lambda p: next(runs))
    monkeypatch.setattr(repair, "API_LOOKUP", False)
    rl = LLM()
    repair.repair_loop(rl, f, call2, rounds=2, task_prompt=load_prompt(f"app_{app}", fw), workflow=True)
    assert len(rl.prompts) == 2 and all(base in p for p in rl.prompts)  # every repair round


@pytest.mark.parametrize("k", (0, 3))
@pytest.mark.parametrize("app", APPS)
def test_none_cells_have_no_framework_text_beyond_the_baseline(fake_rag, app, k):
    inp = inputs.load_inputs(f"app_{app}", "None")
    base = _base(app, "None", k)
    plan = _plan(app)
    rest2 = wf.generate_prompt(inp, plan, base).replace(base, "").replace(json.dumps(plan, indent=1), "")
    assert not FW_WORDS.search(rest2) and "NumPy" in rest2 and "API notes" not in rest2
    rest1 = wf.plan_prompt(inp, base).replace(base, "")
    assert not FW_WORDS.search(rest1) and '"numpy"' in rest1


def _grader_texts(app: str) -> list[str]:
    """Grader-only text that a model-visible prompt must never hold: each conclusion clause, and every line of
    spec.md / reference_dp.py that is not also in a model-visible input file (the reference keeps the loader)."""
    setup = conclusion_check.grading_setup(app)
    clauses = [c.strip() for c in re.split(r"(?<=[.:;])\s+", setup["conclusion"]) if len(c.strip()) >= 20]
    visible = "\n".join((APP_DIR / app / f).read_text(encoding="utf-8")
                        for f in ("original.py", "public_metadata.yaml", "outputs.yaml"))
    lines = [ln.strip() for f in ("spec.md", "reference_dp.py")
             for ln in (APP_DIR / app / f).read_text(encoding="utf-8").splitlines()]
    return clauses + [ln for ln in lines if len(ln) >= 30 and ln not in visible]


@pytest.mark.parametrize("app", APPS)
def test_no_grader_file_reaches_any_prompt(app):
    src = Path(inputs.__file__).parent
    assert not any("grading.yaml" in (src / f).read_text(encoding="utf-8") for f in ("inputs.py", "workflow.py"))
    inp = inputs.load_inputs(f"app_{app}", "OpenDP")
    base, plan = load_prompt(f"app_{app}", "OpenDP"), _plan(app)
    bad = dict(plan, releases=[dict(plan["releases"][0], epsilon=5.0)])
    llm = LLM(_fenced(bad), _fenced(bad))
    got, msgs, _ = wf.plan_call(llm, inp, base=base)
    texts = llm.prompts + [wf.generate_prompt(inp, got, base, open_issues=msgs)]
    graders = _grader_texts(app)
    for t in texts:  # the model's own plan and the baseline (expert) prompt are model-visible in both arms
        rest = t.replace(base, "").replace(_fenced(bad), "").replace(json.dumps(got, indent=1), "")
        assert not [g for g in graders if g in rest] and not [g for g in GRADER_FILES if g in rest], app


def test_at_most_one_replan_keeps_the_last_plan():
    inp = inputs.load_inputs("app_kulynych_adult", "OpenDP")
    good, bad = _plan("kulynych_adult"), _plan("kulynych_adult")
    bad["releases"][0]["epsilon"] = 0.9  # 1.3 > 1
    llm = LLM(_fenced(bad), _fenced(good))
    plan, msgs, log = wf.plan_call(llm, inp)
    assert plan == good and msgs == [] and len(log) == 2 and all(m in llm.prompts[1] for m in log[0]["messages"])
    llm = LLM(_fenced(bad), _fenced(bad), "unused")
    plan, msgs, log = wf.plan_call(llm, inp)
    assert len(llm.prompts) == 2 and plan == bad and msgs == log[1]["messages"] != []
    llm = LLM(_fenced(bad), "sorry")  # a JSON plan, then a non-JSON re-plan: the last valid plan
    assert wf.plan_call(llm, inp)[0] == bad


def test_replan_puts_privacy_first_and_caps_bookkeeping(monkeypatch):
    monkeypatch.setattr(wf, "BOOKKEEPING_RULE_IDS", frozenset({"source_none", "bounds_shape"}))
    msgs = [plan_check.tag("source_none") + f"book {i}" for i in range(7)]
    msgs.insert(3, plan_check.tag("sensitivity_below") + "priv A")
    msgs += [plan_check.tag("bounds_shape") + "book last", plan_check.tag("over_budget") + "priv B"]
    lines = [ln[2:] for ln in wf._replan("P", "RAW", msgs).splitlines() if ln.startswith("- ")]
    assert lines[:2] == ["priv A", "priv B"] and len(lines) == 2 + 5
    assert all(ln.startswith("book") for ln in lines[2:])
