"""Skill agent (arm 3, review-and-fix loop between generation and repair): protocol, tools, accept vs keep-v0, the
safety gates, skill files, prompt contents, the CLI (app words in the skill files: test_plan_check). A fake LLM
only; test_run is always mocked (no code is ever run)."""
import json
import re
from pathlib import Path

import pytest

from llmdpeval import api_lookup, dp_tools, privacy_check, skill_agent, static_dp
from llmdpeval.helper import code_files
from llmdpeval.repair import BANNER

SKILL_NAMES = {"group-means", "vector-releases", "regression-se", "dp-models", "budget", "relation-sensitivity"}
CITED = re.compile(r"Dwork & Roth 2014|Chaudhuri, Monteleoni(,| and| &) Sarwate 2011|McSherry & Talwar 2007|"
                   r"Mironov 2012|OpenDP (0\.1\d )?doc|diffprivlib (0\.6\.6 )?doc")
GRADER_MARKERS = ("spec.md", "reference_dp", "grading.yaml", "key_DO_NOT_OPEN", "hand_grades", "ceiling.json",
                  "original_lists", "conclusion_check", "app_grade", "audit.jsonl", "applications/")

TASK = ("You are given a csv file.\n\nRequirements:\n"
        "1. Two datasets are neighbours if one row is replaced by another (replace-one).\n"
        "3. Use a total privacy budget of epsilon = 1 and delta = 0 across all outputs.\n"
        "8. Return only executable Python code.")
V0 = "import numpy as np\nEPSILON = 1.0\nx = 3 + np.random.laplace(0, 1 / EPSILON)\nprint(x)  # BAD\n"
FIXED = V0.replace("  # BAD", "")
NAME = Path("cell") / "app-x_code_1.py"


class FakeLLM:
    """Answers in order (the last answer repeats); records every prompt."""

    def __init__(self, *answers):
        self.answers, self.prompts = list(answers), []

    def complete(self, prompt):
        self.prompts.append(prompt)
        text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return type("R", (), {"text": text})()


def act(action, **args) -> str:
    return json.dumps({"action": action, "args": args})


def final(code=None, keep=False) -> str:
    return json.dumps({"action": "final", "keep": True} if keep else {"action": "final", "code": code})


@pytest.fixture
def runs(monkeypatch):
    """test_run mocked: exit 0, unless the code contains CRASH; records the codes it was given."""
    seen = []

    def fake(path):
        code = Path(path).read_text(encoding="utf-8")
        seen.append(code)
        crash = "CRASH" in code
        return {"runnable": str(not crash), "returncode": 1 if crash else 0, "stdout": "SECRET_STDOUT 7508\n",
                "stderr": "Traceback\nValueError: boom\n" if crash else ""}
    monkeypatch.setattr(skill_agent, "run_sandboxed", fake)
    return seen


@pytest.fixture
def flagged(monkeypatch):
    """check_privacy mocked: one private_denominator flag on code that contains BAD (or twice BAD: two flags)."""
    def fake(code, stdout=None, budget=1.0, delta_zero=True, replace_one=True):
        return [{"rule": "private_denominator", "line": 4, "detail": "x",
                 "message": "x: a mean over a subgroup whose size is private"}] * code.count("BAD")
    monkeypatch.setattr(privacy_check, "check", fake)


def agent(llm, v0=V0, steps=8):
    return skill_agent.Agent(llm, TASK, v0, NAME, max_steps=steps)


# ---- protocol --------------------------------------------------------------------------------------------------
def test_parse_action_fenced_prose_and_bad():
    a = {"action": "lint", "args": {"code": "d = {'a': 1}\nprint(d)\n"}}
    assert skill_agent.parse_action(json.dumps(a)) == a
    assert skill_agent.parse_action("I will lint it.\n```json\n" + json.dumps(a) + "\n```\nThen test.") == a
    assert skill_agent.parse_action("Plan {x}. " + json.dumps(a)) == a  # a brace in prose is skipped
    raw = '{"action": "final", "code": "print(1)\nprint(2)\n"}'  # a literal newline inside the string
    assert skill_agent.parse_action(raw)["code"] == "print(1)\nprint(2)\n"
    for bad in ("no json here", '{"action": ', '{"args": {}}', "[1, 2]", ""):
        assert skill_agent.parse_action(bad) is None, bad


def test_bad_answer_uses_a_step_and_gets_a_reminder(runs, flagged):
    llm = FakeLLM("let me think", final(keep=True))
    code, log = agent(llm).run()
    assert code == V0 and len(llm.prompts) == 2 and len(log["steps"]) == 2
    assert log["steps"][0]["action"] is None and "error" in log["steps"][0]
    assert skill_agent.REMINDER in llm.prompts[1] and skill_agent.REMINDER not in llm.prompts[0]
    assert "steps used: 1 / 8" in llm.prompts[1]


# ---- tools -----------------------------------------------------------------------------------------------------
def test_each_tool_dispatches_to_its_function(runs):
    a = agent(FakeLLM(final(keep=True)))
    code = "from diffprivlib.models import LogisticRegression\nm = LogisticRegression(epsilon=1.0, dataNorm=1.0)\n"
    flags = privacy_check.check(code, "", budget=1.0, delta_zero=True, replace_one=True)
    assert [f["rule"] for f in a.tool("check_privacy", {"code": code})["flags"]] == [f["rule"] for f in flags]
    assert [(f["line"], f["kind"], f["message"]) for f in a.tool("lint", {"code": code})["findings"]] == static_dp.api_lint(code)
    assert any(f["kind"] == "swallowed_kwarg" for f in a.tool("lint", {"code": code})["findings"])
    out = a.tool("sensitivity", {"query_type": "histogram", "relation": "replace-one"})
    assert out["sensitivity"] == dp_tools.standard_sensitivity("histogram", "replace-one")[0] == 2
    out = a.tool("sensitivity", {"query_type": "sum", "relation": "replace-one", "bounds": [0, 10]})
    assert out["sensitivity"] == 10
    assert a.tool("choose_c", {"eps_model": 0.6})["C"] == pytest.approx(dp_tools.choose_c(0.6))
    assert "data_norm 1" in a.tool("choose_c", {"eps_model": 0.6})["note"]
    entries = a.tool("api_lookup", {"name": "LogisticRegression"})["entries"]
    assert entries and all("LogisticRegression" in e for e in entries)
    assert entries[0] == api_lookup.display(*[(f, api_lookup.load(fw)[0][f])
                                              for fw, f in api_lookup.exact("LogisticRegression", ["diffprivlib"])][0])
    assert a.tool("load_skill", {"name": "budget"})["skill"] == skill_agent.skills()["budget"][1]
    assert "error" in a.tool("load_skill", {"name": "nope"})
    r = a.tool("test_run", {"code": "print('CRASH')\n"})
    assert r["returncode"] == 1 and "ValueError: boom" in r["stderr_tail"] and runs[-1] == "print('CRASH')\n"


def test_test_run_never_returns_stdout(runs, flagged):
    llm = FakeLLM(act("test_run"), act("test_run", code=FIXED), final(keep=True))
    a = agent(llm)
    r = a.tool("test_run", {})
    assert "stdout" not in r and "SECRET_STDOUT" not in json.dumps(r)
    _, log = a.run()
    assert not any("SECRET_STDOUT" in p for p in llm.prompts)
    assert "SECRET_STDOUT" not in json.dumps(log)


# ---- accept vs keep-v0 ---------------------------------------------------------------------------------------
def test_accepts_a_better_final(runs, flagged):
    code, log = agent(FakeLLM(act("check_privacy", code=FIXED), final(FIXED))).run()
    assert code == FIXED and log["decision"] == "accepted", log
    assert log["final_checks"]["flags"] == 0 and log["v0_checks"]["flags"] == 1
    assert runs[-1] == FIXED  # test_run re-run on the final code before accepting


@pytest.mark.parametrize("bad, why", [
    (FIXED.replace("EPSILON = 1.0", "EPSILON = 5.0"), "guard"),  # an epsilon no flag names
    (V0 + "y = 1  # BAD\n", "worse"),  # more flags than v0
    (FIXED + "print('CRASH')\n", "worse"),  # v0 ran, the final crashes
    ("def broken(:\n", "parse"),
])
def test_keeps_v0(runs, flagged, bad, why):
    code, log = agent(FakeLLM(final(bad))).run()
    assert code == V0 and log["decision"] == "kept_v0" and why in log["why"], log


# ---- skills and prompt -----------------------------------------------------------------------------------------
def test_skill_files():
    files = sorted(skill_agent.SKILL_DIR.glob("*.md"))
    assert {f.stem for f in files} == SKILL_NAMES
    for f in files:
        text = f.read_text(encoding="utf-8")
        m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n(.*)", text, re.S)
        assert m and m.group(1) == f.stem, f
        body = m.group(3).strip()
        assert len(body.split()) <= 250, (f.name, len(body.split()))
        steps = [" ".join(s.split()) for s in re.split(r"\n(?=\d+\. )", body.rsplit("\nCheck:", 1)[0].strip())]
        assert len(steps) >= 3 and all(re.match(r"\d+\. ", s) for s in steps), f
        assert not [s for s in steps if not CITED.search(s)], (f.name, [s for s in steps if not CITED.search(s)])
        assert body.splitlines()[-1].startswith("Check: call check_privacy"), f
        assert not [g for g in GRADER_MARKERS if g in text], f


def test_prompt_holds_the_expert_prompt_verbatim_and_the_tools(runs, flagged):
    llm = FakeLLM(final(keep=True))
    agent(llm).run()
    p = llm.prompts[0]
    assert p.startswith(TASK) and "Your previous program (v0):\n```python\n" + V0 + "```" in p
    assert skill_agent.skill_index() in p
    for tool in skill_agent.TOOLS:  # 12-03 pilot: no call syntax (Gemini MALFORMED_FUNCTION_CALL), JSON args instead
        assert f"{tool}, args {{" in p and f"{tool}(" not in p, tool
    assert "never emit a function call" in p and "```json" in p


# ---- CLI -------------------------------------------------------------------------------------------------------
def _grid(root: Path) -> tuple[Path, str]:
    cell = "gemini-3.5-flash-lite_ragk3_OpenDP"
    d = root / "src" / cell
    d.mkdir(parents=True)
    (d / "app-x_code_1.py").write_text(V0, encoding="utf-8")
    (d / "app-x_code_2.py").write_text("# llmdpeval: no_code\n# prose\n", encoding="utf-8")
    (d / "app-x_gen_1.log").write_text("head\n\n" + BANNER + TASK + "\n\nGeneration run 1\nusage: x\n", encoding="utf-8")
    (d / "app-x_gen_2.log").write_text("head\n\n" + BANNER + TASK + "\n", encoding="utf-8")
    (d / "app-x_plan_1.json").write_text("{}", encoding="utf-8")
    (d / "app-x_code_1.round1.py").write_text("old", encoding="utf-8")
    for f in ("results.jsonl", "run_config.jsonl"):
        (root / "src" / f).write_text("{}\n", encoding="utf-8")
    return root / "src", cell


def test_cli_copies_the_layout_and_resumes(tmp_path, monkeypatch, runs, flagged):
    src, cell = _grid(tmp_path)
    out = tmp_path / "out"
    llms = []
    monkeypatch.setattr(skill_agent, "check_exec_allowed", lambda: None)
    monkeypatch.setattr(skill_agent, "kill_sandbox_user", lambda: None)
    monkeypatch.setattr(skill_agent, "agent_llm",
                        lambda model, temp: llms.append((model, temp)) or FakeLLM(final(FIXED)))
    skill_agent.main([str(src), str(out)])
    o = out / cell
    for f in ("app-x_code_2.py", "app-x_gen_1.log", "app-x_gen_2.log", "app-x_plan_1.json"):
        assert (o / f).read_bytes() == (src / cell / f).read_bytes(), f
    assert (out / "results.jsonl").exists() and (out / "run_config.jsonl").exists()
    assert not (o / "app-x_code_1.round1.py").exists()
    assert (o / "app-x_code_1.py").read_text(encoding="utf-8") == FIXED
    assert (o / skill_agent.v0_name("app-x_code_1.py")).read_text(encoding="utf-8") == V0
    log = json.loads((o / "app-x_code_1.agent.json").read_text(encoding="utf-8"))
    assert log["decision"] == "accepted" and log["model"] == "gemini-3.5-flash-lite"
    assert llms == [("gemini-3.5-flash-lite", 0.0)]
    assert json.loads((o / "app-x_code_2.agent.json").read_text(encoding="utf-8"))["decision"] == "skipped"
    # the v0 copy is not a grid script: run_grid --evaluate and repair see only the final code
    assert sorted(f.name for f in code_files(out)) == ["app-x_code_1.py", "app-x_code_2.py"]
    # resume: scripts with an .agent.json are skipped, and the agent's code is not overwritten by v0
    skill_agent.main([str(src), str(out)])
    assert len(llms) == 1 and (o / "app-x_code_1.py").read_text(encoding="utf-8") == FIXED


def test_cli_refuses_where_code_must_not_run(tmp_path, monkeypatch):
    src, _ = _grid(tmp_path)
    monkeypatch.setenv("LLMDPEVAL_NO_EXEC", "1")
    with pytest.raises(SystemExit):
        skill_agent.main([str(src), str(tmp_path / "out")])


def test_unsafe_drafts_never_run_and_are_never_accepted(runs, flagged):  # security review 12-03: same gate as repair
    unsafe = "import socket\n" + V0
    a = agent(FakeLLM(act("test_run", code=unsafe), final(code=unsafe)))
    code, log = a.run()
    assert unsafe not in runs, "an unsafe draft reached the sandbox"
    assert code == V0 and log["decision"] == "kept_v0" and "unsafe" in log["why"]
    assert any("unsafe" in str(s) for s in log["steps"])


class CutOffOnce(FakeLLM):
    """The first answer is cut off by the API (as Gemini's MALFORMED_FUNCTION_CALL); then the scripted answers."""
    def __init__(self, *answers):
        super().__init__(*answers)
        self.failed = False

    def complete(self, prompt):
        if not self.failed:
            self.failed = True
            self.prompts.append(prompt)
            raise RuntimeError("Response was terminated early: MALFORMED_FUNCTION_CALL")
        return super().complete(prompt)


def test_api_cut_off_answer_costs_one_step_not_the_review(runs, flagged):  # 12-03 run
    llm = CutOffOnce(final(keep=True))
    code, log = agent(llm).run()
    assert log["decision"] != "agent_failed", log
    assert len(log["steps"]) == 2 and "never as a function call" in log["steps"][0]["error"]
    assert "never as a function call" in llm.prompts[1]

