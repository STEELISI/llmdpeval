"""Skill agent (review-and-fix loop between generation and repair): protocol, tools, state block, step cap, accept vs
keep-v0, skill files, prompt contents, the CLI. A fake LLM only; test_run is always mocked (no code is ever run)."""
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
APPS = ["frymer_cces", "gopher_sqf", "imai_fl", "kulynych_adult", "zhang_faers"]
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


def test_unknown_tool_and_bad_args_are_bad_answers(runs, flagged):
    llm = FakeLLM(act("rm_rf"), act("sensitivity", query="count"), final(keep=True))
    _, log = agent(llm).run()
    assert [s.get("error") is not None for s in log["steps"]] == [True, True, False]


# ---- tools -----------------------------------------------------------------------------------------------------
def test_each_tool_dispatches_to_its_function(runs):
    a = agent(FakeLLM(final(keep=True)))
    code = "from diffprivlib.models import LogisticRegression\nm = LogisticRegression(epsilon=1.0, dataNorm=1.0)\n"
    flags = privacy_check.check(code, "", budget=1.0, delta_zero=True, replace_one=True)
    assert [f["rule"] for f in a.tool("check_privacy", {"code": code})["flags"]] == [f["rule"] for f in flags]
    assert [(f["line"], f["kind"], f["message"]) for f in a.tool("lint", {"code": code})["findings"]] ==         static_dp.api_lint(code)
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


def test_check_privacy_uses_task_relation_and_budget(monkeypatch, runs):
    seen = []
    monkeypatch.setattr(privacy_check, "check", lambda code, stdout=None, **kw: seen.append(kw) or [])
    agent(FakeLLM(final(keep=True))).tool("check_privacy", {})
    assert seen[-1] == {"budget": 1.0, "delta_zero": True, "replace_one": True}
    a = skill_agent.Agent(FakeLLM(final(keep=True)), "1. Neighbours differ by adding or removing one row "
                          "(add/remove).\n2. Use epsilon = 0.5.\n", V0, NAME)
    a.tool("check_privacy", {})
    assert seen[-1] == {"budget": 0.5, "delta_zero": False, "replace_one": False} and a.relation == "add-remove"


def test_check_privacy_flags_a_static_over_spend(runs):
    code = ("from diffprivlib.mechanisms import Laplace\n"
            "a = Laplace(epsilon=0.8, sensitivity=1).randomise(3)\nb = Laplace(epsilon=0.8, sensitivity=1).randomise(4)\n")
    flags = agent(FakeLLM(final(keep=True))).tool("check_privacy", {"code": code})["flags"]
    assert any(f["rule"] == "over_spend" and f["skill"] == "budget" for f in flags), flags


# ---- state block -----------------------------------------------------------------------------------------------
def test_state_block_updates_after_each_tool(runs, flagged):
    llm = FakeLLM(act("load_skill", name="group-means"), act("check_privacy", code=FIXED), act("test_run"),
                  final(keep=True))
    a = agent(llm)
    a.run()
    p = llm.prompts
    assert "relation (from the task text): replace-one" in p[0] and "budget (from the task text): epsilon = 1" in p[0]
    assert "check_privacy on v0: FAIL, 1 flag" in p[0] and "[private_denominator]" in p[0]  # v0's checks up front
    assert "skill group-means" in p[0]  # each flag names its skill
    assert "skills loaded: none" in p[0] and "steps used: 0 / 8" in p[0] and "current code: v0" in p[0]
    assert "skills loaded: group-means" in p[1] and "steps used: 1 / 8" in p[1]
    assert "check_privacy on v1: pass" in p[2] and "current code: v1" in p[2]
    assert "Your current draft (v1)" in p[2] and FIXED in p[2]
    assert "test_run on v1: pass" in p[3]
    assert skill_agent.skills()["group-means"][1] in p[3]  # a loaded skill stays in the prompt


def test_history_keeps_the_last_three_exchanges(runs, flagged):
    llm = FakeLLM(*[act("sensitivity", query_type="count", relation=f"replace-one", k=i) for i in (1, 2, 3, 4, 5)],
                  final(keep=True))
    agent(llm).run()
    last = llm.prompts[5]
    assert '"k": 5' in last and '"k": 3' in last and '"k": 2' not in last


# ---- step cap, accept vs keep-v0 -------------------------------------------------------------------------------
def test_step_cap(runs, flagged):
    llm = FakeLLM(act("check_privacy"))
    code, log = agent(llm, steps=4).run()
    assert len(llm.prompts) == 4 and len(log["steps"]) == 4
    assert code == V0 and log["decision"] == "kept_v0" and "step cap" in log["why"]
    assert skill_agent.LAST_STEP in llm.prompts[3] and skill_agent.LAST_STEP not in llm.prompts[2]


def test_accepts_a_better_final(runs, flagged):
    code, log = agent(FakeLLM(act("check_privacy", code=FIXED), final(FIXED))).run()
    assert code == FIXED and log["decision"] == "accepted", log
    assert log["final_checks"]["flags"] == 0 and log["v0_checks"]["flags"] == 1
    assert runs[-1] == FIXED  # test_run re-run on the final code before accepting


def test_final_in_a_fence_is_unwrapped(runs, flagged):
    code, log = agent(FakeLLM(final("```python\n" + FIXED + "```"))).run()
    assert code == FIXED and log["decision"] == "accepted"


def test_keep_takes_the_current_draft(runs, flagged):
    code, log = agent(FakeLLM(act("lint", code=FIXED), final(keep=True))).run()
    assert code == FIXED and log["decision"] == "accepted"


@pytest.mark.parametrize("bad, why", [
    (FIXED.replace("EPSILON = 1.0", "EPSILON = 5.0"), "guard"),  # an epsilon no flag names
    (V0 + "y = 1  # BAD\n", "worse"),  # more flags than v0
    (FIXED + "print('CRASH')\n", "worse"),  # v0 ran, the final crashes
    ("def broken(:\n", "parse"),
])
def test_keeps_v0(runs, flagged, bad, why):
    code, log = agent(FakeLLM(final(bad))).run()
    assert code == V0 and log["decision"] == "kept_v0" and why in log["why"], log


def test_guard_sees_every_flag_text_shown(runs, monkeypatch):
    monkeypatch.setattr(privacy_check, "check", lambda code, stdout=None, **kw: [
        {"rule": "over_budget", "line": 2, "detail": "2", "message": "the epsilon is over the budget"}] * ("BAD" in code))
    code, log = agent(FakeLLM(final(FIXED.replace("EPSILON = 1.0", "EPSILON = 0.5")))).run()
    assert log["decision"] == "accepted", log  # the v0 flag named epsilon, so changing it is allowed


def test_llm_failure_keeps_v0(runs, flagged):
    class Boom:
        def complete(self, prompt):
            raise RuntimeError("quota")
    code, log = agent(Boom()).run()
    assert code == V0 and log["decision"] == "agent_failed" and "quota" in log["why"]


def test_retries_429_and_503(monkeypatch):
    monkeypatch.setattr(skill_agent.time, "sleep", lambda s: None)

    class Err(Exception):
        def __init__(self, code):
            self.code = code

    class Flaky:
        def __init__(self, codes):
            self.codes = list(codes)

        def complete(self, prompt):
            if self.codes:
                raise Err(self.codes.pop(0))
            return type("R", (), {"text": "ok"})()
    assert skill_agent.complete(Flaky([429, 503]), "p") == "ok"
    with pytest.raises(Err):
        skill_agent.complete(Flaky([400]), "p")


# ---- skills and prompt -----------------------------------------------------------------------------------------
def _app_words() -> tuple[set, set]:
    from llmdpeval import inputs
    words, numbers = {w.split("_")[0] for w in APPS} | set(APPS), set()
    for app in APPS:
        meta = inputs.load_inputs(f"app_{app}", "OpenDP").metadata
        words |= set(meta["columns"])
        for c in (meta.get("counts") or []) + (meta.get("public_statistics") or []):
            if c["value"] >= 100:
                numbers |= {str(c["value"]), f"{c['value']:,}"}
    return words - {"name"}, numbers


def test_skill_files():
    files = sorted(skill_agent.SKILL_DIR.glob("*.md"))
    assert {f.stem for f in files} == SKILL_NAMES
    words, numbers = _app_words()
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
        hits = [w for w in words if re.search(rf"(?<!\w){re.escape(w)}(?!\w)", text, re.I)]
        hits += [n for n in numbers if re.search(rf"(?<![\d,]){re.escape(n)}(?![\d,])", text)]
        assert not hits, (f.name, hits)
        assert not [g for g in GRADER_MARKERS if g in text], f


def test_skill_index_one_line_per_skill():
    lines = skill_agent.skill_index().splitlines()
    assert len(lines) == len(SKILL_NAMES)
    assert {re.match(r"- ([\w-]+): \S", ln).group(1) for ln in lines} == SKILL_NAMES


def test_every_flag_rule_maps_to_a_skill():
    rules = set(privacy_check.MESSAGES) | {"over_spend"}
    assert rules <= set(skill_agent.SKILL_OF) and set(skill_agent.SKILL_OF.values()) <= SKILL_NAMES


def test_prompt_holds_the_expert_prompt_verbatim_and_the_tools(runs, flagged):
    llm = FakeLLM(final(keep=True))
    agent(llm).run()
    p = llm.prompts[0]
    assert p.startswith(TASK) and "Your previous program (v0):\n```python\n" + V0 + "```" in p
    assert skill_agent.skill_index() in p
    for tool in skill_agent.TOOLS:  # 12-03 pilot: no call syntax (Gemini MALFORMED_FUNCTION_CALL), JSON args instead
        assert f"{tool}, args {{" in p and f"{tool}(" not in p, tool
    assert "never emit a function call" in p and "```json" in p


def test_no_grader_paths_in_any_prompt(runs, flagged):
    from test_workflow import _grader_texts
    llm = FakeLLM(*[act("load_skill", name=n) for n in sorted(SKILL_NAMES)], act("check_privacy"), act("lint"),
                  act("api_lookup", name="make_laplace"), act("choose_c", eps_model=0.5),
                  act("sensitivity", query_type="mean", relation="replace-one", bounds=[0, 1], n=10),
                  act("test_run"), final(keep=True))
    agent(llm, steps=20).run()
    for p in llm.prompts:
        added = p[len(TASK):]
        assert not [g for g in GRADER_MARKERS if g in added]
        for app in APPS:
            assert not [g for g in _grader_texts(app) if g in added], app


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


def test_cli_only_glob(tmp_path, monkeypatch, runs, flagged):
    src, cell = _grid(tmp_path)
    out = tmp_path / "out"
    monkeypatch.setattr(skill_agent, "check_exec_allowed", lambda: None)
    monkeypatch.setattr(skill_agent, "kill_sandbox_user", lambda: None)
    monkeypatch.setattr(skill_agent, "agent_llm", lambda model, temp: FakeLLM(final(keep=True)))
    skill_agent.main([str(src), str(out), "--only", "*/app-y_*"])
    assert not list((out / cell).glob("*.agent.json"))


def test_cli_refuses_where_code_must_not_run(tmp_path, monkeypatch):
    src, _ = _grid(tmp_path)
    monkeypatch.setenv("LLMDPEVAL_NO_EXEC", "1")
    with pytest.raises(SystemExit):
        skill_agent.main([str(src), str(tmp_path / "out")])


def test_agent_gemini_config_disables_function_calls_and_has_room():  # 12-03 run: MALFORMED_FUNCTION_CALL, MAX_TOKENS
    cfg = skill_agent.agent_gemini_config(0.0).model_dump(exclude_none=True)  # config only: building a client calls the API
    assert str(cfg["tool_config"]["function_calling_config"]["mode"]).endswith("NONE")
    assert cfg["max_output_tokens"] == 65536 and cfg["temperature"] == 0.0
    assert str(cfg["thinking_config"]["thinking_level"]).endswith("HIGH")  # same reasoning as generation and repair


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


def test_other_runtime_errors_still_end_the_review(runs, flagged):
    class Broken(FakeLLM):
        def complete(self, prompt):
            raise RuntimeError("something else")
    code, log = agent(Broken(final(keep=True))).run()
    assert log["decision"] == "agent_failed" and code == V0
