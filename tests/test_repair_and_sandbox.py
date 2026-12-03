"""Checks of repair (task prompt, failure restore), no-code grading, per-run sandbox cleanup, killed generations on
resume, robust app grading, code-fence choice, the AST unsafe check, the fields query and the hash helper.
Plain asserts, no LLM, no network.

  PYTHONPATH=src python -m pytest tests/test_repair_and_sandbox.py
"""
import argparse
import csv
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from llmdpeval import app_grade, grade, privacy_check, repair, retrieval, run_grid, sandbox
from llmdpeval.helper import APP_DIR, NO_CODE, PIPELINE_CONFIG, load_prompt, response_to_code
from llmdpeval.prompts import PROMPT_TEMPLATES, task_prompt_of

# A context that mentions what the outlines mention: replace-one, delta = 0, another epsilon.
CONTEXT = ("[Context 1] Count\nUnder replace-one (the number of rows is public) the sensitivity is 2.\n"
           "    - epsilon = 0.5\nUse delta = 0 throughout.\n")


# ---- repair reads the budget, delta and relation from the task prompt ----------------------------------------
def test_task_prompt_of_guided_and_plain():
    for task in ("stat_count", "app_gopher_sqf"):
        tp = load_prompt(task, "OpenDP")
        for template in PROMPT_TEMPLATES.values():
            assert task_prompt_of(template.format(prompt=tp, context=CONTEXT)) == tp
        assert task_prompt_of(tp) == tp  # no template: the prompt is the task prompt


def test_repair_uses_task_prompt_relation(monkeypatch):
    seen = []
    real = privacy_check.check

    def spy(code, stdout=None, **kw):
        seen.append(kw)
        return real(code, stdout, **kw)
    monkeypatch.setattr(privacy_check, "check", spy)
    toy = load_prompt("stat_count", "OpenDP")
    app = load_prompt("app_gopher_sqf", "OpenDP")
    for tp, want_replace_one, want_delta_zero in ((toy, False, False), (app, True, True)):
        final = PROMPT_TEMPLATES["guided"].format(prompt=tp, context=CONTEXT)
        with tempfile.TemporaryDirectory() as d:
            f = Path(d) / "stat-count_code_1.py"
            f.write_text("print('Epsilon spent: 1.0')\n")
            seen.clear()
            repair.repair_loop(None, f, final, rounds=0)  # extracted from the final prompt
            assert seen[-1] == {"budget": 1.0, "delta_zero": want_delta_zero, "replace_one": want_replace_one}
            seen.clear()
            repair.repair_loop(None, f, final, rounds=0, task_prompt=tp)  # passed explicitly
            assert seen[-1]["replace_one"] is want_replace_one
    # the guided template's "(the number of rows is public)" must not count as replace-one
    assert not repair.REPLACE_ONE.search(PROMPT_TEMPLATES["guided"].format(prompt=toy, context=CONTEXT))


def test_privacy_problem_budget_from_task_prompt():
    toy = load_prompt("stat_count", "OpenDP")
    final = PROMPT_TEMPLATES["guided"].format(prompt=toy, context="    - epsilon = 0.5\n")
    assert repair.privacy_problem(toy, "Epsilon spent: 1.0\n", final) is None
    # the guided template asks for epsilon to be printed; the toy task prompt alone does not
    assert "no value labelled as epsilon" in repair.privacy_problem(toy, "count 7510\n", final)
    assert repair.privacy_problem(toy, "count 7510\n") is None


def test_select_jobs_toy_task_is_add_remove():
    # add/remove calibration (d_in=1) is a flaw under replace-one only; the toy prompts are add/remove
    code = ("import opendp.prelude as dp\n"
            "scale = dp.binary_search_param(lambda s: hist >> dp.m.then_laplace(s), d_in=1, d_out=0.5)\n")
    with tempfile.TemporaryDirectory() as d:
        src = Path(d)
        cell = src / "gemma4-latest_ragk3_None_th_code_thinkon"
        cell.mkdir()
        (cell / "selection-topk_code_1.py").write_text(code)
        (src / "results.jsonl").write_text(json.dumps(
            {"code_file": str(cell / "selection-topk_code_1.py"), "runnable": "True", "stdout": "x\n"}) + "\n")
        task_prompt = load_prompt("selection_topk", "None")
        rules = lambda flags: {f["rule"] for f in flags}
        assert "add_remove_calibration" in rules(privacy_check.check(code, "x\n", replace_one=True))
        assert "add_remove_calibration" not in rules(repair.static_problems(task_prompt, code, "x\n"))
        assert bool(repair.select_jobs(src)[1]) == bool(repair.static_problems(task_prompt, code, "x\n"))


def test_repair_failure_restores_last_executed_round():
    class Boom:
        def complete(self, prompt):
            raise TimeoutError("api timeout")
    with tempfile.TemporaryDirectory() as d:
        f = Path(d) / "stat-count_code_1.py"
        f.write_text("print(1/0)\n")
        log = repair.repair_loop(Boom(), f, "PROMPT", rounds=2)
        assert [x["status"] for x in log] == ["error", "repair_failed"], log
        assert log[-1]["restored"] == "stat-count_code_1.round0.py" and log[-1]["runnable"] is False
        assert "TimeoutError" in log[-1]["error"] and f.read_text() == "print(1/0)\n"
        assert json.loads(f.with_suffix(".repair.json").read_text())[-1]["status"] == "repair_failed"


# ---- no-code answers grade N ------------------------------------------------------------------------------------
def test_table_grades_no_code_as_n():
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = "gemma4-latest_ragk3_OpenDP_th_code"
        (grid / cell).mkdir()
        (grid / cell / "stat-count_code_1.py").write_text(NO_CODE + "\n")
        (grid / "hand_grades.csv").write_text("cell,task,run,grade,reason\n")
        (grid / "results.jsonl").write_text(json.dumps(
            {"code_file": f"{cell}/stat-count_code_1.py", "runnable": "False", "returncode": None, "stdout": "",
             "stderr": "no_code: the answer contained no code", "status": "no_code"}) + "\n")
        grade.table(grid, 1, "hand_grades.csv", None, ["stat-count"])
        rows = list(csv.DictReader((grid / "grades.csv").open(encoding="utf-8")))
        assert [r["grade"] for r in rows] == ["N"], rows


def test_median_keeps_p(monkeypatch):
    monkeypatch.setattr(grade, "check_exec_allowed", lambda: None)
    monkeypatch.setattr(grade, "run_sandboxed", lambda p: {"returncode": 0, "stdout": "DP count: 7600\n"})
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = "gemma4-latest_ragk3_OpenDP_th_code"
        (grid / cell).mkdir()
        (grid / cell / "stat-count_code_1.py").write_text("print('DP count: 7600')\n")
        (grid / "hand_grades.csv").write_text(f"cell,task,run,grade,reason\n{cell},stat-count,1,P,eps printed 0\n")
        grade.median(grid, 4, 1)
        row = next(csv.DictReader((grid / "hand_grades_median.csv").open(encoding="utf-8")))
        assert row["grade"] == "P" and "not useful on the median" in row["reason"], row


# ---- sandbox: per-run process group, private scratch, end-of-pass kill -------------------------------------------
def test_sandbox_command_construction():
    cmd, env = sandbox.command(Path("s.py"), Path("/tmp/x"), 4, user=None)
    assert cmd[0] == sys.executable and cmd[-1] == "." and "sudo" not in cmd  # local: unchanged
    cmd, env = sandbox.command(Path("s.py"), Path("/tmp/x"), 4, user="dpsandbox")
    assert cmd[:4] == ["sudo", "-n", "-u", "dpsandbox"] and f"--as={4 * 2**30}" in cmd and env["HOME"] == str(Path("/tmp/x"))
    assert sandbox.kill_group_command("dpsandbox", 4242) == ["sudo", "-n", "-u", "dpsandbox", "kill", "-KILL", "--",
                                                              "-4242"]
    assert sandbox.kill_user_command("dpsandbox") == ["sudo", "-n", "pkill", "-KILL", "-u", "dpsandbox"]
    assert sandbox.scratch_owner_commands("dpsandbox", Path("/tmp/s")) == [
        ["sudo", "-n", "chown", "-R", "dpsandbox:", str(Path("/tmp/s"))], ["sudo", "-n", "chmod", "700", str(Path("/tmp/s"))]]


def test_run_in_group_kills_group_after_exit_and_timeout(monkeypatch):
    calls = []
    real_run = subprocess.run
    monkeypatch.setattr(sandbox, "SANDBOX_USER", "dpsandbox")
    monkeypatch.setattr(sandbox.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) if cmd[0] == "sudo" else real_run(cmd, **kw))
    with tempfile.TemporaryDirectory() as d:
        rc, out, err = sandbox._run_in_group([sys.executable, "-c", "print('hi')"], Path(d), None, 60)
        assert (rc, out.strip()) == (0, "hi") and calls[-1][:6] == ["sudo", "-n", "-u", "dpsandbox", "kill", "-KILL"]
        rc, out, err = sandbox._run_in_group([sys.executable, "-c", "import time; time.sleep(30)"], Path(d), None, 1)
        assert rc is None and calls[-1][4:6] == ["kill", "-KILL"] and len(calls) == 2


def test_kill_sandbox_user_only_with_sandbox_user(monkeypatch):
    calls = []
    monkeypatch.setattr(sandbox.subprocess, "run", lambda cmd, **kw: calls.append(cmd))
    monkeypatch.setattr(sandbox, "SANDBOX_USER", None)
    sandbox.kill_sandbox_user()
    assert calls == []
    monkeypatch.setattr(sandbox, "SANDBOX_USER", "dpsandbox")
    sandbox.kill_sandbox_user()
    assert calls == [["sudo", "-n", "pkill", "-KILL", "-u", "dpsandbox"]]


# ---- a generation killed by the hard cap is marked and not regenerated ---------------------------------------
def test_killed_generation_marked_and_not_regenerated(monkeypatch):
    started = []

    class KilledPopen:  # saved code (e.g. mid-repair), then held past the hard cap
        def __init__(self, command, **kw):
            started.append(command)
            out_dir = Path(command[command.index("--output-dir") + 1])
            (out_dir / "stat-count_code_1.py").write_text("print(1)\n")
            self.pid, self.calls = 1, 0

        def wait(self, timeout=None):
            self.calls += 1
            if self.calls == 1:
                raise subprocess.TimeoutExpired("gen", timeout)
            return -9
    monkeypatch.setattr(run_grid.subprocess, "Popen", KilledPopen)
    monkeypatch.setattr(run_grid.subprocess, "run", lambda *a, **kw: None)
    monkeypatch.setattr(run_grid.os, "killpg", lambda *a: None, raising=False)
    o = argparse.Namespace(template="guided", theory=True, code=True, holdout=False, repair=2, think="on",
                           reask=False, hard_cap=1)
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = run_grid.cell_dir(grid, "gemma4:latest", "OpenDP", 3, o)
        cell.mkdir(parents=True)
        (cell / "stat-count_code_1.round1.py").write_text("stale\n")  # left by an earlier unfinished attempt
        run_grid.generate(grid, "gemma4:latest", "OpenDP", 3, "stat_count", 1, o)
        assert (cell / "stat-count_code_1.timeout").exists() and (cell / "stat-count_code_1.py").exists()
        assert not (cell / "stat-count_code_1.round1.py").exists()
        run_grid.generate(grid, "gemma4:latest", "OpenDP", 3, "stat_count", 1, o)  # resume: nothing to do
        assert len(started) == 1


def test_frozen_defaults_generate_without_exec():
    assert PIPELINE_CONFIG["repair"] == 0  # run_grid only calls check_exec_allowed for --evaluate or --repair
    assert PIPELINE_CONFIG["conditions"] == ["None", "Diffprivlib", "OpenDP", "None-rag-k3", "Diffprivlib-rag-k3",
                                             "OpenDP-rag-k3"]
    assert all(c in run_grid.CONDITIONS for c in PIPELINE_CONFIG["conditions"])


# ---- app grading never aborts on an unexpected output shape --------------------------------------------------
def ceiling(app):
    return json.loads((APP_DIR / app / "runs" / "ceiling.json").read_text(encoding="utf-8"))


def test_app_grade_odd_shapes():
    f = ceiling("frymer_cces")
    obj = {"dp_union_coef": {"model1": -0.062}, "dp_union_se": 0.005,  # SE not a dict
           "dp_union_p": {"model1": 1e-29, "model2": 0.9, "model3": 0.99},
           "dp_group_means": {"diff": -0.057}, "dp_diff_p": 1e-20}
    assert app_grade.frymer(obj, f)[0] == "keeps"
    z = ceiling("zhang_faers")
    otop = privacy_check.final_json((APP_DIR / "zhang_faers" / "runs" / "original_run.txt").read_text())["top100"]
    odd = {"dp_significant": [], "dp_top100": otop[:65],
           "true_original_significant": list(range(z["true"]["n_significant"])), "true_original_top100": 5}
    # no crash on odd shapes; with the grader's original list on disk the empty significant set loses
    assert app_grade.zhang(odd, z, APP_DIR / "zhang_faers")[0] in ("keeps", "loses")
    im = ceiling("imai_fl")
    assert app_grade.imai({"dp_table1": [1], "dp_table2": "x"}, im)[0] == "unparseable"
    assert app_grade.utility(APP_DIR / "gopher_sqf", [1, 2])[0] == "unparseable"


def test_app_grade_grid_survives_a_bad_row(monkeypatch):
    def boom(app, obj):
        raise TypeError("unexpected shape")
    monkeypatch.setattr(app_grade, "utility", boom)
    with tempfile.TemporaryDirectory() as d:
        grid = Path(d)
        cell = grid / "qwen3.6-27b_ragk3_Diffprivlib_th_code_thinkon"
        cell.mkdir()
        (cell / "app-gopher-sqf_code_1.py").write_text("print(1)\n")
        (grid / "results.jsonl").write_text(json.dumps(
            {"code_file": str(cell / "app-gopher-sqf_code_1.py"), "runnable": "True", "stdout": "{}\n"}) + "\n")
        rows = app_grade.grade_grid(grid, None, grid / "app_grades.csv")
        assert rows[0]["utility"] == "unparseable" and "TypeError" in rows[0]["utility_detail"]


# ---- fences, unsafe check, fields query, hashing ------------------------------------------------------------------------------------
def test_response_to_code_prefers_python_fence():
    assert response_to_code("```bash\npip install opendp\n```\nthen\n```python\nprint(1)\n```") == "print(1)\n"
    assert response_to_code("```text\nnotes\n```\n```\nx = 1\n```") == "x = 1\n"
    assert response_to_code("```sh\nls\n```") == "ls\n"


def test_is_unsafe_on_ast():
    unsafe = ["import subprocess", "from socket import socket", "import os\nos.system('x')", "import os as o\no.popen('x')",
              "from os import remove", "import os\nos.rename('a', 'b')", "from pathlib import Path\nPath('a').unlink()",
              "import shutil", "import requests", "import urllib.request", "import http.client",
              "__import__('subprocess')", "import importlib\nimportlib.import_module('socket')"]
    safe = ["# do not use subprocess or os.remove here\nprint(1)", "x = 'socket requests urllib'\nprint(x)",
            "import os\nprint(os.path.join('a', 'b'))", "xs = [1, 2]\nxs.remove(1)"]
    assert [c for c in unsafe if not sandbox.is_unsafe(c)] == []
    assert [c for c in safe if sandbox.is_unsafe(c)] == []
    assert sandbox.is_unsafe("import subprocess\ndef (")  # does not parse: regex fallback


def test_fields_query_keeps_bullets():
    q = retrieval.make_query(load_prompt("ml_regression", "OpenDP"), "fields")
    assert "- epsilon = 1" in q and "- bounds_x = (1500.0, 5500.0)" in q and "DP framework: OpenDP" in q
    q = retrieval.make_query(load_prompt("stat_count", "OpenDP"), "fields")
    assert "epsilon = 1" in q and "- " not in q


def test_hash_helper_keeps_values():
    from llmdpeval.helper import lf_hash
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "a.txt"
        p.write_bytes(b"x\r\ny\n")
        import hashlib
        assert run_grid.file_hash(p) == hashlib.sha256(b"x\ny\n").hexdigest()[:16]
        assert lf_hash([p], Path(d)) == hashlib.sha256(b"a.txtx\ny\n").hexdigest()[:16]


def test_empty_answer_is_no_code():
    from llmdpeval.helper import NO_CODE, code_status, response_to_code
    for answer in ("", "\r\n", "```python\n```"):
        assert code_status(response_to_code(answer)) == "no_code", repr(answer)


def test_halved_histogram_epsilon_not_flagged():
    from llmdpeval import privacy_check
    base = "from diffprivlib import tools\nimport numpy as np\nx = np.zeros(10)\n"
    halved = [base + "h, _ = tools.histogram(x, epsilon=1.0 / 2, bins=3, range=(0, 3))\n",
              base + "e = 0.4 / (2 * 6)\nh, _ = tools.histogram(x, epsilon=e, bins=3, range=(0, 3))\n"]
    full = base + "h, _ = tools.histogram(x, epsilon=1.0, bins=3, range=(0, 3))\n"
    rule = lambda code: [f for f in privacy_check.check(code, replace_one=True) if f["rule"] == "add_remove_calibration"]
    assert all(not rule(c) for c in halved)
    assert rule(full)


def test_seeded_noise_flagged_only_on_dp_noise():
    from llmdpeval import privacy_check
    rule = lambda code: [f for f in privacy_check.check(code) if f["rule"] == "seeded_noise"]
    # a seeded generator counts when its draws reach a release (rubric rule 12); a global seed always counts
    assert rule("import numpy as np\nnp.random.seed(0)\n")
    assert rule("import numpy as np\nrng = np.random.default_rng(42)\ndp = n + rng.laplace(0, 1)\n")
    assert not rule("import numpy as np\nrng = np.random.default_rng(42)\n")
    assert not rule("import numpy as np\nnp.random.seed()\n")
    assert rule("from diffprivlib.models import LogisticRegression\nm = LogisticRegression(random_state=1)\n")
    assert rule("import diffprivlib as dp\nh = dp.tools.histogram([1], epsilon=1, random_state=7)\n")
    assert not rule("import numpy as np\nrng = np.random.default_rng()\n")
    assert not rule("from sklearn.model_selection import train_test_split\nx = train_test_split([1, 2], random_state=0)\n")
    assert not rule("from diffprivlib.models import LogisticRegression\nm = LogisticRegression(random_state=None)\n")


def test_hydrogen_waits_out_one_overload(monkeypatch):
    from google.genai.errors import ServerError
    from llama_index.llms.google_genai import GoogleGenAI
    from llmdpeval import helper
    calls = []

    def fake_complete(self, prompt, formatted=False, **kwargs):
        calls.append(prompt)
        if len(calls) == 1:
            raise ServerError(503, {"error": {"code": 503, "status": "UNAVAILABLE"}})
        return helper.CompletionResponse(text="ok")

    monkeypatch.setattr(GoogleGenAI, "complete", fake_complete)
    monkeypatch.setattr(helper, "OVERLOAD_WAIT_S", 0)
    llm = helper.PatientGoogleGenAI.model_construct(model="gemini-4-hydrogen")
    assert llm.complete("p").text == "ok" and len(calls) == 2
    calls.clear()

    def server_error(self, prompt, formatted=False, **kwargs):
        calls.append(prompt)
        raise ServerError(500, {"error": {"code": 500}})

    monkeypatch.setattr(GoogleGenAI, "complete", server_error)
    try:
        llm.complete("p")
        raise AssertionError("a 500 must not be retried")
    except ServerError:
        assert len(calls) == 1


def test_api_lookup_only_with_flag(monkeypatch):
    from llmdpeval import api_lookup
    api_lookup.selftest()
    err = "ImportError: cannot import name 'laplace' from 'diffprivlib.tools' (/x/__init__.py)"
    monkeypatch.setattr(repair, "API_LOOKUP", False)
    assert "diffprivlib.mechanisms.Laplace(" not in repair.repair_prompt("P", "import diffprivlib\n", err)
    monkeypatch.setattr(repair, "API_LOOKUP", True)
    assert "diffprivlib.mechanisms.Laplace(" in repair.repair_prompt("P", "import diffprivlib\n", err)


def test_lint_only_with_flag(monkeypatch):  # 12-02: static_dp.api_lint named 16 of 31 final workflow crashes
    code = "from diffprivlib.mechanisms import Laplace\nm = Laplace(epsilon=1, sensitivity=1, accountant=None)\n"
    err = "TypeError: Laplace.__init__() got an unexpected keyword argument 'accountant'"
    monkeypatch.setattr(repair, "LINT", False)
    assert "Static API check" not in repair.repair_prompt("P", code, err)
    monkeypatch.setattr(repair, "LINT", True)
    p = repair.repair_prompt("P", code, err)
    assert "Static API check" in p and "accountant" in p.split("Static API check", 1)[1]
    assert "Static API check" not in repair.repair_prompt("P", "x = 1\n", "ValueError: x")  # nothing found: no block


def test_parallel_repair_runs_one_model_at_a_time(monkeypatch, tmp_path):
    """With workers > 1, scripts of one model run in parallel, but the next model starts only after the last one."""
    import threading
    import time
    cells = ["qwen3.6-27b_ragk3_OpenDP_th_code_thinkon", "granite4.2-30b_ragk3_OpenDP_th_code_thinkon"]
    jobs = {(c, f"app-gopher-sqf_code_{r}.py") for c in cells for r in (1, 2, 3)}
    for c, n in jobs:
        (tmp_path / c).mkdir(exist_ok=True)
        (tmp_path / c / n).write_text("x = 1\n", encoding="utf-8")
    monkeypatch.setattr(repair, "check_exec_allowed", lambda: None)
    monkeypatch.setattr(repair, "select_jobs", lambda src: (jobs, set()))
    monkeypatch.setattr("llmdpeval.helper.keep_awake", lambda: None)
    monkeypatch.setattr("llmdpeval.rag.load_index", lambda *a, **k: None)
    monkeypatch.setattr(repair, "cached_llm", lambda *a, **k: None)
    monkeypatch.setattr(repair, "logged_prompt", lambda path: "p")
    monkeypatch.setattr(repair, "kill_sandbox_user", lambda: None)
    active, seen, lock = set(), [], threading.Lock()

    def fake_loop(llm, code_file, prompt, rounds, task_prompt):
        model = code_file.parent.name.split("_")[0]
        with lock:
            active.add(model)
            seen.append(set(active))
        time.sleep(0.05)
        with lock:
            active.discard(model)
        return [{"status": "ok"}]

    monkeypatch.setattr(repair, "repair_loop", fake_loop)
    repair.repair_grid(tmp_path, tmp_path / "out", 2, workers=3)
    assert all(len(s) == 1 for s in seen) and len(seen) == 6


def test_repair_grid_with_workers_repairs_hosted_scripts(monkeypatch, tmp_path):
    """End to end through repair_grid (threaded): each selected script gets a .repair.json and a progress line."""
    cells = ["gpt-5-mini__OpenDP_thinkon", "gemini-3.5-flash-lite__OpenDP_thinkon"]
    src = tmp_path / "src"
    for cell in cells:
        (src / cell).mkdir(parents=True)
        (src / cell / "stat-count_code_1.py").write_text("raise ValueError('broken')\n", encoding="utf-8")

    class FakeLLM:
        def complete(self, prompt):
            return type("R", (), {"text": "```python\nprint('fixed')\n```"})()

    monkeypatch.setattr(repair, "check_exec_allowed", lambda: None)
    monkeypatch.setattr(repair, "select_jobs", lambda s: ({(c, "stat-count_code_1.py") for c in cells}, set()))
    monkeypatch.setattr("llmdpeval.helper.keep_awake", lambda: None)
    monkeypatch.setattr("llmdpeval.helper.build_llm", lambda model, temp: FakeLLM())
    monkeypatch.setattr("llmdpeval.rag.load_index", lambda *a, **k: None)
    monkeypatch.setattr(repair, "kill_sandbox_user", lambda: None)
    repair.repair_grid(src, tmp_path / "out", 1, workers=2)
    for cell in cells:
        log = json.loads((tmp_path / "out" / cell / "stat-count_code_1.repair.json").read_text(encoding="utf-8"))
        assert log[0]["status"] == "error" and log[-1]["status"] == "ok", log


def test_azure_retries_rate_limit(monkeypatch):
    import io
    import urllib.error
    from llmdpeval import helper
    calls = []

    def fake_urlopen(req, timeout=None):
        calls.append(req)
        if len(calls) == 1:
            raise urllib.error.HTTPError(req.full_url, 429, "Too Many Requests", {}, None)
        body = {"status": "completed", "output": [{"type": "message", "content": [{"type": "output_text", "text": "ok"}]}]}
        return io.BytesIO(json.dumps(body).encode())

    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.invalid")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test")
    monkeypatch.setattr(helper.urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(helper.time, "sleep", lambda s: None)
    llm = helper.AzureResponsesLLM(model="gpt-5-mini")
    assert llm.complete("p").text == "ok" and len(calls) == 2


# ---- task 8: the add/remove rule on vector metrics, code_vs_plan and the plan's relation in workflow cells -----
def _ar(code):
    return [f for f in privacy_check.check(code, replace_one=True) if f["rule"] == "add_remove_calibration"]


def test_add_remove_not_on_vector_metrics():  # step 0 item 2: d_in of an absolute/L1/L2 metric is a sensitivity
    pad = "x = 1\n" * 8  # beyond the old 6-line window
    absolute = ("import opendp.prelude as dp\n"
                "meas = dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), 20.0)\n"
                + pad + "eps = meas.map(1.0)\n")
    assert not _ar(absolute)
    named = ("import opendp.prelude as dp\nmet = dp.l1_distance(T=float)\n"
             "dom = dp.vector_domain(dp.atom_domain(T=float))\n" + pad
             + "meas = dp.m.make_laplace(dom, met, 2.0)\n" + pad + "eps = meas.map(1)\n")
    assert not _ar(named)
    search = ("import opendp.prelude as dp\n" + pad + "s = dp.binary_search_param(lambda s: dp.m.make_laplace("
              "dp.atom_domain(T=float), dp.absolute_distance(T=float), s), d_in=1, d_out=0.5)\n")
    assert not _ar(search)
    sym = ("import opendp.prelude as dp\ndom = dp.vector_domain(dp.atom_domain(T=float))\n"
           "met = dp.symmetric_distance()\n" + pad + "meas = dp.m.make_base_laplace(dom, met, scale=2.0)\n"
           + pad + "eps = meas.map(1)\n")
    assert [f["detail"] for f in _ar(sym)] == [".map(1)"]
    chain = ("import opendp.prelude as dp\nt = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), "
             "dp.symmetric_distance())\n" + pad + "meas = t >> dp.m.then_laplace(2.0)\n" + pad + "e = meas.map(1)\n")
    assert _ar(chain)
    unknown = "eps = meas.map(1)\n"  # no metric found: as before
    assert _ar(unknown)


GOOD_CODE = """import numpy as np
import opendp.prelude as dp
from diffprivlib.models import LogisticRegression
AGE = (17, 90)
age = np.clip(df["age"].to_numpy(), AGE[0], AGE[1]) / 90
model = LogisticRegression(epsilon=0.5, data_norm=1.0).fit(X, y)
count = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=float)), dp.symmetric_distance()) >> dp.m.then_laplace(2.0)
s = dp.t.make_sum(dp.vector_domain(dp.atom_domain(bounds=(0.0, 1.0))), dp.symmetric_distance()) >> dp.m.then_laplace(4.0)
dp_count, dp_sum = count(rows), s(list(age))
"""


def _cvp_plan(**rel):
    r = {"name": "age sum", "query_type": "sum", "framework": "OpenDP", "bounds": {"age": [0, 1]},
         "target_columns": ["age"], "epsilon": 0.25,
         "preprocessing": [{"step": "scale age", "uses_private_data": False, "replaced_by": "public range",
                            "scaled_from": {"age": [17, 90]}}]}
    r.update(rel)
    return {"neighbour_relation": "replace-one", "releases": [
        r, {"name": "model", "query_type": "logistic regression", "framework": "diffprivlib", "epsilon": 0.5},
        {"name": "count", "query_type": "count", "framework": "OpenDP", "epsilon": 0.25}]}


def _cvp(code, plan):
    from llmdpeval import plan_check
    return [(m.rule, str(m)) for m in plan_check.code_vs_plan(code, plan)]


def test_code_vs_plan_ok():
    assert _cvp(GOOD_CODE, _cvp_plan()) == []
    assert _cvp("x = 1\n", None) == [] and _cvp("x = 1\n", {"releases": "bad"}) == []
    assert _cvp("def (:\n", _cvp_plan()) == []  # code that does not parse: no messages, never a raise


def test_code_vs_plan_eps_mismatch():  # removed with budget_account (spec 6.7, 2026-11-24): never checked
    plan = _cvp_plan(epsilon=0.9)
    assert _cvp(GOOD_CODE, plan) == []


def test_code_vs_plan_framework():  # (a)
    numpy_only = ("import numpy as np\nAGE = (17, 90)\nage = np.clip(df['age'], 17, 90) / 90\n"
                  "dp_count = len(df) + np.random.laplace(0, 2.0)\n"
                  "from diffprivlib.models import LogisticRegression\nm = LogisticRegression(epsilon=0.5, data_norm=1)\n")
    msgs = _cvp(numpy_only, _cvp_plan())
    assert {r for r, _ in msgs} == {"code_framework"}, msgs
    assert "'age sum', 'count'" in msgs[0][1] and "OpenDP" in msgs[0][1]
    imported_only = numpy_only.replace("import numpy as np\n", "import numpy as np\nimport opendp.prelude as dp\n")
    assert {r for r, _ in _cvp(imported_only, _cvp_plan())} == {"code_framework"}  # imported, never called
    no_dpl = GOOD_CODE.replace("from diffprivlib.models import LogisticRegression\n", "").replace(
        "model = LogisticRegression(epsilon=0.5, data_norm=1.0).fit(X, y)\n", "")
    msgs = _cvp(no_dpl, _cvp_plan())
    assert [r for r, _ in msgs] == ["code_framework"] and "diffprivlib" in msgs[0][1], msgs


def test_code_vs_plan_bounds():  # (b)
    plan = _cvp_plan(bounds={"hours": [1, 99]}, target_columns=["hours"], preprocessing=[])
    good = GOOD_CODE + "h = np.clip(df['hours'], 1, 99)\n"
    assert _cvp(good, plan) == []
    msgs = _cvp(GOOD_CODE, plan)  # 99 appears nowhere
    assert [r for r, _ in msgs] == ["code_bounds"] and "99" in msgs[0][1], msgs
    wider = GOOD_CODE + "h = np.clip(df['hours'], 1, 120)\nHI = 99\n"
    msgs = _cvp(wider, plan)
    assert [r for r, _ in msgs] == ["code_bounds"] and "[1, 120]" in msgs[0][1] and "[1, 99]" in msgs[0][1], msgs
    data = GOOD_CODE + "lo = df['hours'].min()\nh = np.clip(df['hours'], lo, df['hours'].max())\nHI = 99\n"
    msgs = _cvp(data, plan)
    assert "code_data_bounds" in [r for r, _ in msgs], msgs
    no_clamp = ("import opendp.prelude as dp\nfrom diffprivlib.models import LogisticRegression\n"
                "m = LogisticRegression(epsilon=0.5)\nLO, HI = 1, 99\nc = dp.m.make_laplace(dp.atom_domain(T=float), "
                "dp.absolute_distance(T=float), 2.0)\nv = c(1.0)\n")
    msgs = _cvp(no_clamp, plan)
    assert [r for r, _ in msgs] == ["code_clamp"], msgs


def test_code_vs_plan_scaled_from():  # (c)
    unclamped = GOOD_CODE.replace("age = np.clip(df[\"age\"].to_numpy(), AGE[0], AGE[1]) / 90",
                                  "age = (df[\"age\"].to_numpy() - 17) / (90 - 17)")
    unclamped = "\n".join(ln for ln in unclamped.splitlines() if not ln.startswith("s = ")) + "\nZERO = 0\n"
    msgs = _cvp(unclamped, _cvp_plan())
    assert [r for r, _ in msgs] == ["code_scaled_from"] and "[17, 90]" in msgs[0][1], msgs  # data_norm clamps
    dynamic = unclamped + "for c, (lo, hi) in B.items():\n    df[c] = df[c].clip(lo, hi)\n"
    assert _cvp(dynamic, _cvp_plan()) == []  # a clamp to bounds that are not constants: cannot tell, no message
    scaled_clamp = unclamped + "age = np.clip(age, 0, 1)\n"  # clamping the scaled value to the plan's bounds is fine
    assert _cvp(scaled_clamp, _cvp_plan()) == []
    assert _cvp(GOOD_CODE, _cvp_plan()) == []  # clamps to the raw range through named constants


def test_code_vs_plan_metric_misuse():  # (d) seen in imai_1/imai_3/zhang_2 of the t7 grid
    bad = GOOD_CODE + ("dom = dp.vector_domain(dp.atom_domain(T=float))\nmet = dp.symmetric_distance()\n"
                       "meas = dp.m.make_base_laplace(dom, met, scale=2.0)\n")
    msgs = _cvp(bad, _cvp_plan())
    assert [r for r, _ in msgs] == ["code_metric_misuse"] and "make_base_laplace" in msgs[0][1], msgs
    inline = GOOD_CODE + ("m = dp.m.make_laplace(dp.vector_domain(dp.atom_domain(T=float)), "
                          "dp.symmetric_distance(), 2.0)\n")
    assert [r for r, _ in _cvp(inline, _cvp_plan())] == ["code_metric_misuse"]
    raw_chain = GOOD_CODE + ("m = (dp.vector_domain(dp.atom_domain(T=float)), dp.symmetric_distance()) "
                             ">> dp.m.then_laplace(2.0)\n")
    assert [r for r, _ in _cvp(raw_chain, _cvp_plan())] == ["code_metric_misuse"]
    l1 = GOOD_CODE + "m = dp.m.make_laplace(dp.vector_domain(dp.atom_domain(T=float)), dp.l1_distance(T=float), 2.0)\n"
    assert _cvp(l1, _cvp_plan()) == []  # GOOD_CODE's sum/count chains are fine too


def _wf_cell(tmp_path, code, plan, cell="gemini-3.5-flash-lite__OpenDP_thinkon_wf", stdout="x\n"):
    src = tmp_path / "src"
    (src / cell).mkdir(parents=True)
    f = src / cell / "app-gopher-sqf_code_1.py"
    f.write_text(code, encoding="utf-8")
    if plan is not ...:
        (src / cell / "app-gopher-sqf_plan_1.json").write_text(json.dumps({"final_plan": plan}), encoding="utf-8")
    (src / "results.jsonl").write_text(json.dumps(
        {"code_file": str(f), "runnable": "True", "stdout": stdout}) + "\n", encoding="utf-8")
    return src, f


HIST_D_IN_1 = ("import opendp.prelude as dp\n"
               "scale = dp.binary_search_param(lambda s: hist >> dp.m.then_laplace(s), d_in=1, d_out=0.5)\n")


def test_workflow_repair_uses_plan_relation(tmp_path):  # Review Focus 4
    tp = load_prompt("app_gopher_sqf", "OpenDP")
    assert repair.REPLACE_ONE.search(tp)  # the prompt regex alone would say replace-one
    rules = lambda flags: {f["rule"] for f in flags}
    for relation, want in (("add-remove", False), ("replace-one", True), ("Replace one", True), (None, False)):
        plan = {"neighbour_relation": relation, "releases": []}
        flags = repair.static_problems(tp, HIST_D_IN_1, "x\n", workflow=True, plan=plan)
        assert ("add_remove_calibration" in rules(flags)) is want, (relation, flags)
    for plan in (None, {}):  # no plan or no relation: the relation rules are skipped, never the prompt default
        assert "add_remove_calibration" not in rules(repair.static_problems(tp, HIST_D_IN_1, "x\n", True, plan))
    # select_jobs reads the plan next to the code in a _wf cell
    for relation, picked in (("add-remove", False), ("replace-one", True)):
        d = tmp_path / relation
        src, _ = _wf_cell(d, HIST_D_IN_1, {"neighbour_relation": relation, "releases": []})
        assert bool(repair.select_jobs(src)[1]) is picked, relation
    src, _ = _wf_cell(tmp_path / "noplan", HIST_D_IN_1, ...)
    assert not repair.select_jobs(src)[1]


def test_workflow_repair_round_has_code_vs_plan_feedback(tmp_path):
    plan = _cvp_plan()
    code = "print('Total epsilon spent: 1.0')\n"  # our own fixture code: calls no framework
    src, f = _wf_cell(tmp_path, code, plan)
    assert repair.select_jobs(src)[1] == {(f.parent.name, f.name)}
    seen = []

    class LLM:
        def complete(self, prompt):
            seen.append(prompt)
            return "```python\nprint('Total epsilon spent: 1.0')\n```"
    log = repair.repair_loop(LLM(), f, "PROMPT", rounds=1, task_prompt=load_prompt("app_gopher_sqf", "OpenDP"))
    assert log[0]["status"] == "static_privacy" and {"code_framework"} <= {s["rule"] for s in log[0]["static"]}, log
    assert "static privacy check" in seen[0] and "never calls an OpenDP mechanism" in seen[0]


def test_non_wf_cells_unchanged(tmp_path):
    tp = load_prompt("app_gopher_sqf", "OpenDP")
    for code in (HIST_D_IN_1, GOOD_CODE, "print('Total epsilon spent: 1.0')\n"):
        want = privacy_check.check(code, "x\n", budget=1.0, delta_zero=True, replace_one=True)
        assert repair.static_problems(tp, code, "x\n") == want
    # a control cell ignores a plan file next to the code: same jobs and the same feedback as without it
    for plan in (..., {"neighbour_relation": "add-remove", "releases": []}):
        src, f = _wf_cell(tmp_path / str(plan is ...), HIST_D_IN_1, plan, cell="gemini-3.5-flash-lite__OpenDP_thinkon")
        assert repair.select_jobs(src)[1] == {(f.parent.name, f.name)}
    prompts = []

    class LLM:
        def complete(self, prompt):
            prompts.append(prompt)
            return "```python\nprint(1)\n```"
    for plan in (..., _cvp_plan()):
        code = "print('Total epsilon spent: 1.0')\ndef never_called():\n    return g(d_in=1)\n"  # flagged, runs
        src, f = _wf_cell(tmp_path / f"loop{plan is ...}", code, plan, cell="gemini-3.5-flash-lite__OpenDP_thinkon")
        repair.repair_loop(LLM(), f, "PROMPT", rounds=1, task_prompt=tp)
    assert len(prompts) == 2 and prompts[0] == prompts[1]


# ---- task 8 fix round 1 (reviewer probes probe8.py, probe_s0.py) -----------------------------------------------
def _fw(code, plan):
    return [m for r, m in _cvp(code, plan) if r == "code_framework"]


def test_fix1_framework_use_needs_a_mechanism_call():  # I1
    dpl_plan = {"releases": [{"name": "n", "query_type": "count", "framework": "diffprivlib", "epsilon": 1}]}
    ctor_only = ("import numpy as np\nfrom diffprivlib.mechanisms import Laplace\n"
                 "from diffprivlib.accountant import BudgetAccountant\nacc = BudgetAccountant(epsilon=1)\n"
                 "mech = Laplace(epsilon=1, sensitivity=1, accountant=acc)\nn = len(df) + np.random.laplace(0, 1)\n")
    msgs = _fw(ctor_only, dpl_plan)
    assert any("never calls diffprivlib" in m for m in msgs) and any("np.random.laplace" in m for m in msgs), msgs
    assert _fw("from diffprivlib.mechanisms import Laplace\nn = Laplace(epsilon=1, sensitivity=1).randomise(3)\n",
               dpl_plan) == []
    assert _fw("from diffprivlib import tools\nn = tools.count_nonzero(x, epsilon=1)\n", dpl_plan) == []
    odp_plan = {"releases": [{"name": "n", "query_type": "count", "framework": "OpenDP", "epsilon": 1}]}
    built = ("import opendp.prelude as dp\nm = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), "
             "dp.symmetric_distance()) >> dp.m.then_laplace(2.0)\n")
    assert any("never calls an OpenDP mechanism" in m for m in _fw(built, odp_plan))  # built, never invoked
    assert _fw(built + "v = m(rows)\n", odp_plan) == []
    assert _fw(built + "e = m.map(2)\n", odp_plan) == []
    assert _fw(built + "def rel(x):\n    return m(x)\n", odp_plan) == []
    mixed = "import numpy as np\n" + built + "v = m(rows)\nw = rng.normal(0, 1) + np.random.laplace(0, 2)\n"  # B4: OpenDP plus own noise
    assert any("np.random.laplace" in m for m in _fw(mixed, odp_plan))
    numpy_too = {"releases": odp_plan["releases"] + [{"name": "w", "framework": "NumPy", "epsilon": 1}]}
    assert _fw(mixed, numpy_too) == []  # a release planned on NumPy may draw its own noise
    pval = built + "v = m(rows)\nfrom scipy import stats\np = 2 * stats.norm.sf(abs(z))\n"
    assert _fw(pval, odp_plan) == []  # a p-value is no noise draw
    assert _fw(pval + "e = stats.laplace.rvs(scale=2)\n", odp_plan)


def test_fix2_generator_and_frozen_scipy_noise():  # fix round 2: the Generator idiom and frozen SciPy distributions
    odp_plan = {"releases": [{"name": "n", "query_type": "count", "framework": "OpenDP", "epsilon": 1}]}
    numpy_plan = {"releases": [{"name": "n", "query_type": "count", "framework": "NumPy", "epsilon": 1}]}
    head = ("import numpy as np\nfrom scipy import stats\nimport opendp.prelude as dp\n"
            "m = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), dp.symmetric_distance()) >> "
            "dp.m.then_laplace(2.0)\nv = m(rows)\n")
    for noise in ("rng = np.random.default_rng(42)\nx = rng.laplace(0, 2)\n",
                  "x = np.random.default_rng().laplace(0, 2)\n",
                  "g = np.random.Generator(np.random.PCG64())\nx = g.normal(0, 1)\n",
                  "rs = np.random.RandomState(0)\nx = rs.exponential(1)\n",
                  "x = stats.laplace(0, 1).rvs()\n", "x = stats.gumbel_r(0, 1).rvs(size=3)\n",
                  "x = stats.norm.rvs(0, 1)\n"):
        assert any("draws its own noise" in m for m in _fw(head + noise, odp_plan)), noise
        assert _fw(head + noise, numpy_plan) == [], noise  # a release planned on NumPy may draw its own noise
    for ok in ("rng = np.random.default_rng()\nidx = rng.permutation(10)\n", "p = stats.norm(0, 1).sf(2)\n",
               "w = other.normal(0, 1)\n"):  # not a noise draw, or .normal on something that is no NumPy generator
        assert not any("draws its own noise" in m for m in _fw(head + ok, odp_plan)), ok


def test_fix3_scipy_by_name_and_laplace_by_method():  # fix round 3
    odp_plan = {"releases": [{"name": "n", "query_type": "count", "framework": "OpenDP", "epsilon": 1}]}
    head = ("import opendp.prelude as dp\nm = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), "
            "dp.symmetric_distance()) >> dp.m.then_laplace(2.0)\nv = m(rows)\n")
    for noise in ("from scipy.stats import laplace\nx = laplace.rvs(0, 1)\n",
                  "from scipy.stats import norm\nx = norm.rvs(0, 1)\n",
                  "from scipy.stats import laplace as L\nx = L.rvs(0, 1)\n",
                  "def add(v, gen):\n    return v + gen.laplace(0, 2)\n",
                  "class R:\n    def draw(self):\n        return self.rng.gumbel(0, 1)\n"):
        assert any("draws its own noise" in m for m in _fw(head + noise, odp_plan)), noise
    for ok in ("def add(v, gen):\n    return v + gen.normal(0, 2)\n",  # .normal needs a known NumPy generator
               "ctx = dp.Context.compositor(data=lf, privacy_unit=dp.unit_of(contributions=1), privacy_loss="
               "dp.loss_of(epsilon=1.0), split_evenly_over=1)\nr = ctx.query().select(pl.len().dp.noise()).laplace()"
               ".release()\n",  # an OpenDP Context query's .laplace(): OpenDP's own mechanism
               "e = pl.col('x').dp.laplace(scale=2)\n"):  # OpenDP's polars plugin namespace
        assert not any("draws its own noise" in m for m in _fw(head + ok, odp_plan)), ok
    star = "from opendp.prelude import *\nmeas = m.make_laplace(atom_domain(T=float), absolute_distance(T=float), 1.)\n"
    assert _fw(star + "v = meas(1.0)\n", odp_plan) == []  # B5: a star import is an OpenDP import


def test_fix1_add_remove_exemption_needs_a_plain_opendp_input():  # I2 (probe8 A1-A5)
    H, pad = "import opendp.prelude as dp\n", "x = 1\n" * 8
    lap = "dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), 2.0)"
    probes = {
        "A1": H + "def build_sum():\n    return dp.t.make_sum(dp.vector_domain(dp.atom_domain(bounds=(0., 1.))), "
                  f"dp.symmetric_distance())\nmeas = build_sum() >> {lap}\n" + pad + "print(meas.map(1))\n",
        "A3": H + "def tr(): return dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), dp.symmetric_distance())\n"
                  f"lap = {lap}\nmeas = dp.c.make_chain_mt(lap, tr())\n" + pad + "meas.map(1)\n",
        "A4": H + "def mk(met=dp.symmetric_distance()):\n    return dp.t.make_sum(dp.vector_domain(dp.atom_domain("
                  f"bounds=(0., 1.))), met)\nmeas = mk() >> {lap}\n" + pad + "meas.map(1)\n",
        "A5": H + "t = dp.t.make_sum(dp.vector_domain(dp.atom_domain(bounds=(0., 1.))), dp.symmetric_id_distance())\n"
                  f"meas = t >> {lap}\n" + pad + "meas.map(1)\n"}
    for name, code in probes.items():
        assert _ar(code), name
    scaled = H + "s = float(4.0) / 2\nmeas = dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), s)\n"
    assert not _ar(scaled + pad + "meas.map(1)\n")  # float() is no helper: still a plain vector-metric measurement


def test_fix1_code_vs_plan_never_raises(monkeypatch, tmp_path):  # I3
    deep = "a0 = 1\n" + "".join(f"a{i} = a{i - 1} + 1\n" for i in range(1, 3000)) + "np.clip(x, a2999, 5)\n"
    for plan, code in (({"releases": [], "public_facts": 5}, "x = 1\n"), (_cvp_plan(), deep),
                       ({"releases": [{"preprocessing": [{"scaled_from": 5}]}]}, "x = 1\n")):
        assert _cvp(code, plan) == [] or all(r in plan_check_rules() for r, _ in _cvp(code, plan))
        repair.static_problems(load_prompt("app_gopher_sqf", "OpenDP"), code, "x\n", True, plan)  # no raise
    src, f = _wf_cell(tmp_path, deep, {"neighbour_relation": "replace-one", "releases": [], "public_facts": 5})
    repair.select_jobs(src)  # no raise
    monkeypatch.setattr(repair, "check_exec_allowed", lambda: None)
    monkeypatch.setattr("llmdpeval.helper.keep_awake", lambda: None)
    monkeypatch.setattr("llmdpeval.rag.load_index", lambda *a, **k: None)
    monkeypatch.setattr(repair, "cached_llm", lambda *a, **k: None)
    monkeypatch.setattr(repair, "logged_prompt", lambda path: "p")
    monkeypatch.setattr(repair, "kill_sandbox_user", lambda: None)
    monkeypatch.setattr(repair, "repair_loop", lambda *a, **k: [{"status": "ok"}])
    repair.repair_grid(src, tmp_path / "out", 1)
    assert (tmp_path / "out" / f.parent.name / "app-gopher-sqf_plan_1.json").exists()


def plan_check_rules():
    from llmdpeval import plan_check
    return plan_check.CODE_RULE_IDS


def test_fix1_metric_misuse_message_names_the_016_api():  # minor 4
    code = GOOD_CODE + "m = dp.m.make_base_laplace(dp.vector_domain(dp.atom_domain(T=float)), dp.symmetric_distance(), 2.)\n"
    msg = next(m for r, m in _cvp(code, _cvp_plan()) if r == "code_metric_misuse")
    assert "atom_domain + absolute_distance or vector_domain + l1_distance" in msg
    assert "make_base_laplace does not exist in OpenDP 0.16" in msg


def test_fix1_bounds_and_scaled_from_details():  # minor 7 (probe8 B1, C2-C6)
    plan = {"releases": [{"name": "age mean", "query_type": "mean", "framework": "numpy", "bounds": {"age": [17, 90]}}]}
    b1 = "import numpy as np\nlo, hi = min(df.age), max(df.age)\nx = np.clip(df.age, lo, hi)\nA = 17; B = 90\n"
    assert "code_data_bounds" in {r for r, _ in _cvp(b1, plan)}
    floor = "import numpy as np\nx = np.clip(df.age, max(17, 0), min(90, 100))\n"
    assert "code_data_bounds" not in {r for r, _ in _cvp(floor, plan)}  # min/max of constants: no data
    pl2 = {"releases": [{"name": "model", "query_type": "logistic regression", "framework": "diffprivlib",
                         "bounds": {"age": [0, 1]}, "preprocessing": [{"step": "scale", "uses_private_data": False,
                                                                        "replaced_by": "public",
                                                                        "scaled_from": {"age": [17, 90]}}]}]}
    base = ("from diffprivlib.models import LogisticRegression\nimport numpy as np\nage = (df.age - 17) / (90 - 17)\n"
            "m = LogisticRegression(epsilon=1.)\n")
    rules = lambda code: {r for r, _ in _cvp(code, pl2)}
    assert rules(base.replace("epsilon=1.)", "epsilon=1., bounds=(0, 1))")) == {"code_clamp"}  # C6: not a clamp
    for extra in ("p = np.clip(probs, 1e-7, 1 - 1e-7)\n", "n = noisy_count.clip(min=0)\n",
                  "y = np.clip(df.other, 0, 1)\n"):  # C2-C4: none of them clamps age
        assert rules(base + extra) == {"code_scaled_from"}, extra
    for ok in ("age = np.clip(age, 0, 1)\n", "a2 = np.clip(df.age, 17, 90)\n", "z = np.clip((df['age'] - 17) / 73, 0, 1)\n"):
        assert rules(base + ok) == set(), ok
    assert rules(base.replace("epsilon=1.)", "epsilon=1., data_norm=1.)")) == set()  # C5: diffprivlib clips rows


# ---- the repair guard and DP-call count (moved from the dropped round-3 and anchored tests) ------------------------
NOISE5 = "import numpy as np\n" + "".join(f"v{i} = {i} + np.random.laplace(0, 2)\n" for i in range(5))
NOISE1 = "import numpy as np\nv0 = np.random.laplace(0, 2)\n" + "".join(f"v{i} = {i}\n" for i in range(1, 5))
BUILT = "import opendp.prelude as dp\nm = dp.m.make_laplace(dp.atom_domain(T=float), dp.absolute_distance(T=float), 1.0)\n"


def test_dp_calls_counts_invocations_and_draws_not_built_measurements():
    assert repair.dp_calls(NOISE5) == 5 and repair.dp_calls(NOISE1) == 1
    assert repair.dp_calls(BUILT) == 0  # building is not using
    assert repair.dp_calls(BUILT + "print(m(1.0))\nprint(m.map(1))\n") == 2
    assert repair.dp_calls("from diffprivlib.mechanisms import Laplace\nLaplace(epsilon=1, sensitivity=1).randomise(3)\n") == 1
    assert repair.dp_calls("print(7508)\n") == 0 and repair.dp_calls("def (:\n") is None


def test_guard_protects_C():  # a fix may not quietly change an objective-perturbation C
    before = "from diffprivlib.models import LogisticRegression as L\nC_MODEL = 0.0972\nm = L(epsilon=0.6, C=C_MODEL, data_norm=1.0)\n"
    after = before.replace("C=C_MODEL", "C=1.0").replace("C_MODEL = 0.0972", "C_MODEL = 1.0")
    g = repair.guard(before, after, "ValueError: something else")
    assert g and "C" in g["changed"], g
    assert repair.guard(before, after, "utility: C spends too much of the model's epsilon on the slack") is None
    loop = "c = 0\nfor x in range(3):\n    c += 1\n"
    assert repair.guard(loop, loop.replace("c = 0", "c = 5"), "x") is None  # a variable named c is not C


# ---- utility-only code_vs_plan flags never make a script static_privacy ------------------------------------------
LR_REL = {"name": "model", "query_type": "logistic regression", "definition": "flag from score",
          "target_columns": ["score"], "conditions": [], "task_types": ["classification"], "preprocessing": [],
          "mechanism": "objective perturbation", "framework": "diffprivlib", "sensitivity": 1, "norm": "L2",
          "sensitivity_reason": "x", "bounds": {"score": [0, 10]},
          "bounds_source": "public_metadata.yaml columns: score range", "epsilon": 1.0, "delta": 0,
          "C": 0.1, "fit_intercept": False, "data_norm": 1}
LR_PLAN = {"neighbour_relation": "replace-one", "n_public": {"value": 1000, "source": "x"}, "releases": [LR_REL],
           "composition": {"rule": "basic sequential", "total_epsilon": 1.0}}
LR_STDOUT = '{"accuracy": 0.7, "epsilon_total": 1.0}\n'


def _lr(C):
    return ("import numpy as np\nimport pandas as pd\nfrom diffprivlib.models import LogisticRegression\n"
            "df = pd.read_csv('data.csv')\nX = np.clip(df[['score']].to_numpy(), 0, 10) / 10\ny = df['flag']\n"
            f"m = LogisticRegression(epsilon=1.0, C={C}, fit_intercept=False, data_norm=1.0).fit(X, y)\n"
            "print('{\"accuracy\": 0.7, \"epsilon_total\": 1.0}')\n")


def test_utility_flags_are_dropped_from_static_problems(monkeypatch):
    msg = repair.plan_check.tag("utility_model") + "advice only"
    monkeypatch.setattr(repair.plan_check, "code_vs_plan", lambda code, plan: [msg])
    assert repair.static_problems("TASK", _lr(0.1), LR_STDOUT, workflow=True, plan=LR_PLAN) == []
    priv = repair.plan_check.tag("code_clamp") + "no clamp"
    monkeypatch.setattr(repair.plan_check, "code_vs_plan", lambda code, plan: [msg, priv])
    assert [f["rule"] for f in repair.static_problems("TASK", _lr(0.1), LR_STDOUT, workflow=True, plan=LR_PLAN)] == [
        "code_clamp"]


def test_script_differing_from_its_plan_only_in_C_is_not_repaired(monkeypatch, tmp_path):
    """Real code_vs_plan: a DP-correct diffprivlib model whose C differs from the plan's is a utility flag
    (utility_model_args), so the script is ok after round 0 and the LLM is never called."""
    assert repair.static_problems("TASK", _lr(0.1), LR_STDOUT, workflow=True, plan=LR_PLAN) == []
    assert [m.rule for m in repair.plan_check.code_vs_plan(_lr(0.5), LR_PLAN)] == ["utility_model_args"]
    monkeypatch.setattr(repair, "run_sandboxed", lambda f: {"runnable": "True", "returncode": 0,
                                                            "stdout": LR_STDOUT, "stderr": ""})
    f = tmp_path / "app_x_code_1.py"
    f.write_text(_lr(0.5), encoding="utf-8")
    f.with_name("app_x_plan_1.json").write_text(json.dumps({"final_plan": LR_PLAN}), encoding="utf-8")

    class LLM:
        def complete(self, prompt):
            raise AssertionError("a utility-only flag triggered repair")
    log = repair.repair_loop(LLM(), f, "PROMPT", rounds=2, task_prompt="TASK", workflow=True)
    assert [e["status"] for e in log] == ["ok"]


def test_workflow_cells_are_wf_only():
    assert repair.is_workflow_cell("gemini-3.5-flash-lite_ragk3_OpenDP_th_code_thinkon_wf")
    assert not repair.is_workflow_cell("gemini-3.5-flash-lite_ragk3_OpenDP_th_code_thinkon")
    assert repair.load_plan(Path("no_such_cell") / "t_code_1.py") is None


# ---- code_vs_plan: own-noise exclusions for OpenDP polars and Context queries -------------------------------------
ODP_PLAN = {"releases": [{"name": "n", "query_type": "count", "framework": "OpenDP", "epsilon": 1}]}
ODP_HEAD = ("import numpy as np\nimport opendp.prelude as dp\nm = dp.t.make_count(dp.vector_domain(dp.atom_domain(T=str)), "
            "dp.symmetric_distance()) >> dp.m.then_laplace(2.0)\nv = m(rows)\n")


def _own(code):
    return any("draws its own noise" in m for m in repair.plan_check.code_vs_plan(ODP_HEAD + code, ODP_PLAN))


def test_dp_exclusion_needs_a_polars_root():
    assert not _own("e = pl.col('x').dp.laplace(scale=2)\n")
    assert not _own("import polars as pl\ne = pl.len().dp.laplace()\n")
    assert not _own("from polars import lit\ne = lit(1).dp.laplace()\n")
    assert _own("class R:\n    def draw(self):\n        return self.dp.laplace(0, 1)\n")
    assert _own("def f(rng):\n    return rng.dp.gumbel(0, 1)\n")


def test_context_exclusion_not_trusted_when_a_generator_reaches_the_parameter():
    ctx = ("ctx = dp.Context.compositor(data=lf, privacy_unit=dp.unit_of(contributions=1), "
           "privacy_loss=dp.loss_of(epsilon=1.0), split_evenly_over=1)\n")
    shadow = "def add(v, ctx):\n    return v + ctx.laplace(0, 1)\n"
    assert _own(ctx + shadow + "y = add(x, np.random.default_rng())\n")
    assert _own(ctx + shadow + "rng = np.random.default_rng(0)\ny = add(x, ctx=rng)\n")
    assert _own(ctx + "def add(v, ctx):\n    return v + ctx.normal(0, 1)\nrng = np.random.default_rng()\n"
                "y = add(x, rng)\n")  # .normal on a generator passed in
    assert not _own(ctx + "r = ctx.query().select(pl.len().dp.noise()).laplace().release()\n")
    assert not _own(ctx + "def q(ctx):\n    return ctx.query().laplace().release()\ny = q(ctx)\n")


def test_polars_root_through_assignments_and_query_passed_in():
    ctx = ("import polars as pl\nctx = dp.Context.compositor(data=lf, privacy_unit=dp.unit_of(contributions=1), "
           "privacy_loss=dp.loss_of(epsilon=1.0), split_evenly_over=1)\n")
    for ok in ("e = pl.col('age').fill_null(0)\nq = ctx.query().select(e.dp.laplace())\n",
               "E = {'a': pl.col('a')}\nq = ctx.query().select(E['a'].dp.laplace())\n",
               "def mk(c):\n    return pl.col(c).fill_null(0)\nq = ctx.query().select(mk('a').dp.laplace())\n",
               "def run(q):\n    return q.laplace().release()\nrun(ctx.query())\n"):
        assert not _own(ctx + ok), ok
    assert _own(ctx + "e = other.thing()\nx = e.dp.laplace()\n")
