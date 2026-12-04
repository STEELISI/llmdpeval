"""Skill agent: a review-and-fix loop between generation and repair (plan 2026-12-02).

The model sees the cell's expert final prompt (the "Filled prompt" of <task>_gen_<n>.log, with its RAG context), its
own code v0, a one-line index of the skills in skills/agent/, the tools and a state block the harness rebuilds every
turn. Each turn it answers with one JSON object: {"action": <tool>, "args": {...}}, {"action": "final", "code": ...}
or {"action": "final", "keep": true}. At most --max-steps turns (a bad answer is a turn). The final code replaces v0
only if it parses, repair.guard(v0, final, named=<every check and tool text shown>) passes, and its checks
(check_privacy flags + lint findings + a failed test_run) are not more than v0's, nor does it crash where v0 ran.

  python -m llmdpeval.skill_agent SRC_GRID OUT_GRID [--workers 1] [--max-steps 8] [--only GLOB]

OUT_GRID gets the grid layout (final scripts, _gen_ logs, plans, results.jsonl, run_config.jsonl); each reviewed
script is <task>_code_<n>.py (the agent's code), v0 is kept as <task>_v0_<n>.py (not *_code_*.py, so run_grid
--evaluate and repair never see it), the log is <task>_code_<n>.agent.json. Resumable: a script with an .agent.json
is skipped. The tools are deterministic, read only the code, the task text and the pinned API index, never grader
files; test_run returns only the exit code and the stderr tail, never stdout.
"""
import argparse
import ast
import fnmatch
import json
import math
import re
import shutil
import tempfile
import time
from pathlib import Path

from llmdpeval import api_lookup, dp_tools, helper, plan_check, privacy_check, repair, static_dp
from llmdpeval.dp_tools import REPLACE_ONE
from llmdpeval.helper import REPO_ROOT, build_llm, code_files, code_status, file_key, response_to_code
from llmdpeval.prompts import task_prompt_of
from llmdpeval.sandbox import check_exec_allowed, is_unsafe, kill_sandbox_user, run_sandboxed

SKILL_DIR = REPO_ROOT / "skills" / "agent"
MAX_STEPS = 8
HISTORY = 3  # tool exchanges kept in the prompt
RETRY_WAITS_S = (30, 60, 120, 300)  # 429 / 503 backoff (Gemini free tier: 15 requests per minute)
STDERR_LINES = repair.STDERR_LINES
SKILL_OF = {"private_denominator": "group-means", "group_size_public": "group-means",
            "vector_per_entry": "vector-releases", "raw_release": "regression-se",
            "nonprivate_model": "dp-models", "missing_bounds": "dp-models",
            "over_spend": "budget", "over_budget": "budget", "positive_delta": "budget", "unused_noise": "budget",
            "add_remove_calibration": "relation-sensitivity", "private_bounds": "relation-sensitivity",
            "seeded_noise": "relation-sensitivity", "dp_equals_true": "relation-sensitivity"}
LINT_SKILL = {"swallowed_kwarg": "dp-models", "unknown_kwarg": "dp-models"}
TOOLS = {
    "load_skill": "load_skill, args {name}: the procedure of one skill from the index",
    "check_privacy": "check_privacy, args {code}: static privacy rules on the code, with this task's relation and budget; "
                     "each flag names the skill that fixes it",
    "lint": "lint, args {code}: framework API slips against the pinned versions (unknown names, misspelt or silently "
            "dropped keywords, list bounds)",
    "api_lookup": 'api_lookup, args {name}: the exact pinned signatures of a framework function or class, e.g. "make_laplace"',
    "sensitivity": "sensitivity, args {query_type, relation, bounds=None, n=None, k=1}: the textbook L1 sensitivity; "
                   "query_type count, histogram, sum, mean or quantile; relation replace-one or add-remove; bounds "
                   "[a, b]; n the public row count (a mean); k the most rows per individual",
    "choose_c": "choose_c, args {eps_model}: C for a diffprivlib LogisticRegression with data_norm=1.0 and "
                "fit_intercept=False, from the model's epsilon",
    "test_run": "test_run, args {code}: runs the code on the task's data in the sandbox; returns only the exit code and "
                "the tail of stderr (never the program's output)",
}
INTRO = ("You now review this program for differential-privacy mistakes before it runs on the private data, and "
         "fix them. In this review you answer only in JSON, one object per turn; this replaces \"return only "
         "executable Python code\" above: the final program goes in the \"code\" field.")
RULES = """Rules:
- Use the tools: run check_privacy, lint and test_run on your code before you answer final.
- For each flag, load the skill it names and follow its procedure.
- Change only what a flag or a skill requires; keep every correct release, mechanism and epsilon.
- final returns the WHOLE program, never a diff. {"action": "final", "keep": true} keeps the current code.
- The final code is used only if it parses, changes no privacy value (epsilon, sensitivity, d_in, scale, bounds,
  data_norm, C) and drops no DP call unless a check or tool result shown names it, and its checks are not worse than
  v0's. Otherwise v0 is kept.
- "code" in the args of check_privacy, lint and test_run is optional: without it the tool checks the current code."""
FORMAT = ('Answer with exactly one JSON object as plain text inside a ```json fence (these actions are not native '
          'function calls; never emit a function call): {"action": "<tool name>", "args": {...}}, or '
          '{"action": "final", "code": "<the full program>"}, or {"action": "final", "keep": true}.')
RECOVERABLE = ("MALFORMED_FUNCTION_CALL", "MAX_TOKENS")  # Gemini finish reasons that cost a step, not the review
REMINDER = "Your last answer was not one valid JSON action (see the format above). Send one JSON object only."
LAST_STEP = "This is your last step: answer with final."


AGENT_GEMINI_MAX_OUTPUT = 65536  # the model's output limit: a final carries the whole program inside JSON


def agent_gemini_config(temperature: float):
    """The agent's Gemini config (12-03 run): the generation's thinking level, the full output budget (a long program
    in JSON plus the reasoning hit MAX_TOKENS at 32768) and function calling off (the model sometimes answered a JSON
    action as a native call: MALFORMED_FUNCTION_CALL). Generation and repair keep their own config."""
    from google.genai import types
    return types.GenerateContentConfig(
        temperature=temperature, max_output_tokens=AGENT_GEMINI_MAX_OUTPUT,
        thinking_config=types.ThinkingConfig(thinking_level="HIGH"),
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="NONE")))


def agent_llm(model: str, temperature: float):
    """The cell's model for the agent: Gemini thinking models get agent_gemini_config; every other model is built as
    in generation and repair (helper.build_llm)."""
    if model in helper.THINKING_GEMINI_MODELS:
        helper.load_api_key("gemini")
        cls = helper.PatientGoogleGenAI if model in helper.PATIENT_GEMINI_MODELS else helper.GoogleGenAI
        return cls(model=model, temperature=temperature, max_tokens=AGENT_GEMINI_MAX_OUTPUT,
                   generation_config=agent_gemini_config(temperature))
    return build_llm(model, temperature)


def skills() -> dict[str, tuple[str, str]]:
    """{name: (description, body)} of skills/agent/*.md (frontmatter name and description)."""
    out = {}
    for f in sorted(SKILL_DIR.glob("*.md")):
        m = re.match(r"---\nname: (.+)\ndescription: (.+)\n---\n(.*)", f.read_text(encoding="utf-8"), re.S)
        if m:
            out[m.group(1).strip()] = (m.group(2).strip(), m.group(3).strip())
    return out


def skill_index() -> str:
    return "\n".join(f"- {n}: {d}" for n, (d, _) in skills().items())


def parse_action(text: str) -> dict | None:
    """The first JSON object in the answer that has a string "action" (also inside a fence or prose); None if
    there is none. Control characters in strings (a literal newline in "code") are accepted."""
    dec = json.JSONDecoder(strict=False)
    for m in re.finditer(r"\{", text or ""):
        try:
            obj, _ = dec.raw_decode(text, m.start())
        except ValueError:
            continue
        if isinstance(obj, dict) and isinstance(obj.get("action"), str):
            return obj
    return None


def complete(llm, prompt: str) -> str:
    """llm.complete(prompt).text, retrying a 429 or 503 with backoff."""
    for wait in (*RETRY_WAITS_S, None):
        try:
            r = llm.complete(prompt)
            return r.text if hasattr(r, "text") else str(r)
        except Exception as e:
            code = getattr(e, "code", None) or getattr(e, "status_code", None)
            if code not in (429, 503) or wait is None:
                raise
            print(f"{code} from the LLM; retrying in {wait} s", flush=True)
            time.sleep(wait)


def _clean(code: str) -> str:
    code = response_to_code(code) if "```" in code else code
    return code if code.endswith("\n") else code + "\n"


def _n(k: int, word: str) -> str:
    return f"{k} {word}{'' if k == 1 else 's'}"


class Agent:
    def __init__(self, llm, final_prompt: str, v0: str, code_name: Path, max_steps: int = MAX_STEPS):
        self.llm, self.final_prompt, self.code_name, self.max_steps = llm, final_prompt, Path(code_name), max_steps
        task = task_prompt_of(final_prompt)
        m = repair.BUDGET.search(task)
        self.budget = float(m.group(1)) if m else None
        self.delta_zero = bool(repair.DELTA_ZERO.search(task))
        self.relation = plan_check.task_relation(task)
        self.versions, self.cur = [v0], 0
        self.last = {}  # tool -> (version, result): the state block's memory
        self.loaded = {}  # skill name -> body
        self.history = []  # (step, shown action or None, result or error text)
        self.shown = []  # every check and tool text shown: what repair.guard may read as naming a value
        self.steps = []

    # ---- tools ------------------------------------------------------------------------------------------------
    def _version(self, args: dict) -> int:
        code = args.get("code")
        if isinstance(code, str) and code.strip():
            code = _clean(code)
            if code not in self.versions:
                self.versions.append(code)
            self.cur = self.versions.index(code)
        return self.cur

    def check_privacy(self, code: str) -> dict:
        flags = [{"rule": f["rule"], "line": f["line"], "message": f["message"], "skill": SKILL_OF.get(f["rule"])}
                 for f in privacy_check.check(code, "", budget=self.budget, delta_zero=self.delta_zero,
                                              replace_one=self.relation == REPLACE_ONE)]
        if self.budget is not None and static_dp.over_spend(code, self.budget):
            floor = static_dp.eps_sum(code)["floor"]
            flags.append({"rule": "over_spend", "line": 0, "skill": "budget",
                          "message": f"The epsilons passed to the mechanisms add up to at least {floor:g} (each call "
                                     f"site counted once), over the budget of epsilon = {self.budget:g}."})
        return {"flags": flags}

    @staticmethod
    def lint(code: str) -> dict:
        return {"findings": [{"line": ln, "kind": k, "message": m, **({"skill": LINT_SKILL[k]} if k in LINT_SKILL
                                                                         else {})}
                             for ln, k, m in static_dp.api_lint(code)]}

    def test_run(self, code: str) -> dict:
        """The sandbox run of the code under the script's own name (its task's data, env and timeout): exit code,
        status and stderr tail only. Code that fails sandbox.is_unsafe (the gate repair and evaluation apply) is never
        run."""
        if is_unsafe(code):
            return {"returncode": None, "status": "unsafe_not_run",
                    "stderr_tail": "not run: the code imports or calls something the sandbox forbids (network, "
                                   "subprocess, file deletion); remove it"}
        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
            f = Path(d) / self.code_name.name
            f.write_text(code, encoding="utf-8")
            run = run_sandboxed(f)
        rc = run.get("returncode")
        return {"returncode": rc, "status": run.get("status") or ("ok" if rc == 0 else "error"),
                "stderr_tail": "\n".join((run.get("stderr") or "").strip().splitlines()[-STDERR_LINES:])}

    @staticmethod
    def load_skill(name: str) -> dict:
        s = skills().get(name)
        return {"skill": s[1]} if s else {"error": f"no skill {name!r}; the index lists: {', '.join(skills())}"}

    @staticmethod
    def api_lookup(name: str, code: str = "") -> dict:
        fws = api_lookup.imported(code) or list(api_lookup.INDEX)
        hits = api_lookup.exact(name, fws)
        if not hits:
            hits = [(fw, f) for fw in fws for f in api_lookup.closest(name, api_lookup.load(fw)[0])][:api_lookup.MAX_HITS]
        return {"entries": [api_lookup.display(f, api_lookup.load(fw)[0][f]) for fw, f in hits]}

    @staticmethod
    def sensitivity(query_type, relation, bounds=None, n=None, k=1) -> dict:
        value, reason = dp_tools.standard_sensitivity(query_type, relation, tuple(bounds) if isinstance(
            bounds, list) else bounds, n=n, k=k)
        return {"sensitivity": value, "reason": reason}

    @staticmethod
    def choose_c(eps_model) -> dict:
        c = dp_tools.choose_c(eps_model)
        if c is None:
            return {"C": None, "note": "eps_model must be a number > 0"}
        return {"C": c, "note": f"C = {c:.4g} (eps_model {eps_model:g}) for data_norm 1.0 and fit_intercept=False; "
                                f"slack 2 ln(1 + 0.25 C) = {2 * math.log1p(0.25 * c):.4g}"}

    def tool(self, name: str, args: dict) -> dict:
        """Run one tool; raises TypeError on bad arguments (the caller turns that into a bad answer)."""
        if name in ("check_privacy", "lint", "test_run"):
            if set(args) - {"code"}:
                raise TypeError(f"{name} takes only code")
            v = self._version(args)
            code = self.versions[v]
            out = self.check_privacy(code) if name == "check_privacy" else self.lint(code) if name == "lint" \
                else self.test_run(code)
            self.last[name] = (v, out)
            self.shown += [x["message"] for x in out.get("flags", []) + out.get("findings", [])]
            if name == "test_run" and out["returncode"] != 0:
                self.shown.append(out["stderr_tail"])
            return out
        if name == "api_lookup":
            if set(args) != {"name"}:
                raise TypeError("usage: api_lookup(name)")
            return self.api_lookup(str(args["name"]), self.versions[self.cur])
        out = getattr(self, name)(**args)
        if name == "sensitivity" and out["sensitivity"] is not None:
            self.shown.append(f"sensitivity {out['sensitivity']:g}: {out['reason']}")
        elif name == "choose_c":
            self.shown.append(out["note"])
        elif name == "load_skill" and "skill" in out:
            self.loaded[args["name"]] = out["skill"]
        return out

    def checks(self, code: str) -> dict:
        """All three checks on one code, with the count the acceptance rule compares."""
        cp, li, tr = self.check_privacy(code), self.lint(code), self.test_run(code)
        ran = tr["returncode"] == 0
        return {"check_privacy": cp, "lint": li, "test_run": tr, "runs": ran,
                "flags": len(cp["flags"]) + len(li["findings"]) + (not ran)}

    # ---- prompt -----------------------------------------------------------------------------------------------
    def state(self) -> str:
        budget = (f"epsilon = {self.budget:g}" + (", delta = 0" if self.delta_zero else "")
                  if self.budget is not None else "not stated")
        lines = ["State (kept by the harness; read it every turn):",
                 f"- relation (from the task text): {self.relation or 'not stated'}",
                 f"- budget (from the task text): {budget}",
                 f"- current code: v{self.cur}" + (" (your previous program)" if not self.cur else "")]
        for name in ("check_privacy", "lint", "test_run"):
            if name not in self.last:
                lines.append(f"- {name}: not run yet")
                continue
            v, out = self.last[name]
            if name == "test_run":
                ok = out["returncode"] == 0
                tail = out["stderr_tail"].splitlines()
                lines.append(f"- test_run on v{v}: " + ("pass" if ok else f"FAIL, exit {out['returncode']} "
                                                                           f"({out['status']}): "
                                                                           f"{tail[-1] if tail else ''}"))
                continue
            items = out["flags"] if name == "check_privacy" else out["findings"]
            lines.append(f"- {name} on v{v}: " + (f"FAIL, {_n(len(items), 'flag')}" if items else "pass"))
            for x in items:
                skill = f" (skill {x['skill']})" if x.get("skill") else ""
                lines.append(f"  - line {x['line']} [{x.get('rule') or x.get('kind')}]{skill}: {x['message']}")
        lines.append(f"- skills loaded: {', '.join(self.loaded) or 'none'}")
        lines.append(f"- steps used: {len(self.steps)} / {self.max_steps}")
        return "\n".join(lines)

    def prompt(self) -> str:
        parts = [self.final_prompt, f"Your previous program (v0):\n```python\n{self.versions[0]}```"]
        if self.cur:
            parts.append(f"Your current draft (v{self.cur}):\n```python\n{self.versions[self.cur]}```")
        parts += [INTRO, "Skills (the action load_skill with args {name} gives the procedure):\n" + skill_index(),
                  "Tools:\n" + "\n".join(f"- {t}" for t in TOOLS.values()), RULES]
        if self.loaded:
            parts.append("Skills you loaded:\n\n" + "\n\n".join(f"## {n}\n{b}" for n, b in self.loaded.items()))
        if self.history:
            parts.append(f"Your last steps (at most {HISTORY}):\n" + "\n".join(
                f"Step {i}: you sent {json.dumps(a)}\nResult: {r}" if a is not None else
                f"Step {i}: your answer was not a valid action: {r}" for i, a, r in self.history[-HISTORY:]))
        parts.append(self.state())
        parts.append(FORMAT)
        if self.steps and self.steps[-1].get("error"):
            parts.append(REMINDER)
        if len(self.steps) == self.max_steps - 1:
            parts.append(LAST_STEP)
        return "\n\n".join(parts)

    # ---- loop -------------------------------------------------------------------------------------------------
    def _shown_args(self, args: dict) -> dict:
        return {k: (f"<code v{self.cur}>" if k == "code" else v) for k, v in args.items()}

    def run(self) -> tuple[str, dict]:
        """(the code to keep, the log). Any exception (an LLM failure, ...) keeps v0."""
        v0 = self.versions[0]
        log = {"relation": self.relation, "budget": self.budget, "max_steps": self.max_steps}
        try:
            log["v0_checks"] = c0 = self.checks(v0)
            for name in ("check_privacy", "lint", "test_run"):
                self.last[name] = (0, c0[name])
            self.shown += [x["message"] for x in c0["check_privacy"]["flags"] + c0["lint"]["findings"]]
            if not c0["runs"]:
                self.shown.append(c0["test_run"]["stderr_tail"])
            candidate = None
            while len(self.steps) < self.max_steps and candidate is None:
                try:
                    answer = complete(self.llm, self.prompt())
                except RuntimeError as e:  # 12-03 run: an answer cut off by the API is one bad step, not the end
                    if not any(w in str(e) for w in RECOVERABLE):
                        raise
                    err = (f"your answer was rejected by the API ({next(w for w in RECOVERABLE if w in str(e))}): "
                           "write the JSON action as plain text inside a ```json fence, never as a function call, "
                           "and keep it short (the code goes in final only)")
                    self.steps.append({"step": len(self.steps) + 1, "answer": "", "action": None, "error": err})
                    self.history.append((len(self.steps), None, err))
                    continue
                step = {"step": len(self.steps) + 1, "answer": answer[:4000], "action": None}
                self.steps.append(step)
                a = parse_action(answer)
                try:
                    if a is None:
                        raise TypeError("no JSON object with an action")
                    if a["action"] == "final":
                        if a.get("keep") is True:
                            candidate = self.versions[self.cur]
                        elif isinstance(a.get("code"), str) and a["code"].strip():
                            candidate = _clean(a["code"])
                        else:
                            raise TypeError('final needs "code" (the full program) or "keep": true')
                        step["action"] = "final"
                        continue
                    if a["action"] not in TOOLS:
                        raise TypeError(f"unknown tool {a['action']!r}")
                    args = a.get("args") if isinstance(a.get("args"), dict) else {}
                    result = self.tool(a["action"], args)
                    step.update(action=a["action"], args=self._shown_args(args), result=result)
                    self.history.append((step["step"], {"action": a["action"], "args": self._shown_args(args)},
                                         json.dumps(result)[:4000]))
                except (TypeError, KeyError, ValueError) as e:
                    step["error"] = f"{type(e).__name__}: {e}"[:300]
                    self.history.append((step["step"], None, step["error"]))
            code, decision = self.decide(candidate, c0, log)
        except Exception as e:
            code, decision = v0, {"decision": "agent_failed", "why": f"{type(e).__name__}: {e}"[:500]}
        log.update(decision, steps=self.steps, skills_loaded=list(self.loaded),
                   versions={f"v{i}": c for i, c in enumerate(self.versions) if i})
        return code, log

    def decide(self, final: str | None, c0: dict, log: dict) -> tuple[str, dict]:
        v0 = self.versions[0]
        keep = lambda why: (v0, {"decision": "kept_v0", "why": why})  # noqa: E731
        if final is None:
            return keep("step cap reached without final")
        log["final"] = final
        if final == v0:
            return keep("the final code is v0")
        try:
            ast.parse(final)
        except SyntaxError as e:
            return keep(f"the final code does not parse: {e.msg} (line {e.lineno})")
        if is_unsafe(final):  # never accepted, never run (the same gate as repair and evaluation)
            return keep("the final code is unsafe (sandbox.is_unsafe)")
        g = repair.guard(v0, final, "\n".join(self.shown))
        if g:
            log["guard"] = g
            return keep(f"guard: {g['reason']}")
        log["final_checks"] = cf = self.checks(final)
        if cf["flags"] > c0["flags"] or (c0["runs"] and not cf["runs"]):
            return keep(f"worse checks than v0: {cf['flags']} vs {c0['flags']} (runs: {cf['runs']} vs {c0['runs']})")
        return final, {"decision": "accepted", "why": f"checks {c0['flags']} -> {cf['flags']}"}


# ---- grid CLI ---------------------------------------------------------------------------------------------------
def v0_name(name: str) -> str:
    """<task>_v0_<n>.py for <task>_code_<n>.py: not a *_code_*.py file, so grid tools never pick it up."""
    task, run = name[:-3].rsplit("_code_", 1)
    return f"{task}_v0_{run}.py"


def copy_layout(src: Path, out: Path) -> None:
    """Final scripts, _gen_ logs and plans per cell, results.jsonl and run_config.jsonl; existing files are kept
    (on resume, a reviewed script holds the agent's code)."""
    for f in [*code_files(src), *src.glob("*/*_gen_*.log"), *src.glob("*/*_plan_*.json")]:
        dst = out / f.parent.name / f.name
        if not dst.exists():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy(f, dst)
    for name in ("results.jsonl", "run_config.jsonl"):
        if (src / name).exists() and not (out / name).exists():
            shutil.copy(src / name, out / name)


def review_one(src: Path, out: Path, cell: str, name: str, max_steps: int, llms: dict) -> str:
    import os
    from llmdpeval.run_grid import SAMPLED_TEMPERATURE, parse_cell
    code_file = out / cell / name
    log_file = code_file.with_suffix(".agent.json")
    if log_file.exists():
        return "done"
    v0 = (src / cell / name).read_text(encoding="utf-8", errors="replace")  # always the source: resume-safe
    c = parse_cell(cell)
    log = {"cell": cell, "script": name, "model": c["model"]}
    if code_status(v0) == "no_code" or is_unsafe(v0):
        log.update(decision="skipped", why="no code" if code_status(v0) == "no_code" else "unsafe_not_run")
    else:
        try:
            prompt = repair.logged_prompt(src / cell / name)
        except (OSError, IndexError) as e:
            log.update(decision="skipped", why=f"no filled prompt: {type(e).__name__}")
        else:
            if c["think"]:  # same endpoint and think flag as the generation (as repair)
                os.environ["SPHERE_THINK"] = c["think"]
            else:
                os.environ.pop("SPHERE_THINK", None)
            temp = 0.0 if file_key(code_file)[2] == 1 else SAMPLED_TEMPERATURE
            llm = repair.cached_llm(llms, c["model"], temp, c["think"], agent_llm)
            code, alog = Agent(llm, prompt, v0, code_file, max_steps).run()
            (out / cell / v0_name(name)).write_text(v0, encoding="utf-8")
            code_file.write_text(code, encoding="utf-8")
            log.update(alog)
    log_file.write_text(json.dumps(log, indent=1), encoding="utf-8")  # last: the resume marker
    return log["decision"]


def review_grid(src: Path, out: Path, workers: int = 1, max_steps: int = MAX_STEPS, only: str | None = None) -> None:
    from concurrent.futures import ThreadPoolExecutor
    from llmdpeval.run_grid import parse_cell
    check_exec_allowed()  # test_run runs generated code: never on the XDC
    copy_layout(src, out)
    jobs = sorted(((f.parent.name, f.name) for f in code_files(src)
                   if not only or fnmatch.fnmatch(f"{f.parent.name}/{f.name}", only)),
                  key=lambda j: (parse_cell(j[0])["model"], j))
    llms = {}

    def one(job):
        status = review_one(src, out, *job, max_steps, llms)
        if workers == 1:
            kill_sandbox_user()
        print(f"{status:12} {job[0]}/{job[1]}", flush=True)

    for model in dict.fromkeys(parse_cell(cell)["model"] for cell, _ in jobs):  # one model at a time
        batch = [j for j in jobs if parse_cell(j[0])["model"] == model]
        if workers == 1:
            for j in batch:
                one(j)
        else:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(one, batch))
    kill_sandbox_user()


def main(argv=None) -> None:
    p = argparse.ArgumentParser(description="Skill agent: review and fix a grid's scripts before repair.")
    p.add_argument("src", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--workers", type=int, default=1, help="scripts of one model reviewed at once")
    p.add_argument("--max-steps", type=int, default=MAX_STEPS)
    p.add_argument("--only", help="glob on <cell>/<script>, e.g. '*/app-<name>_code_*.py'")
    a = p.parse_args(argv)
    review_grid(a.src, a.out, a.workers, a.max_steps, a.only)


if __name__ == "__main__":
    main()
