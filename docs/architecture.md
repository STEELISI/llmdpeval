# Architecture

This page shows how one generation moves through the pipeline, and which module does each step. The method and
the reasons behind each step are in [method.md](method.md). The grading rules are in
[grading_rubric.md](grading_rubric.md).

Every setting that shapes a generation (embedder, K, query mode, filter, template, theory card, skeletons,
holdout, think flag, models, conditions, token limits, timeouts) is in `pipeline.toml` at the repo root.
`run_grid` saves the resolved settings, with the corpus and theory hashes, the lock-file hash and the git commit,
in `<grid_dir>/pipeline_frozen.json`. It refuses to add to a grid whose frozen settings differ.

```mermaid
flowchart TD
    A["App task prompt + original code<br/>helper.load_prompt (applications/&lt;app&gt;/)"] --> B
    B["Call 1: analysis<br/>prompts.analyze_code, ANALYSIS_PROMPT<br/>answer: JSON list of releases"] --> C
    C["Retrieval per release<br/>retrieval.plan_nodes: fields query, framework filter,<br/>task-type boost, composition slot<br/>retrieval.retrieve_theory: one theory card<br/>prompts.skeleton_for: verified skeletons appended<br/>embedder from pipeline.toml"] --> D
    D["Call 2: guided template<br/>prompts.build_rag_prompt, PROMPT_TEMPLATES['guided']<br/>generate.generate_code"] --> E
    E["DP script<br/>&lt;grid_dir&gt;/&lt;cell&gt;/&lt;task&gt;_code_&lt;run&gt;.py"] --> F
    F["Sandbox on the SPHERE eval node<br/>sandbox.run_sandboxed (sphere/README.md)"] --> G
    G["Evaluation<br/>run_grid --evaluate -> results.jsonl"] --> H
    H{"Repair loop<br/>repair.repair_loop / repair_grid<br/>feedback: crash, fake fix,<br/>static privacy (privacy_check), printed epsilon"}
    H -- "new code, next round" --> F
    H -- "done or out of rounds" --> I
    I["Grading<br/>app_grade.py: utility check + privacy_check.py flags<br/>suggests a grade; a person confirms it (grade.py)"]
```

## The steps

1. **Task prompt.** `helper.load_prompt` reads `applications/<app>/prompt.txt` and puts the original code in
   place of `{code}`. It sets the framework line, or removes it when no framework is named.
2. **Call 1: analysis.** `prompts.analyze_code` asks the same model to list every value the code releases, as
   JSON. Each release has a query type, a definition, columns, row filters and one or two task types. If the
   answer has no JSON list, the whole prompt is used as a single release (`retrieval.fallback_release`).
3. **Retrieval.** `retrieval.plan_nodes` runs one `fields` query per release, with the framework filter. Among the
   dense top 10, outlines whose task type matches the release move to the front. The per-release results are
   merged, best first. With two or more releases, one extra slot holds a pure-DP budget-splitting outline.
   `retrieval.retrieve_theory` adds one theory card. With skeletons on, `prompts.skeleton_for` appends the
   verified code skeleton of each outline. Indexes are built and loaded by `retrieval.load_index`.
4. **Call 2: generation.** `prompts.build_rag_prompt` puts the analysis, the theory card and the outlines into the
   guided template. `generate.generate_code` sends it and saves the first code block.
5. **Sandbox.** `sandbox.run_sandboxed` runs each script in a fresh scratch folder, with a copy of the data, a
   timeout and an allowlisted environment. Generated code never runs on the XDC. On the SPHERE eval node it runs
   as a separate user with no network (`sphere/README.md`).
6. **Evaluation.** `run_grid --evaluate` runs every script and writes `results.jsonl`.
7. **Repair.** `repair.repair_grid` (on a finished, evaluated grid, on the eval node, 2 rounds; `pipeline.toml`
   has `repair = 0`, so generation on the XDC runs no code) or `repair.repair_loop` (inline with `--repair N`)
   sends one kind of feedback per round: the crash, a fake fix, a static privacy flaw from `privacy_check`, or a
   printed epsilon that is missing or over budget. Every round is kept.
8. **Grading.** `app_grade` compares the DP results with the original analysis and adds the `privacy_check`
   flags. It suggests a grade. A person confirms every grade by hand (`grade.py`, `docs/grading_rubric.md`).

The toy grid tasks (`prompts/*.txt`) skip call 1: they already have a `Query type:` line, so retrieval runs one
query for the whole task.

## The three pipelines

The steps above are the baseline. Three pipelines build on it; [method.md](method.md) section 11 has the details.

1. **Plan and code** (`run_grid --workflow`, cells end in `_wf`). `generate.workflow_prompt` replaces call 2:
   - `workflow.plan_call`: the baseline prompt, then the skills `find-data-and-releases` and `dp-plan`, asks for a
     JSON DP plan;
   - `plan_check.check_plan` checks it; one re-plan with its messages;
   - `workflow.generate_prompt`: the baseline prompt, the skill `write-dp-code`, the rules and the plan;
   - the plan log is saved as `<task>_plan_<run>.json` next to the code.
2. **Baseline + repair tools** (`repair --rounds 2 --api-lookup --lint`). `repair.repair_loop` with:
   - `api_lookup` (exact pinned signatures) and `static_dp.api_lint` (every API slip) in crash feedback;
   - the `privacy_check` rules as static feedback;
   - `repair.guard`: a round that changes a privacy literal or drops a DP call the feedback does not name is
     rejected;
   - in `_wf` cells, the plan's relation and `plan_check.code_vs_plan`.
3. **Baseline + skill agent + repair** (`python -m llmdpeval.skill_agent SRC OUT`, then `run_grid --evaluate` and
   pipeline 2's repair). `skill_agent` reviews each script in a JSON tool loop:
   - skills in `skills/agent/`;
   - tools: `check_privacy`, `lint`, `api_lookup`, `sensitivity`, `choose_c`, `test_run`;
   - the reviewed code is kept only when it parses, passes `repair.guard` and has no more findings than the first
     version.

Grading is the same for all three: `run_grid --evaluate`, `app_grade` (with `conclusion_check`), the hand grade, and
`blind` for a blinded export.

## Modules

| Module | Role |
|---|---|
| `helper.py` | paths, `pipeline.toml` loader, model clients, prompt loading, code extraction |
| `retrieval.py` | corpus loading, index build/load, corpus hash, queries, search, boost, plan, theory card |
| `prompts.py` | templates, task types, the analysis call, skeletons, the final RAG prompt |
| `rag.py` | command line for `build`, `eval`, `theory-eval`, `app-eval`, `analyze-apps` |
| `rag_eval.py` | the offline retrieval metrics behind those commands |
| `generate.py` | one generation (calls 1 and 2, or the workflow, optional repair) |
| `run_grid.py` | the grid: freezes the pipeline, runs generations, runs the evaluation |
| `inputs.py` | the workflow's input contract (`AppInputs`: original code, public metadata, budget, outputs) |
| `workflow.py` | the plan-and-code workflow: templates, skills text, plan call, generate prompt |
| `plan_check.py` | deterministic checks of a DP plan, and of code against its plan (`code_vs_plan`) |
| `dp_tools.py` | textbook sensitivities, public domains, objective-perturbation slack, `choose_c` |
| `static_dp.py` | static epsilon sum and API lint against `corpus/api_index` |
| `skill_agent.py` | the skill agent: review and fix a grid's scripts before repair |
| `sandbox.py` | how every script is run |
| `repair.py` | the repair loop and the repair guard |
| `privacy_check.py` | static privacy rules |
| `app_grade.py`, `grade.py` | grading helpers; grades are given by hand |
| `conclusion_check.py` | grader-only check that a DP release keeps the paper's conclusion (`grading.yaml`) |
| `blind.py` | blinded export for hand grading, and the merge back |
| `check_corpus.py` | corpus checks (format, API names, leak words, skeleton tests) |
| `verify_env.py` | compares the installed packages with the lock |
