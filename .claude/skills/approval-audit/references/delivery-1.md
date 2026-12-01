# Rubric: production-ready pipeline

Eight graded criteria. 1–5 upgrade Assignment 1; 6–8 were added in sessions 9–15.
For each one: what **Met** means, what `scripts/audit.py` proves, what you must judge yourself,
and the failures graders see most often.

Statuses for the report:
- **Met**: every part of the bar is satisfied, with evidence.
- **Partly met**: some parts are satisfied; list exactly which are missing.
- **Not met**: the core requirement is absent.

Never mark a criterion Met on the script's PASS rows alone when this file lists a manual check.

## Contents
- [Rubric: production-ready pipeline](#rubric-production-ready-pipeline)
  - [Contents](#contents)
  - [1. Modular pipeline](#1-modular-pipeline)
  - [2. Configuration and secrets](#2-configuration-and-secrets)
  - [3. Logging](#3-logging)
  - [4. Testing](#4-testing)
  - [5. Code quality and security](#5-code-quality-and-security)
  - [6. Data versioning](#6-data-versioning)
  - [7. Tracking and registry](#7-tracking-and-registry)
  - [8. Quality gate](#8-quality-gate)

---

## 1. Modular pipeline
**Bar:** `main.py` orchestrates every module.

**Met when** one entry point (`python -m src.main`) runs every stage in order (load → clean →
validate → train → evaluate → gate → save), each stage lives in its own module with one job, and
`main.py` only *calls* them: no data wrangling, metric maths, file formats or business rules.

**Script proves:** `main.py` exists and imports every module that defines a `run()`.

**Judge yourself:** read `main.py`'s `run()`. Loops, arithmetic, pandas operations, string
formatting of results or hand-written path logic are logic, not orchestration: name the line and
the module it belongs in. A stage the script lists but `main.py` imports without calling also
fails. Modules that are helpers (no `run()`, e.g. `features`, `utils`) need not be imported.

**Common failures:** gate decision or path checks inline in `main.py`; a stage only reachable
through its own CLI; two modules doing the same job (copied cleaning in inference).

## 2. Configuration and secrets
**Bar:** settings in `config.yaml`, secrets in `.env`.

**Met when** every tunable value (paths, columns, split sizes, seed, thresholds, model and
logging settings) is read from `config.yaml`; secrets (API keys, tokens, passwords, tracking
URIs with credentials) come only from environment variables loaded from `.env`; `.env` is
git-ignored and never tracked; `.env.example` lists every secret name with no values.

**Script proves:** `config.yaml` exists; `.env` ignored and untracked; `.env.example` tracked;
which modules read environment variables; numeric constants and tunable keyword arguments in
`src/` (WARN list).

**Judge yourself:** go through the WARN list. A value that someone would plausibly change
between runs (size, seed, threshold, hyperparameter, path, file name) belongs in config. A value
that *defines* a method (e.g. `q=0.5` for median regression) can stay in code if a comment says
why. If criterion 7 uses W&B or MLflow, its credentials must come from `.env`: no secrets read
from the environment while a tracking tool is used is a fail. Check every secret the code reads
is listed in `.env.example`.

**Common failures:** split sizes or file names as module constants; defaults duplicated in code
and config; a key pasted into a notebook or config; `.env.example` missing a variable.

## 3. Logging
**Bar:** console and log file, no `print`.

**Met when** logging is configured once (level, file, format from `config.yaml`) at the entry
point, every module gets its logger with `logging.getLogger(__name__)`, messages reach both the
console and a log file, and pipeline code contains no `print`.

**Script proves:** `print(` calls in `src/`; modules that log without a named logger; that a
console handler and a file handler are configured.

**Judge yourself:** a CLI that prints its *result* to stdout (e.g. metrics as JSON) is still a
`print` under this bar: report it, and suggest logging the result or writing it to a file. Check
levels are sensible (errors at ERROR, progress at INFO) and that exceptions are logged before an
exit, not swallowed.

**Common failures:** leftover debug prints; `logging.basicConfig` in several modules; a file
handler opened in write mode, which erases earlier runs.

## 4. Testing
**Bar:** 95 % branch coverage, every raise tested.

**Met when** `pytest --cov=src --cov-branch` passes and reports at least 95 %, and every `raise`
in `src/` is triggered by a test that asserts it (`pytest.raises(...)`, ideally with `match=`).

**Script proves:** the suite passes; the coverage percentage pytest reports with `--cov-branch`
(lines and branches combined; branch-only shown too); every `raise` line a test never executed.

**Judge yourself:** a raise that is *executed* is not necessarily *asserted*. For a sample of
raises, find the test and confirm it uses `pytest.raises` with a message match. Uncovered lines
should be only `if __name__ == "__main__":` guards or similar.

**Common failures:** error paths only reached through a CLI test that checks the exit code but
not the message; validation branches never hit; coverage padded by excluding files.

## 5. Code quality and security
**Bar:** flake8 clean, no secrets or data in Git.

**Met when** plain `flake8` (using the committed config) reports nothing with no ignored rules or
`# noqa`; no secret, data, model or log file is tracked by Git, now or in the history.

**Script proves:** flake8 result; suppressions (`noqa`, `type: ignore`, `pragma: no cover`,
`ignore =` in lint config); secret patterns in tracked files; tracked data/model/log files.

**Judge yourself:** the script reads only the current tree. Check history too:
`git log --all --diff-filter=A --name-only --format= | sort -u` for data or `.env` files ever
added. A secret that was committed and later deleted still counts until it is rotated.

**Common failures:** `max-line-length` only on the command line; CSVs committed before
`.gitignore` existed; notebooks committed with outputs that print data rows.

## 6. Data versioning
**Bar:** DVC pointers in Git, data on DagsHub.

**Met when** DVC is initialised (`.dvc/config` tracked), the raw data is tracked by DVC (a
`*.dvc` pointer or a `dvc.yaml`/`dvc.lock` stage is committed, the data itself is git-ignored),
the default remote points to DagsHub, and `dvc pull` restores the data. Credentials for the
remote live in `.dvc/config.local` or the environment, never in the committed config.

**Script proves:** `.dvc/config` tracked; pointer files tracked; default remote URL contains
`dagshub.com`; `dvc` pinned in requirements.

**Judge yourself:** open the pointer and confirm it covers the data `config.yaml` reads. If the
network is available, `dvc status -c` shows whether the remote has the data. The README should
say how to pull it.

**Common failures:** `dvc init` without `dvc add`; remote set only in `.dvc/config.local` (not
reproducible); a token in `.dvc/config`.

## 7. Tracking and registry
**Bar:** W&B or MLflow runs; model aliased `prod`.

**Met when** every training run logs parameters (from config), metrics (including the gate
metric) and the model artifact to W&B or MLflow; the model is registered (MLflow Model Registry
or a W&B registry/artifact collection); and the version in production carries the alias `prod`,
set by code or a documented step, only after the gate passes.

**Script proves:** `wandb`/`mlflow` imported in `src/`; a log/register call; a `"prod"` alias
set (`set_registered_model_alias` or `aliases=`).

**Judge yourself:** confirm the alias is set *after* the gate, not unconditionally, and that the
tracking URI/project come from config with credentials from `.env`. Link a run in the report if
the user can share one.

**Common failures:** logging metrics but not the model; alias `production` or `latest` instead of
`prod`; aliasing every run, so a failing model becomes `prod`.

## 8. Quality gate
**Bar:** gate not met: no model is saved.

**Met when** the gate (metric, threshold and direction from `config.yaml`) is checked before
*any* model artifact is written, logged or registered; a failing gate stops the run with a clear
message and leaves no new model file, no registered version and no `prod` alias; and a test
proves it by failing the gate and asserting the model file does not exist.

**Script proves:** `quality_gate` in config; a gate call in `main.py`; whether any model-saving
call (`save_model`, `dump`, `log_model`, ...) comes before the gate; a test that fails the gate
and asserts no model file exists in the same test function.

**Judge yourself:** follow the order inside `run()`: training may happen before the gate, but
saving may not. A save-then-delete-on-failure pattern is fragile (a crash leaves the model):
prefer evaluating the in-memory model, gating, then saving. If an earlier model file already
exists, a failed run must not overwrite it.

**Common failures:** `save_model()` before `check_quality_gate()`; predictions scored by
reloading the saved file, which forces the save first; no test for the failing path.
