# Rubric: Ship it with CI/CD (delivery 2)

Seven criteria, graded at the release. Weights are in brackets; criterion 1 has no weight of its
own in the rubric but is still checked. For each one: what **Met** means, what
`scripts/audit.py --rubric delivery-2` proves, what you must judge yourself, and the failures
graders see most often.

Statuses for the report:
- **Met**: every part of the bar is satisfied, with evidence.
- **Partly met**: some parts are satisfied; list exactly which are missing.
- **Not met**: the core requirement is absent.

Delivery 2 builds on delivery 1: the logging, settings, gate and coverage checks are the same
code, with delivery 2's bars. Never mark a criterion Met on PASS rows alone when this file lists a
manual check; several bars ("smoke test passes", "rollback shown") need proof from a real run.

## Contents
1. [Pipeline, config and logging](#1-pipeline-config-and-logging)
2. [Data versioning and gate (10 %)](#2-data-versioning-and-gate-10-)
3. [Tracking and registry (10 %)](#3-tracking-and-registry-10-)
4. [Testing and CI (15 %)](#4-testing-and-ci-15-)
5. [API and Docker (10 %)](#5-api-and-docker-10-)
6. [Release, CD, rollback (15 %)](#6-release-cd-rollback-15-)
7. [Git workflow and docs (10 %)](#7-git-workflow-and-docs-10-)

---

## 1. Pipeline, config and logging
**Bar:** `dvc repro` runs `main.py`; no hard-coded settings; dual logging.

**Met when** `dvc.yaml` has a stage whose `cmd` runs the pipeline entry point
(`python -m src.main`), with the raw data and `config.yaml` as `deps` and the model/metrics as
`outs`; every tunable lives in `config.yaml` (or `params.yaml` wired into the stage); logging goes
to both the console and a log file, with no `print`.

**Script proves:** a `dvc.yaml` stage runs `main.py`; numeric constants and tunable arguments in
`src/` (WARN list); no `print`, named module loggers, console and file handlers.

**Judge yourself:** open `dvc.yaml` and check `deps`/`outs` are complete (a missing dep means
`dvc repro` will not rerun when that input changes). Review the WARN list as in delivery 1: a value
that defines a method may stay in code with a comment; anything someone would tune moves to config.

**Common failures:** the stage runs `train.py` directly, skipping validation and the gate;
`config.yaml` not listed as a dep; `print` in a new API module.

## 2. Data versioning and gate (10 %)
**Bar:** `dvc pull` and `dvc repro` reproduce `dvc.lock`; a failed gate saves no model.

**Met when** DVC is initialised with a DagsHub remote, the data is tracked by pointers, `dvc.lock`
is committed, and on a fresh clone `dvc pull && dvc repro` finishes with `dvc status` reporting
everything up to date (the lock reproduces). The gate runs before any model is saved, logged,
registered or aliased, and a test proves a failing gate leaves no model.

**Script proves:** `.dvc/config`, pointers and `dvc.lock` tracked; DagsHub remote; `dvc` pinned;
`dvc status` (only if DVC is installed); gate configured, called before any save, and tested.

**Judge yourself:** if you can, run `dvc pull && dvc repro && dvc status` in a clean clone
(needs DagsHub access) and quote the output. Without access, mark the reproduction part
"not verified" rather than Met. Check the gate also blocks registry/alias calls, not only the file.

**Common failures:** `dvc.lock` not committed after the last `repro`; remote credentials missing
from the README instructions; the model logged to the tracker before the gate.

## 3. Tracking and registry (10 %)
**Bar:** `main.py` owns tracking (W&B or MLflow); each release ships the model aliased `prod`.

**Met when** `main.py` starts the run (`wandb.init` / `mlflow.start_run`) and the stages only log
into it (no module starts its own run); params, metrics and the model artifact are logged; the
model is registered; the alias `prod` is moved to the new version only after the gate passes; and
the release/deploy path serves the version aliased `prod` (e.g. `models:/<name>@prod` or a W&B
artifact `:prod`), so each release ships exactly that model.

**Script proves:** a tracking tool is imported; a log/register call; a `"prod"` alias set; runs
started only in `main.py`; a release workflow or the serving code refers to the `prod` alias.

**Judge yourself:** follow a release: which model does the image or the API load, and is it
resolved by the alias at deploy time? Credentials (W&B API key, MLflow URI/token) must come from
`.env` / CI secrets and be listed in `.env.example`.

**Common failures:** model baked into the image from a local file instead of the registry; alias
`production`/`latest`; every run aliased `prod`, including failing ones.

## 4. Testing and CI (15 %)
**Bar:** 95 % branch coverage; flake8 clean; no merge on a red or missing check.

**Met when** `pytest --cov=src --cov-branch` reports at least 95 %, `flake8` is clean with no
suppressions, a GitHub Actions workflow (`ci.yml`) runs both on every pull request (and fails
below 95 %, e.g. `--cov-fail-under=95`), and branch rules on `dev` and `main` require that check
to pass, so a PR cannot merge while it is red or before it has run.

**Script proves:** suite passes; coverage; flake8 and suppressions; a `pull_request` workflow
running pytest and flake8 with `--cov-fail-under`; required status checks on `dev` and `main`
(read through `gh`; WARN if GitHub cannot be queried).

**Judge yourself:** open a recent PR and confirm the CI check ran and is listed as *Required*.
If the script could not query GitHub, check Settings → Rules (or Branches) by hand.

**Common failures:** CI only on `push`; coverage measured but no threshold; checks run but are not
required, so a red PR can still merge; the required check name no longer matches the job name.

## 5. API and Docker (10 %)
**Bar:** strict Pydantic contract; lean image from `conda-lock.yml`.

**Met when** a FastAPI app exposes `GET /health` and `POST /predict`; request (and response)
models are Pydantic models that reject unknown fields (`extra="forbid"`) and wrong types
(`strict=True` or strict field types), with validation errors returned as 422; the image is built
from `conda-lock.yml` (e.g. `micromamba install -f conda-lock.yml`), is lean (multi-stage or slim
base, no build tools, data, tests or notebooks in the final stage) and `.dockerignore` excludes
`.git`, `.env`, `.venv`, `data`, `notebooks`, `tests`, `logs` and caches.

**Script proves:** FastAPI app; both routes; `extra="forbid"` (and `strict=True` if present);
Dockerfile with a multi-stage or slim base; installs from `conda-lock.yml`; `conda-lock.yml`
committed with `linux-64`; `.dockerignore` contains every required entry.

**Judge yourself:** send a payload with an extra field and one with a string age to `/predict`
and quote the 422 responses. Check the image size (`docker images`) and that the final stage
copies only the app, the code it needs and the lock-installed environment. Check API tests exist
(`TestClient`).

**Common failures:** `pip install -r requirements.txt` in the image (lock unused); models that
silently accept extra fields; `.dockerignore` missing `data/` or `.env`.

## 6. Release, CD, rollback (15 %)
**Bar:** a release triggers deploy, the smoke test passes, rollback is shown.

**Met when** `deploy.yml` runs on `release: types: [published]`, deploys the tagged version (to
Render) and then smoke tests the live service with real JSON on `/health` and `/predict`, failing
the job if they fail; and rolling back (redeploying an older tag) is documented step by step and
shown working.

**Script proves:** a workflow triggered by `release` with type `published`; a smoke step (`smoke`
or `curl .../health|/predict`) in it; a README rollback procedure naming a tag; a
`workflow_dispatch` (INFO).

**Judge yourself:** open the Actions run for the latest release and quote the smoke test result;
call the live URL yourself if available. "Rollback shown" needs proof (a run redeploying an older
tag, a screenshot or the demo video): documentation alone is Partly met.

**Common failures:** deploy on every push to `main` instead of on release; smoke test that only
checks the container started; rollback described but never performed.

## 7. Git workflow and docs (10 %)
**Bar:** reviewed PRs only; README with model card and changelog per tag.

**Met when** every change to `dev`/`main` arrived through a pull request approved by a teammate
(no direct pushes); the README has a model card (intended use, data, metrics against the
baseline and gate, limitations, ethical and personal-data notes); and `CHANGELOG.md` has an entry
for every release tag.

**Script proves:** every merged PR has an approving review; no non-merge commits on the
first-parent history of `origin/dev` / `origin/main` (besides the initial commit); a model-card
section; `CHANGELOG.md`; every `git tag` mentioned in it.

**Judge yourself:** read the model card against the business case (do its numbers match the
latest run?) and check each changelog entry says what changed for users.

**Common failures:** self-merged PRs; tags created without a changelog entry; a model card that
only lists hyperparameters.
