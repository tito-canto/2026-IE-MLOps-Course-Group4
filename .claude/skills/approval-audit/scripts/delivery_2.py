"""Delivery 2 rubric: "Ship it with CI/CD" (graded at the release).

Maps each of the 7 weighted criteria to shared checks in ``common.py`` plus the checks that only
this delivery needs: DVC pipeline and lock, tracking owned by main.py, CI with required checks,
the FastAPI/Pydantic contract, the Docker image and conda-lock, release-triggered deployment with
smoke test and rollback, reviewed PRs, model card and changelog. The bar for each criterion and
the manual checks are in ``references/delivery-2.md``.
"""
from __future__ import annotations

import re
import shutil

from common import (
    Check, Repo, dvc_checks, flake8_checks, gate_checks, gh_json, hardcoded_settings_check, load_yaml,
    logging_checks, read_text, run, source_texts, status, testing_checks, tracking_checks, workflow_commands,
    workflow_triggers,
)

ID = "delivery-2"
TITLE = "Delivery 2: Ship it with CI/CD"
REFERENCE = "references/delivery-2.md"
COVERAGE_TARGET = 95.0
# criterion number -> (title, grade weight or None when the rubric gives none)
CRITERIA: dict[int, tuple[str, str | None]] = {
    1: ("Pipeline, config and logging", None),
    2: ("Data versioning and gate", "10 %"),
    3: ("Tracking and registry", "10 %"),
    4: ("Testing and CI", "15 %"),
    5: ("API and Docker", "10 %"),
    6: ("Release, CD, rollback", "15 %"),
    7: ("Git workflow and docs", "10 %"),
}
DOCKERIGNORE_REQUIRED = (".git", ".env", ".venv", "data", "notebooks", "tests", "logs", "__pycache__")
LEAN_BASE = re.compile(r"slim|alpine|micromamba|distroless|mambaorg|miniforge", re.I)
TRACKING_START = re.compile(r"\b(wandb\.init|mlflow\.start_run)\(")
PROD_USE = re.compile(r"@prod\b|:prod\b|alias[^\n]{0,40}prod|['\"]prod['\"]")


# ---------------------------------------------------------------- 1-2. DVC pipeline and lock

def dvc_stage_check(repo: Repo, criterion: int) -> Check:
    """Check that a dvc.yaml stage runs the pipeline entry point (main.py).

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The check.
    """
    doc = load_yaml(repo.root / "dvc.yaml")
    stages = doc.get("stages") if isinstance(doc, dict) else None
    commands = [str(stage.get("cmd", "")) for stage in (stages or {}).values() if isinstance(stage, dict)]
    runs_main = [cmd for cmd in commands if re.search(r"src[./\\]main\b|main\.py", cmd)]
    return Check(criterion, "dvc repro runs main.py (a dvc.yaml stage)", status(bool(runs_main)),
                 f"stage command(s): {runs_main}" if runs_main
                 else ("dvc.yaml has no stage running src.main" if doc else "no dvc.yaml"))


def dvc_lock_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check dvc.lock is committed and, if DVC is installed, that the workspace matches it.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    tracked = "dvc.lock" in repo.files
    checks = [Check(criterion, "dvc.lock committed", status(tracked),
                    "dvc.lock tracked" if tracked else "no dvc.lock in Git (run dvc repro and commit it)")]
    if shutil.which("dvc") is None:
        checks.append(Check(criterion, "workspace matches dvc.lock", "WARN",
                            "dvc not installed here: run `dvc pull && dvc repro` then `dvc status` by hand"))
        return checks
    result = run(["dvc", "status"], repo.root)
    up_to_date = result.returncode == 0 and "up to date" in result.stdout.lower()
    checks.append(Check(criterion, "workspace matches dvc.lock", status(up_to_date, "WARN"),
                        (result.stdout or result.stderr).strip()[:200] or "no output"))
    return checks


# ---------------------------------------------------------------- 3. tracking owned by main.py

def tracking_owner_check(repo: Repo, criterion: int) -> Check:
    """Check that runs are started in main.py (wandb.init / mlflow.start_run), not in other modules.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The check.
    """
    starts = [f for f, text in source_texts(repo).items() if TRACKING_START.search(text)]
    elsewhere = [f for f in starts if f != "src/main.py"]
    owned = "src/main.py" in starts
    result = status(owned and not elsewhere, "WARN" if owned else "FAIL")
    return Check(criterion, "main.py owns tracking (starts the run)", result,
                 f"run started in {starts}" if starts else "no wandb.init / mlflow.start_run call",
                 elsewhere)


def release_prod_check(repo: Repo, criterion: int) -> Check:
    """Check that release-triggered workflows or the serving code use the model aliased "prod".

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The check.
    """
    release_files = [p for p, doc in repo.workflows.items() if "release" in workflow_triggers(doc)]
    texts = {p: read_text(repo.root / p) for p in release_files}
    texts.update({f: t for f, t in source_texts(repo).items() if "FastAPI(" in t or "load_model" in t})
    uses = sorted(f for f, t in texts.items() if PROD_USE.search(t))
    return Check(criterion, 'each release ships the model aliased "prod"', status(bool(uses)),
                 f'"prod" alias used in {uses}' if uses
                 else 'no release workflow or serving code loads the model by its "prod" alias')


# ---------------------------------------------------------------- 4. CI and required checks

def ci_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check a workflow runs pytest (with the coverage bar) and flake8 on every pull request.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    on_pr = [p for p, doc in repo.workflows.items() if "pull_request" in workflow_triggers(doc)]
    commands = "\n".join(workflow_commands(repo.workflows[p]) for p in on_pr)
    fail_under = [int(float(v)) for v in re.findall(r"--cov-fail-under[= ](\d+(?:\.\d+)?)", commands)]
    return [
        Check(criterion, "CI workflow runs on every pull request", status(bool(on_pr)),
              f"{on_pr}" if on_pr else "no .github/workflows file triggered by pull_request"),
        Check(criterion, "CI runs pytest and flake8", status("pytest" in commands and "flake8" in commands),
              f"pytest={'pytest' in commands}, flake8={'flake8' in commands}"),
        Check(criterion, f"CI fails below {COVERAGE_TARGET:.0f}% coverage",
              status(any(v >= COVERAGE_TARGET for v in fail_under), "WARN"),
              f"--cov-fail-under {fail_under}" if fail_under else "no --cov-fail-under in the PR workflow"),
    ]


def required_status_checks(repo: Repo, name: str, branch: str) -> list[str] | None:
    """Return the status checks GitHub requires before merging into a branch.

    Reads both repository rulesets and classic branch protection.

    Args:
        repo: Repository snapshot.
        name: ``owner/repo``.
        branch: Branch name, e.g. ``dev``.

    Returns:
        Required check names (empty if none), or ``None`` if GitHub could not be queried.
    """
    rules = gh_json(repo, ["api", f"repos/{name}/rules/branches/{branch}"])
    if rules is None:
        return None
    required = [c.get("context", "") for r in rules if r.get("type") == "required_status_checks"
                for c in (r.get("parameters") or {}).get("required_status_checks", [])]
    protection = gh_json(repo, ["api", f"repos/{name}/branches/{branch}/protection"]) or {}
    return required + list((protection.get("required_status_checks") or {}).get("contexts", []))


def merge_protection_check(repo: Repo, criterion: int) -> Check:
    """Check that dev and main block merging on a red or missing check.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The check (WARN if GitHub cannot be queried).
    """
    name = (gh_json(repo, ["repo", "view", "--json", "nameWithOwner"]) or {}).get("nameWithOwner")
    found = {b: required_status_checks(repo, name, b) for b in ("dev", "main")} if name else {}
    if not found or any(v is None for v in found.values()):
        return Check(criterion, "merging requires passing checks", "WARN",
                     "could not query GitHub (gh missing or not logged in); check Settings -> Rules by hand")
    missing = [b for b, checks in found.items() if not checks]
    return Check(criterion, "merging requires passing checks (no merge on red or missing)", status(not missing),
                 f"required checks: {found}" if not missing else f"no required status check on {missing}")


# ---------------------------------------------------------------- 5. API and Docker

def api_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check the FastAPI app exposes /health and /predict with strict Pydantic models.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    sources = source_texts(repo)
    apps = [f for f, t in sources.items() if "FastAPI(" in t]
    code = "\n".join(sources.values())
    routes = {route: bool(re.search(rf"\.(get|post|api_route)\(\s*['\"]{route}['\"]", code))
              for route in ("/health", "/predict")}
    forbid = bool(re.search(r"extra\s*=\s*['\"]forbid['\"]|Extra\.forbid", code))
    strict = bool(re.search(r"strict\s*=\s*True", code))
    return [
        Check(criterion, "FastAPI app exists", status(bool(apps)), f"in {apps}" if apps else "no FastAPI() app"),
        Check(criterion, "/health and /predict routes", status(all(routes.values())), f"{routes}"),
        Check(criterion, "strict Pydantic contract (unknown fields rejected)",
              status(forbid and "BaseModel" in code, "FAIL" if "BaseModel" not in code else "WARN"),
              f"BaseModel={'BaseModel' in code}, extra='forbid'={forbid}, strict=True={strict}"),
    ]


def dockerignore_missing(repo: Repo) -> list[str]:
    """List the required .dockerignore entries that are absent.

    Args:
        repo: Repository snapshot.

    Returns:
        Missing entries from ``DOCKERIGNORE_REQUIRED``.
    """
    entries = {re.sub(r"^(\*\*/|/)+|(/\*\*|/\*|/)+$", "", line.strip())
               for line in read_text(repo.root / ".dockerignore").splitlines() if line.strip() and line[0] != "#"}
    return [item for item in DOCKERIGNORE_REQUIRED if item not in entries]


def docker_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check a lean serving image built from conda-lock.yml, with a strict .dockerignore.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    dockerfile = read_text(repo.root / "Dockerfile")
    bases = re.findall(r"(?im)^FROM\s+(\S+)", dockerfile)
    lean = len(bases) > 1 or any(LEAN_BASE.search(b) for b in bases)
    missing = dockerignore_missing(repo) if (repo.root / ".dockerignore").is_file() else list(DOCKERIGNORE_REQUIRED)
    lock = read_text(repo.root / "conda-lock.yml")
    return [
        Check(criterion, "Dockerfile exists", status(bool(dockerfile)), f"base images: {bases}" if bases
              else "no Dockerfile at the repository root"),
        Check(criterion, "lean image (multi-stage or slim base)", status(lean, "WARN" if dockerfile else "FAIL"),
              f"{len(bases)} stage(s): {bases}"),
        Check(criterion, "image built from conda-lock.yml", status("conda-lock" in dockerfile),
              "Dockerfile installs from conda-lock.yml" if "conda-lock" in dockerfile
              else "Dockerfile does not use conda-lock.yml"),
        Check(criterion, "conda-lock.yml committed for linux-64", status("conda-lock.yml" in repo.files
                                                                         and "linux-64" in lock),
              f"tracked={'conda-lock.yml' in repo.files}, linux-64={'linux-64' in lock}"),
        Check(criterion, "strict .dockerignore", status(not missing),
              f"missing entries: {missing}" if missing else "excludes all required paths"),
    ]


# ---------------------------------------------------------------- 6. release, CD, rollback

def release_workflows(repo: Repo) -> dict[str, list[str]]:
    """Map each workflow triggered by a release to its release event types.

    Args:
        repo: Repository snapshot.

    Returns:
        ``{".github/workflows/deploy.yml": ["published"]}``; an empty list means all types.
    """
    found = {}
    for path, doc in repo.workflows.items():
        release = workflow_triggers(doc).get("release", "absent")
        if release != "absent":
            types = (release or {}).get("types", []) if isinstance(release, dict) else []
            found[path] = [types] if isinstance(types, str) else list(types)
    return found


def cd_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check a published release deploys, smoke tests the service, and rollback is documented.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    releases = release_workflows(repo)
    published = [p for p, types in releases.items() if "published" in types]
    commands = "\n".join(workflow_commands(repo.workflows[p]) for p in releases)
    smoke = bool(re.search(r"smoke|curl[^\n]*/(health|predict)", commands, re.I))
    docs = repo.text_of(["README.md", "docs/rollback.md", "ROLLBACK.md"])
    rollback = bool(re.search(r"roll\s*-?back", docs, re.I) and re.search(r"\btag\b|\bv\d+\.\d+", docs))
    dispatch = [p for p, doc in repo.workflows.items() if "workflow_dispatch" in workflow_triggers(doc)]
    return [
        Check(criterion, "deploy runs on a published release", status(bool(published)),
              f"{published}" if published else f"release workflows and types: {releases or 'none'}"),
        Check(criterion, "deploy smoke tests /health or /predict", status(smoke),
              "smoke test step found" if smoke else "no smoke / curl /health step in the release workflow"),
        Check(criterion, "rollback to an older tag documented", status(rollback),
              "README describes rolling back to a tag" if rollback else "no rollback procedure naming a tag"),
        Check(criterion, "rollback can be triggered by hand", "PASS" if dispatch else "INFO",
              f"workflow_dispatch in {dispatch}" if dispatch
              else "no workflow_dispatch; fine if the documented rollback is manual. Show it in the video/demo"),
    ]


# ---------------------------------------------------------------- 7. Git workflow and docs

def review_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check that every merged PR was reviewed and nothing was pushed straight to dev or main.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    prs = gh_json(repo, ["pr", "list", "--state", "merged", "--limit", "300",
                         "--json", "number,reviewDecision,baseRefName"])
    unreviewed = [f"#{p['number']}" for p in prs or [] if p.get("reviewDecision") != "APPROVED"]
    roots = set(run(["git", "rev-list", "--max-parents=0", "HEAD"], repo.root).stdout.split())
    direct = []
    for branch in ("origin/dev", "origin/main"):
        log = run(["git", "log", branch, "--first-parent", "--no-merges", "--format=%H %h %s"], repo.root).stdout
        direct += [f"{branch}: {line[41:]}" for line in log.splitlines() if line[:40] not in roots]
    return [
        Check(criterion, "every merged PR was approved in review",
              status(prs is not None and not unreviewed, "WARN" if prs is None else "FAIL"),
              "gh unavailable" if prs is None else f"{len(prs)} merged PRs; unreviewed: {unreviewed or 'none'}"),
        Check(criterion, "no direct commits on dev or main", status(not direct),
              f"{len(direct)} commit(s) outside PRs" if direct else "every change arrived through a PR", direct),
    ]


def docs_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check the README has a model card and the changelog has an entry for every release tag.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    readme = read_text(repo.root / "README.md")
    card = bool(re.search(r"(?im)^#+\s*model card", readme)) or "MODEL_CARD.md" in repo.files
    changelog = repo.text_of(["CHANGELOG.md", "README.md"]) if "CHANGELOG.md" in repo.files else ""
    tags = run(["git", "tag", "--list"], repo.root).stdout.split()
    missing = [t for t in tags if t not in changelog]
    return [
        Check(criterion, "README has a model card", status(card),
              "model card found" if card else "no '## Model card' section in README.md and no MODEL_CARD.md"),
        Check(criterion, "CHANGELOG.md committed", status(bool(changelog)),
              "CHANGELOG.md tracked" if changelog else "no CHANGELOG.md"),
        Check(criterion, "changelog entry for every release tag", status(bool(tags) and not missing),
              f"tags without an entry: {missing}" if missing
              else (f"all {len(tags)} tags covered" if tags else "no release tags yet (git tag)"), missing),
    ]


def checks(repo: Repo) -> list[Check]:
    """Collect the evidence for every delivery-2 criterion.

    Args:
        repo: Repository snapshot.

    Returns:
        All checks, ordered by criterion.
    """
    return [
        dvc_stage_check(repo, 1), hardcoded_settings_check(repo, 1), *logging_checks(repo, 1),
        *dvc_checks(repo, 2), *dvc_lock_checks(repo, 2), *gate_checks(repo, 2),
        *tracking_checks(repo, 3), tracking_owner_check(repo, 3), release_prod_check(repo, 3),
        *testing_checks(repo, 4, COVERAGE_TARGET, raises=False), *flake8_checks(repo, 4), *ci_checks(repo, 4),
        merge_protection_check(repo, 4),
        *api_checks(repo, 5), *docker_checks(repo, 5),
        *cd_checks(repo, 6),
        *review_checks(repo, 7), *docs_checks(repo, 7),
    ]
