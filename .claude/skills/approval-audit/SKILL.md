---
name: approval-audit
description: Audit this MLOps repository against the course grading rubrics and write an evidence-based report of what passes and what is missing. Covers delivery 1, "production-ready code" (main.py orchestration, config.yaml and .env, dual logging with no print, 95% branch coverage with every raise tested, flake8, no secrets or data in Git, DVC on DagsHub, W&B/MLflow with a prod alias, a gate that saves no failing model) and delivery 2, "ship it with CI/CD" (dvc repro and dvc.lock, CI with required checks, FastAPI/Pydantic API, lean Docker image from conda-lock.yml, release-triggered deploy with smoke test and rollback, reviewed PRs, model card and changelog). Use it whenever the user asks to audit, grade or check the repo, a branch, a PR or a release against the rubric, criteria or feedback, asks if the project is ready to submit, release or merge, or asks what is missing for a delivery, CI/CD, Docker, the API or the release, even without saying "audit".
---

# Approval audit

Grade the repository the way a strict reviewer would: every verdict backed by evidence a
teammate can re-check (a command output, a `file:line`, a test name, a CI run). The output is a
report the team can act on, not a fix: change nothing unless the user asks.

## Rubrics

| Rubric | `--rubric` | Criteria | Reference |
| --- | --- | --- | --- |
| Delivery 1: Production-ready code | `delivery-1` | 8 | `references/delivery-1.md` |
| Delivery 2: Ship it with CI/CD (graded at the release) | `delivery-2` | 7, weighted | `references/delivery-2.md` |

Pick the rubric from the request: pipeline, config, logging, tests, DVC, tracking and gate
questions for the first delivery mean `delivery-1`; anything about CI/CD, the API, Docker,
conda-lock, the release, deployment, rollback, the changelog or "the release audit" means
`delivery-2`. If the user does not say and it is not clear, audit both (`--rubric all`, the
default) and report delivery 2 first, since it is the later deadline. Delivery 2 re-checks
delivery-1 evidence (logging, gate, coverage, flake8, tracking) with its own bars.

## Workflow

### 1. Fix the scope
Run `git branch --show-current` and `git status --short`. Audit the checked-out branch as it
is; if there are uncommitted changes, say the report includes them. If the user names another
branch, a PR or a release tag, check it out first (or use a `git worktree` so their working
tree is untouched).

### 2. Collect the automated evidence
From the repository root, run the bundled script with the project's interpreter (the one that
has pytest and pytest-cov; here `.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
elsewhere):

```bash
<python> .claude/skills/approval-audit/scripts/audit.py --rubric <delivery-1|delivery-2|all> --json reports/approval-audit.json
```

It runs the test suite once with branch coverage (about 15 seconds), flake8 and static checks,
reads GitHub through the `gh` CLI for delivery 2 (reviews, required checks), and prints a
PASS / FAIL / WARN / INFO table per criterion. It is read-only. If pytest-cov or flake8 is
missing, install it into that same environment rather than a separate one, then rerun. A WARN
saying `gh` or `dvc` is unavailable means that part needs a manual check, not that it passed.
`--skip-tests` gives a fast partial run, but never grade coverage from it.

### 3. Judge each criterion
Read the rubric's reference file. For each criterion it gives the bar, what the script already
proves, and the checks that need your judgement (for example whether `main.py` only
orchestrates, whether a WARN-listed constant is a tunable setting, whether the smoke test really
passed on the last release, whether rollback was shown and not just documented). Do those checks
by reading the code, the workflow runs and the docs; the script's PASS rows are necessary, not
sufficient.

Decide one status per criterion:
- **Met**: the whole bar is satisfied with evidence.
- **Partly met**: name exactly which part is missing.
- **Not met**: the core requirement is absent.

Every criterion is graded, so report all of them. If the user says a criterion is out of scope
for now, mark it "Not assessed (out of scope)" instead of hiding it. For delivery 2, show each
criterion's weight so the fix order reflects the points at stake.

### 4. Write the report
Save it to `reports/approval-audit-<rubric>.md`, e.g. `reports/approval-audit-delivery-2.md`
(`reports/` is git-ignored here, so the report is never committed by accident). Use this
structure, once per rubric audited:

```markdown
# Approval audit (<rubric title>): <branch> @ <short commit>

Audited <date> with `audit.py` (pytest + coverage, flake8, GitHub checks) and a manual review.

| # | Criterion | Weight | Status | Main gap |
| --- | --- | --- | --- | --- |
| 1 | Pipeline, config and logging | — | Met | — |
| ... | ... | ... | ... | ... |

## 1. <criterion>: <status>
**Evidence:** <what proves the parts that are met: numbers, file:line, test names, run links>
**Missing:**
- [ ] <gap, with file:line, and why it breaks the bar>
**Fix:** <the smallest change that meets the bar>

(... one section per criterion ...)

## Fix order
1. <highest-impact gap first: Not met before Partly met, heavier weights first>
```

Write gaps as checkboxes so the team can tick them off. Quote numbers exactly as the tools
printed them (coverage %, counts), and give every gap a location. Keep each section short:
evidence and gaps, not narration. Drop the Weight column for delivery 1, whose rubric has none.

### 5. Report back
In the chat, give the summary table and the fix order, link the report file, and ask which
criterion to fix first. When fixing, follow the repository's `CLAUDE.md` (new branch from `dev`,
small commits, tests, flake8 before the PR).

## Why the evidence rules matter

Graders reject claims they cannot reproduce, and a wrong "Met" costs more than an honest
"Partly met": the team stops looking. So prefer the script's measured output over reading code
for anything measurable, re-run it after the code changes, and when the evidence is
inconclusive (no GitHub access, no DagsHub access, no live URL) say so and mark the criterion
Partly met with the open question, rather than guessing.

## Files

- `scripts/audit.py`: command line; `--rubric`, `--json`, `--skip-tests`, `--strict` (exit code
  1 if any check fails, for CI).
- `scripts/common.py`: the shared checks and the repository snapshot (one test run per audit).
- `scripts/delivery_1.py`, `scripts/delivery_2.py`: which checks belong to which criterion.
- `references/delivery-1.md`, `references/delivery-2.md`: the bar, manual checks and common
  failures for each criterion.
