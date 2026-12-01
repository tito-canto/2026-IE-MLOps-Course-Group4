---
name: approval-audit
description: Audit this MLOps repository against the 8-criterion "production-ready code" grading rubric (modular pipeline orchestrated by main.py, config.yaml settings and .env secrets, console + file logging with no print, 90% branch coverage with every raise tested, flake8 clean with no secrets or data in Git, DVC pointers with data on DagsHub, W&B/MLflow runs with a model aliased prod, and a quality gate that saves no model when it fails) and write an evidence-based report of what passes and what is missing. Use this whenever the user asks to audit, grade, review or check the repo, a branch or a PR against the rubric, criteria, checklist or feedback, asks whether the project is ready to submit, hand in, approve or merge, or asks what is still missing for the assignment, even if they do not say "audit".
---

# Approval audit

Grade the repository the way a strict reviewer would: every verdict backed by evidence a
teammate can re-check (a command output, a `file:line`, a test name). The output is a report
the team can act on, not a fix: change nothing unless the user asks.

## Workflow

### 1. Fix the scope
Run `git branch --show-current` and `git status --short`. Audit the checked-out branch as it
is; if there are uncommitted changes, say the report includes them. If the user names another
branch or a PR, check it out first (or use a `git worktree` so their working tree is untouched).

### 2. Collect the automated evidence
From the repository root, run the bundled script with the project's interpreter (the one that
has pytest and pytest-cov; here `.venv/Scripts/python.exe` on Windows, `.venv/bin/python`
elsewhere):

```bash
<python> .claude/skills/approval-audit/scripts/audit.py --json reports/approval-audit.json
```

It runs the test suite with branch coverage (about 15 seconds), flake8, and static checks, and
prints a PASS / FAIL / WARN / INFO table per criterion. It is read-only. If pytest-cov or flake8
is missing, install it into that same environment rather than a separate one, then rerun.
`--skip-tests` gives a fast partial run, but never grade criterion 4 from it.

### 3. Judge each criterion
Read `references/delivery-1.md`. For each of the 8 criteria it gives the bar, what the script
already proves, and the checks that need your judgement (for example whether `main.py` only
orchestrates, whether a WARN-listed constant is a tunable setting, whether a raise is asserted
and not just executed). Do those checks by reading the code; the script's PASS rows are
necessary, not sufficient.

Decide one status per criterion:
- **Met**: the whole bar is satisfied with evidence.
- **Partly met**: name exactly which part is missing.
- **Not met**: the core requirement is absent.

Criteria 6–8 belong to later sessions, but they are graded: report them like the others, and
if the user says a criterion is out of scope for the current deliverable, mark it
"Not assessed (out of scope)" instead of hiding it.

### 4. Write the report
Save it to `reports/approval-audit.md` (`reports/` is git-ignored here, so the report is never
committed by accident). Use this structure:

```markdown
# Approval audit: <branch> @ <short commit>

Audited <date> with `audit.py` (pytest + coverage, flake8) and a manual review.

| # | Criterion | Status | Main gap |
| --- | --- | --- | --- |
| 1 | Modular pipeline | Met | — |
| ... | ... | ... | ... |

## 1. Modular pipeline: <status>
**Evidence:** <what proves the parts that are met: numbers, file:line, test names>
**Missing:**
- [ ] <gap, with file:line, and why it breaks the bar>
**Fix:** <the smallest change that meets the bar>

(... one section per criterion ...)

## Fix order
1. <highest-impact gap first: anything that makes a criterion Not met>
```

Write gaps as checkboxes so the team can tick them off. Quote numbers exactly as the tools
printed them (coverage %, counts), and give every gap a location. Keep each section short:
evidence and gaps, not narration.

### 5. Report back
In the chat, give the summary table and the fix order, link the report file, and ask which
criterion to fix first. When fixing, follow the repository's `CLAUDE.md` (new branch from `dev`,
small commits, tests, flake8 before the PR).

## Why the evidence rules matter

Graders reject claims they cannot reproduce, and a wrong "Met" costs more than an honest
"Partly met": the team stops looking. So prefer the script's measured output over reading code
for anything measurable, re-run it after the code changes, and when the evidence is
inconclusive say so and mark the criterion Partly met with the open question, rather than
guessing.

## Files

- `scripts/audit.py`: read-only evidence collector; `--json`, `--skip-tests`, `--strict`
  (exit code 1 if any check fails, for CI).
- `references/delivery-1.md`: the bar, manual checks and common failures for each criterion.
