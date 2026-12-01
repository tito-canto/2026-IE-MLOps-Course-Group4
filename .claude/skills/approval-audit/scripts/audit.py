"""Collect objective evidence for the course rubrics (approval-audit skill).

Runs the checks that a script can decide reliably and prints one row per check, grouped by
rubric and criterion. It never changes the repository. Judgement calls are left to the person or
agent reading the output, guided by the rubric's file in ``references/``.

Usage (from the repository root):
    python .claude/skills/approval-audit/scripts/audit.py [--rubric delivery-1|delivery-2|all]
        [--json out.json] [--skip-tests] [--strict]

Status meanings: PASS (evidence meets the bar), FAIL (evidence breaks it), WARN (needs a human
look), INFO (context only).
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import asdict
from pathlib import Path
from types import ModuleType

import delivery_1
import delivery_2
from common import Check, Repo

RUBRICS: dict[str, ModuleType] = {module.ID: module for module in (delivery_1, delivery_2)}


def to_markdown(rubric: ModuleType, checks: list[Check]) -> str:
    """Render one rubric's checks as a Markdown evidence table per criterion.

    Args:
        rubric: Rubric module (``ID``, ``TITLE``, ``REFERENCE``, ``CRITERIA``).
        checks: Output of the rubric's ``checks()``.

    Returns:
        Markdown text.
    """
    out = [f"# {rubric.TITLE}: automated evidence", "", f"Bar and manual checks: `{rubric.REFERENCE}`", ""]
    for number, (title, weight) in rubric.CRITERIA.items():
        rows = [c for c in checks if c.criterion == number]
        out += [f"## {number}. {title}" + (f" ({weight})" if weight else ""), "",
                "| Status | Check | Evidence |", "| --- | --- | --- |"]
        out += [f"| {c.status} | {c.name} | {c.evidence.replace('|', '/')} |" for c in rows]
        for c in rows:
            if c.details:
                out += ["", f"<details><summary>{c.name}: {len(c.details)} item(s)</summary>", "",
                        *[f"- `{d}`" for d in c.details], "", "</details>"]
        out.append("")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    """Run the audit from the command line.

    Args:
        argv: Command line arguments; ``None`` reads ``sys.argv``.

    Returns:
        Exit code: 0, or 1 with ``--strict`` when any check FAILs.
    """
    parser = argparse.ArgumentParser(description="Collect evidence for the course rubrics.")
    parser.add_argument("--rubric", choices=[*RUBRICS, "all"], default="all",
                        help="Which delivery's rubric to audit (default: all)")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: current folder)")
    parser.add_argument("--json", type=Path, help="Also write every check as JSON to this file")
    parser.add_argument("--skip-tests", action="store_true", help="Do not run pytest (coverage checks show WARN)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any check FAILs")
    args = parser.parse_args(argv)

    repo = Repo(args.root, args.skip_tests)
    selected = list(RUBRICS.values()) if args.rubric == "all" else [RUBRICS[args.rubric]]
    results = {rubric.ID: rubric.checks(repo) for rubric in selected}
    print("\n".join(to_markdown(rubric, results[rubric.ID]) for rubric in selected))
    if args.json:
        payload = {rid: [asdict(c) for c in checks] for rid, checks in results.items()}
        args.json.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    failed = any(c.status == "FAIL" for checks in results.values() for c in checks)
    return 1 if args.strict and failed else 0


if __name__ == "__main__":
    sys.exit(main())
