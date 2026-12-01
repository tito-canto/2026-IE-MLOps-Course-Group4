"""Delivery 1 rubric: "Production-ready code" (Assignment 1 upgraded, plus sessions 9-15).

Maps each of the 8 criteria to the shared checks in ``common.py``. The bar for each criterion
and the manual checks are in ``references/delivery-1.md``.
"""
from __future__ import annotations

from common import (
    Check, Repo, config_checks, dvc_checks, flake8_checks, gate_checks, git_hygiene_checks, logging_checks,
    modular_checks, testing_checks, tracking_checks,
)

ID = "delivery-1"
TITLE = "Delivery 1: Production-ready code"
REFERENCE = "references/delivery-1.md"
COVERAGE_TARGET = 95.0
# criterion number -> (title, grade weight or None when the rubric gives none)
CRITERIA: dict[int, tuple[str, str | None]] = {
    1: ("Modular pipeline", None),
    2: ("Configuration and secrets", None),
    3: ("Logging", None),
    4: ("Testing", None),
    5: ("Code quality and security", None),
    6: ("Data versioning", None),
    7: ("Tracking and registry", None),
    8: ("Quality gate", None),
}


def checks(repo: Repo) -> list[Check]:
    """Collect the evidence for every delivery-1 criterion.

    Args:
        repo: Repository snapshot.

    Returns:
        All checks, ordered by criterion.
    """
    return [
        *modular_checks(repo, 1),
        *config_checks(repo, 2),
        *logging_checks(repo, 3),
        *testing_checks(repo, 4, COVERAGE_TARGET),
        *flake8_checks(repo, 5), *git_hygiene_checks(repo, 5),
        *dvc_checks(repo, 6),
        *tracking_checks(repo, 7),
        *gate_checks(repo, 8),
    ]
