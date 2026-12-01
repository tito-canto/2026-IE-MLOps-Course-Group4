"""Shared evidence checks for every approval-audit rubric.

Each ``*_checks`` function takes the repository snapshot and the criterion number it is reported
under, because the same evidence (coverage, flake8, the quality gate, ...) is graded by more than
one delivery's rubric. Rubric modules (``delivery_1.py``, ``delivery_2.py``) only decide which
checks belong to which criterion. Nothing here changes the repository.
"""
from __future__ import annotations

import ast
import configparser
import json
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any

import yaml

DATA_SUFFIXES = {".csv", ".parquet", ".xlsx", ".xls", ".joblib", ".pkl", ".pickle", ".h5", ".onnx", ".log", ".db"}
SECRET_PATTERNS = {
    "private key": re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "W&B API key": re.compile(r"(?i)wandb[_-]?api[_-]?key\s*[:=]\s*['\"]?[0-9a-f]{40}\b"),
    "hardcoded credential": re.compile(
        r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"
    ),
}
SUPPRESSIONS = re.compile(r"#\s*(noqa|type:\s*ignore|pragma:\s*no\s*cover)|\bfilterwarnings\s*=\s*ignore")
TUNABLE_ARGS = {"test_size", "random_state", "seed", "threshold", "n_estimators", "max_depth",
                "learning_rate", "alpha", "C", "q"}
MODEL_SAVE_CALLS = {"save_model", "dump", "log_model", "log_artifact", "register_model", "save"}
GATE_CALL = re.compile(r"(quality_gate|check_gate|enforce_gate)")
TRACKING_TOOLS = ("wandb", "mlflow")


@dataclass
class Check:
    """One piece of evidence for a rubric criterion.

    Attributes:
        criterion: Criterion number within its rubric.
        name: Short name of what was checked.
        status: PASS, FAIL, WARN or INFO.
        evidence: What was found, with file:line locations where possible.
        details: Optional list of individual findings (e.g. every untested raise).
    """

    criterion: int
    name: str
    status: str
    evidence: str
    details: list[str] = field(default_factory=list)


def status(ok: bool, failure: str = "FAIL") -> str:
    """Return ``PASS`` when ``ok``, otherwise ``failure`` (``FAIL`` or ``WARN``).

    Args:
        ok: Whether the evidence meets the bar.
        failure: Status to use when it does not.

    Returns:
        A status string.
    """
    return "PASS" if ok else failure


# ---------------------------------------------------------------- helpers

def run(cmd: list[str], root: Path) -> subprocess.CompletedProcess:
    """Run a command in the repository and capture its output.

    Args:
        cmd: Command and arguments.
        root: Repository root used as the working directory.

    Returns:
        The completed process (never raises on a non-zero exit code; a missing
        program gives return code 127).
    """
    try:
        return subprocess.run(cmd, cwd=root, capture_output=True, text=True)
    except OSError as exc:
        return subprocess.CompletedProcess(cmd, 127, "", str(exc))


def python_files(folder: Path) -> list[Path]:
    """List the Python files directly inside a folder, sorted.

    Args:
        folder: Folder to list, e.g. ``src``.

    Returns:
        Sorted ``*.py`` paths; empty if the folder does not exist.
    """
    return sorted(folder.glob("*.py")) if folder.is_dir() else []


def parse(path: Path) -> ast.Module | None:
    """Parse a Python file, returning None if it cannot be read or parsed.

    Args:
        path: Python source file.

    Returns:
        The parsed module, or ``None``.
    """
    try:
        return ast.parse(path.read_text(encoding="utf-8"))
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


def call_name(node: ast.Call) -> str:
    """Return the called function's last name, e.g. ``dump`` for ``joblib.dump(...)``.

    Args:
        node: A call node.

    Returns:
        The function or attribute name, or ``""`` for other callables.
    """
    if isinstance(node.func, ast.Attribute):
        return node.func.attr
    return node.func.id if isinstance(node.func, ast.Name) else ""


def read_text(path: Path) -> str:
    """Read a text file, returning ``""`` if it is missing or binary.

    Args:
        path: File to read.

    Returns:
        The file's text, or ``""``.
    """
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return ""


def load_yaml(path: Path) -> Any:
    """Parse a YAML file, returning ``None`` if it is missing or invalid.

    Args:
        path: YAML file.

    Returns:
        The parsed document, or ``None``.
    """
    try:
        return yaml.safe_load(read_text(path)) if path.is_file() else None
    except yaml.YAMLError:
        return None


@dataclass
class Repo:
    """A read-only snapshot of the repository that every check inspects.

    Expensive evidence (the test run) is computed once and shared, so auditing
    several rubrics in one go runs pytest a single time.

    Attributes:
        root: Repository root.
        skip_tests: If True, the test suite is not run.
    """

    root: Path
    skip_tests: bool = False

    @property
    def src(self) -> Path:
        """Return the pipeline source folder (``src/``)."""
        return self.root / "src"

    @property
    def tests(self) -> Path:
        """Return the tests folder (``tests/``)."""
        return self.root / "tests"

    @cached_property
    def files(self) -> list[str]:
        """Return the files Git tracks (empty outside a Git checkout)."""
        result = run(["git", "ls-files"], self.root)
        return result.stdout.splitlines() if result.returncode == 0 else []

    @cached_property
    def config_text(self) -> str:
        """Return the text of ``config.yaml`` (empty if missing)."""
        return read_text(self.root / "config.yaml")

    @cached_property
    def coverage(self) -> dict | None:
        """Return the coverage report of one pytest run, or None if skipped or impossible."""
        return None if self.skip_tests else coverage_data(self.root)

    @cached_property
    def workflows(self) -> dict[str, dict]:
        """Return the parsed GitHub Actions workflows, keyed by repository path."""
        folder = self.root / ".github" / "workflows"
        found = sorted(folder.glob("*.y*ml")) if folder.is_dir() else []
        return {self.rel(p): load_yaml(p) or {} for p in found}

    def rel(self, path: Path) -> str:
        """Return a forward-slash path relative to the repository root, e.g. ``src/main.py``."""
        return path.resolve().relative_to(self.root.resolve()).as_posix()

    def text_of(self, names: list[str]) -> str:
        """Concatenate the text of several repository files.

        Args:
            names: Repository-relative paths.

        Returns:
            Their joined text; missing files contribute nothing.
        """
        return "\n".join(read_text(self.root / name) for name in names)


# ---------------------------------------------------------------- GitHub (through the gh CLI)

def gh_json(repo: Repo, args: list[str]) -> Any:
    """Run a read-only ``gh`` command and parse its JSON output.

    Args:
        repo: Repository snapshot.
        args: Arguments after ``gh``, e.g. ``["pr", "list", "--json", "number"]``.

    Returns:
        The parsed JSON, or ``None`` if gh is missing, unauthenticated or the call fails.
    """
    if shutil.which("gh") is None:
        return None
    result = run(["gh", *args], repo.root)
    try:
        return json.loads(result.stdout) if result.returncode == 0 else None
    except json.JSONDecodeError:
        return None


def workflow_triggers(doc: dict) -> dict:
    """Return a workflow's ``on:`` section as a dictionary of event -> settings.

    PyYAML reads the bare key ``on`` as the boolean ``True``, so both keys are tried.

    Args:
        doc: Parsed workflow file.

    Returns:
        ``{"pull_request": {...}, "release": {...}}``; empty if there is none.
    """
    on = doc.get("on", doc.get(True)) if isinstance(doc, dict) else None
    if isinstance(on, str):
        return {on: None}
    if isinstance(on, list):
        return {event: None for event in on}
    return on if isinstance(on, dict) else {}


def workflow_commands(doc: dict) -> str:
    """Join every ``run:`` command and ``uses:`` action of a workflow into one text.

    Args:
        doc: Parsed workflow file.

    Returns:
        The commands, one per line.
    """
    jobs = (doc.get("jobs") or {}) if isinstance(doc, dict) else {}
    lines = []
    for job in jobs.values():
        for step in (job.get("steps") or []) if isinstance(job, dict) else []:
            lines += [str(step.get(key, "")) for key in ("run", "uses") if isinstance(step, dict)]
    return "\n".join(lines)


# ---------------------------------------------------------------- pipeline and configuration

def stage_modules(repo: Repo) -> list[str]:
    """Name the pipeline stages: src modules (other than main) that define a ``run`` function.

    Args:
        repo: Repository snapshot.

    Returns:
        Module names such as ``train``.
    """
    stages = []
    for path in python_files(repo.src):
        tree = parse(path)
        if path.stem != "main" and tree and any(isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
            stages.append(path.stem)
    return stages


def modular_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check that main.py exists, imports every stage and keeps its own functions few.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    tree = parse(repo.src / "main.py")
    if tree is None:
        return [Check(criterion, "main.py exists", "FAIL", "src/main.py missing or unreadable")]
    imported = {n.module.split(".")[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    stages = stage_modules(repo)
    missing = [s for s in stages if s not in imported]
    defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    return [
        Check(criterion, "main.py imports every pipeline stage", status(not missing),
              f"stages not imported by main.py: {missing}" if missing
              else f"imports all {len(stages)} stages with a run(): {sorted(stages)}"),
        Check(criterion, "main.py defines only orchestration functions", status(set(defs) <= {"run", "main"}, "WARN"),
              f"top-level functions in main.py: {defs}; read them to confirm they only call stages"),
    ]


def literal_settings(repo: Repo) -> list[str]:
    """Find numeric module constants and numeric keyword arguments that look like settings.

    Args:
        repo: Repository snapshot.

    Returns:
        ``file:line name=value`` entries for a human to review.
    """
    hits = []
    for path in python_files(repo.src):
        for node in ast.walk(parse(path) or ast.Module(body=[], type_ignores=[])):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, (int, float)) and not isinstance(node.value.value, bool):
                names = [t.id for t in node.targets if isinstance(t, ast.Name) and t.id.isupper()]
                hits += [f"{repo.rel(path)}:{node.lineno} {n}={node.value.value}" for n in names]
            elif isinstance(node, ast.keyword) and node.arg in TUNABLE_ARGS and isinstance(node.value, ast.Constant):
                hits.append(f"{repo.rel(path)}:{node.value.lineno} {node.arg}={node.value.value}")
    return hits


def hardcoded_settings_check(repo: Repo, criterion: int) -> Check:
    """Flag numeric constants and tunable arguments in src/ for review.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The check (WARN with the list when anything is found).
    """
    literals = literal_settings(repo)
    return Check(criterion, "no settings hardcoded in code", status(not literals, "WARN"),
                 f"{len(literals)} numeric constants/arguments to review" if literals else "none found", literals)


def config_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check config.yaml, .env handling and settings hardcoded in code.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    ignored = run(["git", "check-ignore", "-q", ".env"], repo.root).returncode == 0
    env_tracked = [f for f in repo.files
                   if Path(f).name.startswith(".env") and not f.endswith((".example", ".template"))]
    reads_env = [repo.rel(p) for p in python_files(repo.src)
                 if re.search(r"load_dotenv|os\.environ|os\.getenv", read_text(p))]
    has_config = (repo.root / "config.yaml").is_file()
    return [
        Check(criterion, "config.yaml exists", status(has_config),
              "config.yaml found" if has_config else "no config.yaml at the repository root"),
        Check(criterion, ".env is git-ignored and untracked", status(ignored and not env_tracked),
              f".env ignored={ignored}; tracked .env files={env_tracked}"),
        Check(criterion, ".env.example documents the secret names", status(".env.example" in repo.files, "WARN"),
              ".env.example tracked" if ".env.example" in repo.files
              else "no .env.example to show which secrets exist"),
        Check(criterion, "secrets are read from the environment", "PASS" if reads_env else "INFO",
              f"modules reading env vars: {reads_env}" if reads_env
              else "no module reads secrets yet (load_dotenv / os.environ); fine only if no secret is needed"),
        hardcoded_settings_check(repo, criterion),
    ]


# ---------------------------------------------------------------- logging

def uses_module_logger(tree: ast.Module) -> bool:
    """Tell whether a function uses a ``logger`` it did not receive as a parameter.

    A helper that logs through the caller's logger (passed in) needs no module logger of its own.

    Args:
        tree: Parsed module.

    Returns:
        ``True`` if some function relies on a module-level ``logger``.
    """
    for func in (n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)):
        params = {a.arg for a in func.args.args + func.args.kwonlyargs}
        if "logger" not in params and any(isinstance(n, ast.Name) and n.id == "logger" for n in ast.walk(func)):
            return True
    return False


def logging_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check for print calls, per-module loggers, and console plus file output ("dual logging").

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    prints, no_logger = [], []
    for path in python_files(repo.src):
        tree = parse(path)
        if tree is None:
            continue
        prints += [f"{repo.rel(path)}:{n.lineno}" for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"]
        if uses_module_logger(tree) and "getLogger(__name__)" not in read_text(path):
            no_logger.append(repo.rel(path))
    source = "\n".join(read_text(p) for p in python_files(repo.src))
    has_file, has_console = "FileHandler" in source, "StreamHandler" in source
    return [
        Check(criterion, "no print() in pipeline code", status(not prints),
              f"{len(prints)} print call(s)" if prints else "no print calls in src/", prints),
        Check(criterion, "modules log through getLogger(__name__)", status(not no_logger),
              f"modules logging without a named logger: {no_logger}" if no_logger else "every logging module has one"),
        Check(criterion, "logs go to the console and a file", status(has_file and has_console),
              f"StreamHandler={has_console}, FileHandler={has_file}, "
              f"log_file in config={'log_file' in repo.config_text}"),
    ]


# ---------------------------------------------------------------- testing and code quality

def coverage_data(root: Path) -> dict | None:
    """Run the test suite with branch coverage and return coverage.py's JSON report.

    Args:
        root: Repository root.

    Returns:
        The parsed report plus ``_pytest_tail`` (last output line) and
        ``_pytest_failed``, or ``None`` if pytest or pytest-cov could not produce one.
    """
    with tempfile.TemporaryDirectory() as tmp:
        report = Path(tmp) / "coverage.json"
        result = run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--cov=src", "--cov-branch",
                      f"--cov-report=json:{report}"], root)
        if not report.is_file():
            return None
        data = json.loads(report.read_text(encoding="utf-8"))
    lines = [line for line in result.stdout.splitlines() if line.strip()]
    data["_pytest_tail"] = lines[-1] if lines else ""
    data["_pytest_failed"] = result.returncode != 0
    return data


def untested_raises(repo: Repo, data: dict) -> list[str]:
    """List raise statements in src that no test ever executed.

    Args:
        repo: Repository snapshot.
        data: coverage.py JSON report.

    Returns:
        ``file:line`` entries for every raise the tests never reach.
    """
    executed = {Path(name).as_posix(): set(info.get("executed_lines", [])) for name, info in data["files"].items()}
    missing = []
    for path in python_files(repo.src):
        lines = executed.get(repo.rel(path), set())
        tree = parse(path) or ast.Module(body=[], type_ignores=[])
        missing += [f"{repo.rel(path)}:{n.lineno}" for n in ast.walk(tree)
                    if isinstance(n, ast.Raise) and n.lineno not in lines]
    return missing


def testing_checks(repo: Repo, criterion: int, target: float, raises: bool = True) -> list[Check]:
    """Check the suite passes, branch coverage meets the target and (optionally) every raise runs.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.
        target: Required coverage percentage, as pytest prints it with ``--cov-branch``.
        raises: Also check that every raise in src/ is executed by a test.

    Returns:
        The checks.
    """
    if repo.skip_tests:
        return [Check(criterion, "tests and coverage", "WARN", "skipped (--skip-tests); run without it before grading")]
    data = repo.coverage
    if data is None:
        return [Check(criterion, "tests and coverage", "FAIL",
                      "pytest with --cov did not produce a report; is pytest-cov installed?")]
    totals = data["totals"]
    combined = totals["percent_covered"]
    branches = 100.0 * totals["covered_branches"] / totals["num_branches"] if totals["num_branches"] else 100.0
    checks = [
        Check(criterion, "test suite passes", status(not data["_pytest_failed"]), data["_pytest_tail"]),
        Check(criterion, f"coverage with --cov-branch >= {target:.0f}%", status(combined >= target),
              f"{combined:.1f}% (pytest's figure, lines + branches); branches alone {branches:.1f}% "
              f"({totals['covered_branches']}/{totals['num_branches']})"),
    ]
    if raises:
        missing = untested_raises(repo, data)
        checks.append(Check(criterion, "every raise is executed by a test", status(not missing),
                            f"{len(missing)} raise statement(s) never reached by a test" if missing
                            else "every raise in src/ is reached", missing))
    return checks


def flake8_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check flake8 passes with the committed config and nothing is suppressed.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    lint = run([sys.executable, "-m", "flake8"], repo.root)
    problems = [line for line in lint.stdout.splitlines() if line.strip()]
    ok = lint.returncode == 0 and not lint.stderr.strip()
    hidden = []
    for name in repo.files:
        if name.endswith((".py", ".cfg", ".ini", ".toml")) or name == ".flake8":
            hidden += [f"{name}:{number}" for number, line in enumerate(read_text(repo.root / name).splitlines(), 1)
                       if SUPPRESSIONS.search(line) or re.match(r"\s*(extend-)?ignore\s*=|\s*per-file-ignores", line)]
    return [
        Check(criterion, "flake8 clean with the committed config", status(ok),
              "no findings" if ok else f"{len(problems)} finding(s) {lint.stderr.strip()[:200]}", problems[:30]),
        Check(criterion, "no lint/coverage suppressions", status(not hidden),
              f"{len(hidden)} suppression(s)" if hidden else "none", hidden),
    ]


def git_hygiene_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check that no secrets and no data, model or log files are tracked by Git.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    leaks = []
    for name in repo.files:
        text = read_text(repo.root / name)
        leaks += [f"{name}: {label}" for label, pattern in SECRET_PATTERNS.items() if pattern.search(text)]
    data_files = [f for f in repo.files if Path(f).suffix.lower() in DATA_SUFFIXES]
    return [
        Check(criterion, "no secrets in Git", status(not leaks), "; ".join(leaks) if leaks else "none found"),
        Check(criterion, "no data, model or log files in Git", status(not data_files),
              f"tracked: {data_files}" if data_files else "none tracked"),
    ]


# ---------------------------------------------------------------- data versioning

def dvc_remote(root: Path) -> str:
    """Return the default DVC remote URL from .dvc/config, or ``""``.

    Args:
        root: Repository root.

    Returns:
        The remote URL, e.g. ``https://dagshub.com/user/repo.dvc``.
    """
    config = configparser.ConfigParser()
    config.read([root / ".dvc" / "config", root / ".dvc" / "config.local"], encoding="utf-8")
    default = config.get("core", "remote", fallback="")
    section = f"'remote \"{default}\"'" if default else ""
    for name in config.sections():
        if name.startswith("'remote") and (not section or name == section):
            return config.get(name, "url", fallback="")
    return ""


def dvc_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check DVC is initialised, data is tracked through pointers, and the remote is DagsHub.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    pointers = [f for f in repo.files if f.endswith(".dvc") or Path(f).name in {"dvc.yaml", "dvc.lock"}]
    remote = dvc_remote(repo.root)
    requirements = repo.text_of(["requirements.txt", "requirements-dev.txt", "environment.yml"])
    return [
        Check(criterion, "DVC initialised (.dvc/config tracked)", status(".dvc/config" in repo.files),
              ".dvc/config tracked" if ".dvc/config" in repo.files else "no .dvc/config in Git (run dvc init)"),
        Check(criterion, "DVC pointer files in Git", status(bool(pointers)),
              f"{pointers}" if pointers else "no *.dvc / dvc.yaml / dvc.lock tracked"),
        Check(criterion, "DVC remote on DagsHub", status("dagshub.com" in remote),
              f"remote url: {remote}" if remote else "no DVC remote configured"),
        Check(criterion, "dvc pinned in the environment", status(bool(re.search(r"(?im)^\s*-?\s*dvc(\[[^\]]*\])?[=]=?",
                                                                                requirements)), "WARN"),
              "dvc pinned" if "dvc" in requirements.lower() else "dvc not listed"),
    ]


# ---------------------------------------------------------------- tracking and registry

def source_texts(repo: Repo) -> dict[str, str]:
    """Return the text of every tracked Python file outside tests/, keyed by path.

    Args:
        repo: Repository snapshot.

    Returns:
        ``{"src/main.py": "...", "api/app.py": "..."}``.
    """
    return {f: read_text(repo.root / f) for f in repo.files
            if f.endswith(".py") and not f.startswith(("tests/", ".claude/"))}


def tracking_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check for W&B or MLflow runs, model registration and a "prod" alias.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    source = source_texts(repo)
    tools = sorted({t for t in TRACKING_TOOLS for text in source.values() if re.search(rf"\bimport {t}\b", text)})
    registers = [f for f, t in source.items() if re.search(r"register_model|link_artifact|log_model|log_artifact", t)]
    aliased = [f for f, t in source.items()
               if re.search(r"set_registered_model_alias|aliases\s*=", t) and re.search(r"['\"]prod['\"]", t)]
    return [
        Check(criterion, "runs tracked with W&B or MLflow", status(bool(tools)),
              f"imports: {tools}" if tools else "neither wandb nor mlflow is imported"),
        Check(criterion, "model logged / registered", status(bool(registers)),
              f"in {registers}" if registers else "no log_model / register_model / link_artifact call"),
        Check(criterion, 'registered model aliased "prod"', status(bool(aliased)),
              f"in {aliased}" if aliased else 'no "prod" alias set on a registered model'),
    ]


# ---------------------------------------------------------------- quality gate

def gate_order(tree: ast.Module) -> tuple[list[int], list[int]]:
    """Find the lines of quality-gate calls and model-saving calls in a module.

    Args:
        tree: Parsed module, normally main.py.

    Returns:
        ``(gate call lines, model save call lines)``.
    """
    gates, saves = [], []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            name = call_name(node)
            if GATE_CALL.search(name):
                gates.append(node.lineno)
            elif name in MODEL_SAVE_CALLS:
                saves.append(node.lineno)
    return sorted(gates), sorted(saves)


def gate_failure_tests(repo: Repo) -> list[str]:
    """Find tests that make the gate fail and assert no model file exists afterwards.

    Both must happen in the same test function, so the evidence is about the gate and not an
    unrelated file check.

    Args:
        repo: Repository snapshot.

    Returns:
        ``file::test_name`` entries.
    """
    found = []
    for path in python_files(repo.tests):
        text = read_text(path)
        for func in (n for n in ast.walk(parse(path) or ast.Module(body=[], type_ignores=[]))
                     if isinstance(n, ast.FunctionDef) and n.name.startswith("test")):
            body = ast.get_source_segment(text, func) or ""
            fails = re.search(r"gate.*fail|fail.*gate", body, re.I | re.S)
            absent = re.search(r"not\s+[^\n]*\.(exists|is_file)\(\)|\.(exists|is_file)\(\)\s*(is|==)\s*False", body)
            if fails and absent and re.search(r"model", body, re.I):
                found.append(f"{path.name}::{func.name}")
    return found


def gate_checks(repo: Repo, criterion: int) -> list[Check]:
    """Check the gate is configured, runs before any model is saved, and is tested.

    Args:
        repo: Repository snapshot.
        criterion: Criterion number to report under.

    Returns:
        The checks.
    """
    tree = parse(repo.src / "main.py")
    gates, saves = gate_order(tree) if tree else ([], [])
    early = [line for line in saves if gates and line < gates[0]]
    proofs = gate_failure_tests(repo)
    configured = "quality_gate" in repo.config_text
    return [
        Check(criterion, "quality gate configured", status(configured),
              "quality_gate section in config.yaml" if configured else "no quality_gate in config.yaml"),
        Check(criterion, "gate checked in main.py", status(bool(gates)),
              f"gate call at src/main.py:{gates}" if gates else "main.py never calls a quality-gate function"),
        Check(criterion, "no model saved before the gate passes", status(not early and not (saves and not gates)),
              f"model saved at src/main.py:{early} before the gate at line {gates[0]}" if early
              else f"saves at {saves}, gate at {gates}"),
        Check(criterion, "a test proves a failed gate saves no model", status(bool(proofs)),
              f"{proofs}" if proofs else "no test makes the gate fail and then asserts the model file does not exist"),
    ]
