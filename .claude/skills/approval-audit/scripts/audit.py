"""Collect objective evidence for the production-readiness rubric (approval-audit skill).

Runs the checks that a script can decide reliably and prints one row per check, grouped by
criterion. It never changes the repository. Judgement calls (is main.py *only* orchestrating?
is a setting a business constant or a tunable?) are left to the person or agent reading the
output, guided by references/criteria.md.

Usage (from the repository root):
    python .claude/skills/approval-audit/scripts/audit.py [--json out.json] [--skip-tests]

Status meanings: PASS (evidence meets the bar), FAIL (evidence breaks it), WARN (needs a human
look), INFO (context only).
"""
from __future__ import annotations

import argparse
import ast
import configparser
import json
import re
import subprocess
import sys
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path

CRITERIA = {
    1: "Modular pipeline",
    2: "Configuration and secrets",
    3: "Logging",
    4: "Testing",
    5: "Code quality and security",
    6: "Data versioning",
    7: "Tracking and registry",
    8: "Quality gate",
}
COVERAGE_TARGET = 90.0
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


@dataclass
class Check:
    """One piece of evidence for a rubric criterion.

    Attributes:
        criterion: Rubric number, 1 to 8.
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


# ---------------------------------------------------------------- helpers

def run(cmd: list[str], root: Path) -> subprocess.CompletedProcess:
    """Run a command in the repository and capture its output.

    Args:
        cmd: Command and arguments.
        root: Repository root used as the working directory.

    Returns:
        The completed process (never raises on a non-zero exit code).
    """
    return subprocess.run(cmd, cwd=root, capture_output=True, text=True)


def tracked_files(root: Path) -> list[str]:
    """List the files Git tracks.

    Args:
        root: Repository root.

    Returns:
        Repository-relative paths; empty if this is not a Git checkout.
    """
    result = run(["git", "ls-files"], root)
    return result.stdout.splitlines() if result.returncode == 0 else []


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


def rel(path: Path, root: Path) -> str:
    """Return a forward-slash path relative to the repository root.

    Args:
        path: Absolute or relative path.
        root: Repository root.

    Returns:
        E.g. ``src/main.py``.
    """
    return path.resolve().relative_to(root.resolve()).as_posix()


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


# ---------------------------------------------------------------- 1. modular pipeline

def stage_modules(src: Path) -> list[str]:
    """Name the pipeline stages: src modules (other than main) that define a ``run`` function.

    Args:
        src: Source folder.

    Returns:
        Module names such as ``train``.
    """
    stages = []
    for path in python_files(src):
        tree = parse(path)
        if path.stem != "main" and tree and any(
                isinstance(n, ast.FunctionDef) and n.name == "run" for n in tree.body):
            stages.append(path.stem)
    return stages


def check_modular(root: Path, src: Path) -> list[Check]:
    """Check that main.py exists, imports every stage and keeps its own functions few.

    Args:
        root: Repository root.
        src: Source folder.

    Returns:
        Checks for criterion 1.
    """
    main = src / "main.py"
    tree = parse(main)
    if tree is None:
        return [Check(1, "main.py exists", "FAIL", f"{rel(main, root) if main.exists() else 'src/main.py'} missing")]
    imported = {n.module.split(".")[-1] for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module}
    missing = [s for s in stage_modules(src) if s not in imported]
    defs = [n.name for n in tree.body if isinstance(n, ast.FunctionDef)]
    return [
        Check(1, "main.py imports every pipeline stage", "FAIL" if missing else "PASS",
              f"stages not imported by main.py: {missing}" if missing
              else f"imports all {len(stage_modules(src))} stages with a run(): {sorted(stage_modules(src))}"),
        Check(1, "main.py defines only orchestration functions", "PASS" if set(defs) <= {"run", "main"} else "WARN",
              f"top-level functions in main.py: {defs}; read them to confirm they only call stages"),
    ]


# ---------------------------------------------------------------- 2. configuration and secrets

def literal_settings(src: Path, root: Path) -> list[str]:
    """Find numeric module constants and numeric keyword arguments that look like settings.

    Args:
        src: Source folder.
        root: Repository root.

    Returns:
        ``file:line name=value`` entries for a human to review.
    """
    hits = []
    for path in python_files(src):
        for node in ast.walk(parse(path) or ast.Module(body=[], type_ignores=[])):
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant) \
                    and isinstance(node.value.value, (int, float)) and not isinstance(node.value.value, bool):
                names = [t.id for t in node.targets if isinstance(t, ast.Name) and t.id.isupper()]
                hits += [f"{rel(path, root)}:{node.lineno} {n}={node.value.value}" for n in names]
            elif isinstance(node, ast.keyword) and node.arg in TUNABLE_ARGS and isinstance(node.value, ast.Constant):
                hits.append(f"{rel(path, root)}:{node.value.lineno} {node.arg}={node.value.value}")
    return hits


def check_config(root: Path, src: Path, files: list[str]) -> list[Check]:
    """Check config.yaml, .env handling and settings hardcoded in code.

    Args:
        root: Repository root.
        src: Source folder.
        files: Tracked files.

    Returns:
        Checks for criterion 2.
    """
    ignored = run(["git", "check-ignore", "-q", ".env"], root).returncode == 0
    env_tracked = [f for f in files if Path(f).name.startswith(".env") and not f.endswith((".example", ".template"))]
    reads_env = [rel(p, root) for p in python_files(src)
                 if re.search(r"load_dotenv|os\.environ|os\.getenv", read_text(p))]
    literals = literal_settings(src, root)
    return [
        Check(2, "config.yaml exists", "PASS" if (root / "config.yaml").is_file() else "FAIL",
              "config.yaml found" if (root / "config.yaml").is_file() else "no config.yaml at the repository root"),
        Check(2, ".env is git-ignored and untracked", "PASS" if ignored and not env_tracked else "FAIL",
              f".env ignored={ignored}; tracked .env files={env_tracked}"),
        Check(2, ".env.example documents the secret names", "PASS" if ".env.example" in files else "WARN",
              ".env.example tracked" if ".env.example" in files else "no .env.example to show which secrets exist"),
        Check(2, "secrets are read from the environment", "PASS" if reads_env else "INFO",
              f"modules reading env vars: {reads_env}" if reads_env
              else "no module reads secrets yet (load_dotenv / os.environ); fine only if no secret is needed"),
        Check(2, "no settings hardcoded in code", "WARN" if literals else "PASS",
              f"{len(literals)} numeric constants/arguments to review" if literals else "none found", literals),
    ]


# ---------------------------------------------------------------- 3. logging

def uses_module_logger(tree: ast.Module) -> bool:
    """Tell whether a function uses a ``logger`` it did not receive as a parameter.

    A helper that logs through the caller's logger (passed in) needs no
    module logger of its own.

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


def check_logging(root: Path, src: Path, cfg_text: str) -> list[Check]:
    """Check for print calls, per-module loggers, and console plus file output.

    Args:
        root: Repository root.
        src: Source folder.
        cfg_text: Text of config.yaml (may be empty).

    Returns:
        Checks for criterion 3.
    """
    prints, no_logger = [], []
    for path in python_files(src):
        tree = parse(path)
        if tree is None:
            continue
        prints += [f"{rel(path, root)}:{n.lineno}" for n in ast.walk(tree)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "print"]
        if uses_module_logger(tree) and "getLogger(__name__)" not in read_text(path):
            no_logger.append(rel(path, root))
    source = "\n".join(read_text(p) for p in python_files(src))
    has_file = "FileHandler" in source or "RotatingFileHandler" in source
    has_console = "StreamHandler" in source
    return [
        Check(3, "no print() in pipeline code", "FAIL" if prints else "PASS",
              f"{len(prints)} print call(s)" if prints else "no print calls in src/", prints),
        Check(3, "modules log through getLogger(__name__)", "FAIL" if no_logger else "PASS",
              f"modules logging without a named logger: {no_logger}" if no_logger else "every logging module has one"),
        Check(3, "logs go to the console and a file", "PASS" if has_file and has_console else "FAIL",
              f"StreamHandler={has_console}, FileHandler={has_file}, log_file in config={'log_file' in cfg_text}"),
    ]


# ---------------------------------------------------------------- 4. testing

def coverage_data(root: Path) -> dict | None:
    """Run the test suite with branch coverage and return coverage.py's JSON report.

    Args:
        root: Repository root.

    Returns:
        The parsed report plus ``_pytest_tail`` (last output line), or ``None``
        if pytest or pytest-cov could not produce one.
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


def executed_lines(data: dict, root: Path) -> dict[str, set[int]]:
    """Map each covered file to the line numbers the tests executed.

    Args:
        data: coverage.py JSON report.
        root: Repository root.

    Returns:
        ``{"src/train.py": {12, 13, ...}}``.
    """
    return {Path(name).as_posix(): set(info.get("executed_lines", [])) for name, info in data["files"].items()}


def untested_raises(src: Path, root: Path, executed: dict[str, set[int]]) -> list[str]:
    """List raise statements in src that no test ever executed.

    Args:
        src: Source folder.
        root: Repository root.
        executed: Output of :func:`executed_lines`.

    Returns:
        ``file:line`` entries for every raise the tests never reach.
    """
    missing = []
    for path in python_files(src):
        lines = executed.get(rel(path, root), set())
        tree = parse(path) or ast.Module(body=[], type_ignores=[])
        missing += [f"{rel(path, root)}:{n.lineno}" for n in ast.walk(tree)
                    if isinstance(n, ast.Raise) and n.lineno not in lines]
    return missing


def check_testing(root: Path, src: Path, skip: bool) -> list[Check]:
    """Check branch coverage against the target and that every raise is exercised.

    Args:
        root: Repository root.
        src: Source folder.
        skip: If True, do not run the test suite.

    Returns:
        Checks for criterion 4.
    """
    if skip:
        return [Check(4, "tests and coverage", "WARN", "skipped (--skip-tests); run without it before grading")]
    data = coverage_data(root)
    if data is None:
        return [Check(4, "tests and coverage", "FAIL",
                      "pytest with --cov did not produce a report; is pytest-cov installed?")]
    totals = data["totals"]
    combined = totals["percent_covered"]
    branches = 100.0 * totals["covered_branches"] / totals["num_branches"] if totals["num_branches"] else 100.0
    missing = untested_raises(src, root, executed_lines(data, root))
    return [
        Check(4, "test suite passes", "FAIL" if data["_pytest_failed"] else "PASS", data["_pytest_tail"]),
        Check(4, f"coverage with --cov-branch >= {COVERAGE_TARGET:.0f}%",
              "PASS" if combined >= COVERAGE_TARGET else "FAIL",
              f"{combined:.1f}% (pytest's figure, lines + branches); branches alone {branches:.1f}% "
              f"({totals['covered_branches']}/{totals['num_branches']})"),
        Check(4, "every raise is executed by a test", "FAIL" if missing else "PASS",
              f"{len(missing)} raise statement(s) never reached by a test" if missing
              else "every raise in src/ is reached", missing),
    ]


# ---------------------------------------------------------------- 5. code quality and security

def suppressions(root: Path, files: list[str]) -> list[str]:
    """Find lint, type or coverage suppressions in tracked code and config.

    Args:
        root: Repository root.
        files: Tracked files.

    Returns:
        ``file:line`` entries.
    """
    hits = []
    for name in files:
        if name.endswith((".py", ".cfg", ".ini", ".toml")) or name == ".flake8":
            for number, line in enumerate(read_text(root / name).splitlines(), 1):
                if SUPPRESSIONS.search(line) or re.match(r"\s*(extend-)?ignore\s*=|\s*per-file-ignores", line):
                    hits.append(f"{name}:{number}")
    return hits


def secrets_in(root: Path, files: list[str]) -> list[str]:
    """Scan tracked text files for secret-looking values.

    Args:
        root: Repository root.
        files: Tracked files.

    Returns:
        ``file: pattern`` entries.
    """
    found = []
    for name in files:
        text = read_text(root / name)
        found += [f"{name}: {label}" for label, pattern in SECRET_PATTERNS.items() if pattern.search(text)]
    return found


def check_quality(root: Path, files: list[str]) -> list[Check]:
    """Check flake8, suppressions, and that no secrets or data files are tracked.

    Args:
        root: Repository root.
        files: Tracked files.

    Returns:
        Checks for criterion 5.
    """
    lint = run([sys.executable, "-m", "flake8"], root)
    problems = [line for line in lint.stdout.splitlines() if line.strip()]
    data_files = [f for f in files if Path(f).suffix.lower() in DATA_SUFFIXES]
    hidden = suppressions(root, files)
    leaks = secrets_in(root, files)
    flake8_ok = lint.returncode == 0 and not lint.stderr.strip()
    return [
        Check(5, "flake8 clean with the committed config", "PASS" if flake8_ok else "FAIL",
              "no findings" if flake8_ok else f"{len(problems)} finding(s) {lint.stderr.strip()[:200]}", problems[:30]),
        Check(5, "no lint/coverage suppressions", "FAIL" if hidden else "PASS",
              f"{len(hidden)} suppression(s)" if hidden else "none", hidden),
        Check(5, "no secrets in Git", "FAIL" if leaks else "PASS", "none found" if not leaks else "; ".join(leaks)),
        Check(5, "no data, model or log files in Git", "FAIL" if data_files else "PASS",
              f"tracked: {data_files}" if data_files else "none tracked"),
    ]


# ---------------------------------------------------------------- 6. data versioning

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


def check_dvc(root: Path, files: list[str]) -> list[Check]:
    """Check DVC is initialised, data is tracked through pointers, and the remote is DagsHub.

    Args:
        root: Repository root.
        files: Tracked files.

    Returns:
        Checks for criterion 6.
    """
    pointers = [f for f in files if f.endswith(".dvc") or Path(f).name in {"dvc.yaml", "dvc.lock"}]
    remote = dvc_remote(root)
    requirements = read_text(root / "requirements.txt") + read_text(root / "requirements-dev.txt")
    return [
        Check(6, "DVC initialised (.dvc/config tracked)", "PASS" if ".dvc/config" in files else "FAIL",
              ".dvc/config tracked" if ".dvc/config" in files else "no .dvc/config in Git (run dvc init)"),
        Check(6, "DVC pointer files in Git", "PASS" if pointers else "FAIL",
              f"{pointers}" if pointers else "no *.dvc / dvc.yaml / dvc.lock tracked"),
        Check(6, "DVC remote on DagsHub", "PASS" if "dagshub.com" in remote else "FAIL",
              f"remote url: {remote}" if remote else "no DVC remote configured"),
        Check(6, "dvc pinned in requirements", "PASS" if re.search(r"(?im)^dvc(\[[^\]]*\])?==", requirements)
              else "WARN", "dvc pinned" if "dvc" in requirements.lower() else "dvc not listed"),
    ]


# ---------------------------------------------------------------- 7. tracking and registry

def check_tracking(root: Path, src: Path) -> list[Check]:
    """Check for W&B or MLflow runs, model registration and a "prod" alias.

    Args:
        root: Repository root.
        src: Source folder.

    Returns:
        Checks for criterion 7.
    """
    source = {rel(p, root): read_text(p) for p in python_files(src)}
    tool = sorted({t for t in ("wandb", "mlflow") for text in source.values() if re.search(rf"\bimport {t}\b", text)})
    registers = [f for f, t in source.items() if re.search(r"register_model|link_artifact|log_model|log_artifact", t)]
    aliased = [f for f, t in source.items()
               if re.search(r"set_registered_model_alias|aliases\s*=", t) and re.search(r"['\"]prod['\"]", t)]
    return [
        Check(7, "runs tracked with W&B or MLflow", "PASS" if tool else "FAIL",
              f"imports: {tool}" if tool else "neither wandb nor mlflow is imported in src/"),
        Check(7, "model logged / registered", "PASS" if registers else "FAIL",
              f"in {registers}" if registers else "no log_model / register_model / link_artifact call"),
        Check(7, 'registered model aliased "prod"', "PASS" if aliased else "FAIL",
              f"in {aliased}" if aliased else 'no "prod" alias set on a registered model'),
    ]


# ---------------------------------------------------------------- 8. quality gate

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


def gate_failure_tests(tests: Path) -> list[str]:
    """Find tests that make the gate fail and assert no model file exists afterwards.

    Both must happen in the same test function, so the evidence is about the
    gate and not an unrelated file check.

    Args:
        tests: Tests folder.

    Returns:
        ``file::test_name`` entries.
    """
    found = []
    for path in python_files(tests):
        text = read_text(path)
        for func in (n for n in ast.walk(parse(path) or ast.Module(body=[], type_ignores=[]))
                     if isinstance(n, ast.FunctionDef) and n.name.startswith("test")):
            body = ast.get_source_segment(text, func) or ""
            fails = re.search(r"gate.*fail|fail.*gate", body, re.I | re.S)
            absent = re.search(r"not\s+[^\n]*\.(exists|is_file)\(\)|\.(exists|is_file)\(\)\s*(is|==)\s*False", body)
            if fails and absent and re.search(r"model", body, re.I):
                found.append(f"{path.name}::{func.name}")
    return found


def check_gate(root: Path, src: Path, cfg_text: str, tests: Path) -> list[Check]:
    """Check the gate is configured, runs before any model is saved, and is tested.

    Args:
        root: Repository root.
        src: Source folder.
        cfg_text: Text of config.yaml.
        tests: Tests folder.

    Returns:
        Checks for criterion 8.
    """
    tree = parse(src / "main.py")
    gates, saves = gate_order(tree) if tree else ([], [])
    early = [line for line in saves if gates and line < gates[0]]
    proofs = gate_failure_tests(tests)
    return [
        Check(8, "quality gate configured", "PASS" if "quality_gate" in cfg_text else "FAIL",
              "quality_gate section in config.yaml" if "quality_gate" in cfg_text
              else "no quality_gate in config.yaml"),
        Check(8, "gate checked in main.py", "PASS" if gates else "FAIL",
              f"gate call at src/main.py:{gates}" if gates else "main.py never calls a quality-gate function"),
        Check(8, "no model saved before the gate passes", "FAIL" if early or (saves and not gates) else "PASS",
              f"model saved at src/main.py:{early} before the gate at line {gates[0]}" if early
              else f"saves at {saves}, gate at {gates}"),
        Check(8, "a test proves a failed gate saves no model", "PASS" if proofs else "FAIL",
              f"{proofs}" if proofs else "no test makes the gate fail and then asserts the model file does not exist"),
    ]


# ---------------------------------------------------------------- report

def audit(root: Path, skip_tests: bool) -> list[Check]:
    """Run every check against a repository.

    Args:
        root: Repository root.
        skip_tests: If True, skip running the test suite (criterion 4).

    Returns:
        All checks, ordered by criterion.
    """
    src, tests = root / "src", root / "tests"
    files = tracked_files(root)
    cfg_text = read_text(root / "config.yaml")
    return [*check_modular(root, src), *check_config(root, src, files), *check_logging(root, src, cfg_text),
            *check_testing(root, src, skip_tests), *check_quality(root, files), *check_dvc(root, files),
            *check_tracking(root, src), *check_gate(root, src, cfg_text, tests)]


def to_markdown(checks: list[Check]) -> str:
    """Render the checks as a Markdown evidence table per criterion.

    Args:
        checks: Output of :func:`audit`.

    Returns:
        Markdown text.
    """
    out = ["# Approval audit: automated evidence", ""]
    for number, title in CRITERIA.items():
        rows = [c for c in checks if c.criterion == number]
        out += [f"## {number}. {title}", "", "| Status | Check | Evidence |", "| --- | --- | --- |"]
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
    parser = argparse.ArgumentParser(description="Collect evidence for the production-readiness rubric.")
    parser.add_argument("--root", type=Path, default=Path.cwd(), help="Repository root (default: current folder)")
    parser.add_argument("--json", type=Path, help="Also write every check as JSON to this file")
    parser.add_argument("--skip-tests", action="store_true",
                        help="Do not run pytest (criterion 4 shows WARN)")
    parser.add_argument("--strict", action="store_true", help="Exit with code 1 if any check FAILs")
    args = parser.parse_args(argv)
    checks = audit(args.root, args.skip_tests)
    print(to_markdown(checks))
    if args.json:
        args.json.write_text(json.dumps([asdict(c) for c in checks], indent=2), encoding="utf-8")
    return 1 if args.strict and any(c.status == "FAIL" for c in checks) else 0


if __name__ == "__main__":
    sys.exit(main())
