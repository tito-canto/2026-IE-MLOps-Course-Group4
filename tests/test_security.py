"""Check that no secrets, personal data or generated artifacts are tracked by Git."""
import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
# Data, models and logs may hold personal data and are recreated by the pipeline.
GENERATED_SUFFIXES = {".csv", ".joblib", ".pkl", ".pickle", ".parquet", ".xlsx", ".xls", ".log"}
SECRET_PATTERNS = {
    "private key": re.compile("-----BEGIN [A-Z ]*" + "PRIVATE KEY-----"),
    "AWS access key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}\b"),
    "hardcoded credential": re.compile(
        r"(?i)\b(api[_-]?key|secret|password|passwd|token)\b\s*[:=]\s*['\"][^'\"\s]{8,}['\"]"
    ),
}


def tracked_files() -> list[str]:
    """Return the repository's tracked file paths, skipping the test outside a Git checkout.

    Returns:
        Paths relative to the repository root, as ``git ls-files`` prints them.
    """
    try:
        listing = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("not a Git checkout, so there are no tracked files to check")
    return listing.stdout.splitlines()


def find_secrets(text: str) -> list[str]:
    """Name the secret patterns that occur in ``text``.

    Args:
        text: File contents to scan.

    Returns:
        Sorted pattern names found, e.g. ``["AWS access key"]``; empty when clean.
    """
    return sorted(name for name, pattern in SECRET_PATTERNS.items() if pattern.search(text))


def test_env_file_is_ignored_and_never_tracked():
    """.env (real secrets) is git-ignored and not tracked; only .env.example is."""
    files = tracked_files()
    ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode == 0
    assert ignored, ".env must be listed in .gitignore"
    assert [f for f in files if Path(f).name.startswith(".env") and f != ".env.example"] == []


def test_no_data_model_or_log_files_are_tracked():
    """Data, model and log files never reach Git; only README files in those folders do."""
    tracked = [f for f in tracked_files() if Path(f).suffix.lower() in GENERATED_SUFFIXES]
    assert tracked == []


def test_notebooks_are_committed_without_outputs():
    """Notebook outputs can print rows of personal data, so they are cleared before committing."""
    with_outputs = [
        f for f in tracked_files() if f.endswith(".ipynb")
        and any(cell.get("outputs") for cell in json.loads((ROOT / f).read_text(encoding="utf-8"))["cells"])
    ]
    assert with_outputs == []


def test_no_tracked_file_contains_a_secret():
    """No tracked text file contains a private key, access token or hardcoded credential."""
    found = {}
    for name in tracked_files():
        path = ROOT / name
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if find_secrets(text):
            found[name] = find_secrets(text)
    assert found == {}


@pytest.mark.parametrize("text, expected", [
    # Examples are split with + so this file's own text never matches the scan.
    ('API_KEY = "' + 'sk_live_abcdef123456"', ["hardcoded credential"]),
    ("password: '" + "hunter2hunter2'", ["hardcoded credential"]),
    ("aws = AKIA" + "ABCDEFGHIJKLMNOP", ["AWS access key"]),
    ("-----BEGIN RSA " + "PRIVATE KEY-----", ["private key"]),
    ("token = os.environ['API_TOKEN']", []),
    ("# Secret names, no secret values", []),
])
def test_find_secrets_flags_values_but_not_names(text, expected):
    """Real-looking values are flagged; reading a secret from the environment is not."""
    assert find_secrets(text) == expected
