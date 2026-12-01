"""Check that every third-party import is pinned and Python is pinned consistently."""
import ast
import json
import re
import sys
from collections import defaultdict
from importlib.metadata import distributions
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parent.parent
LOCAL_MODULES = {"src", "conftest"}


def normalise(name: str) -> str:
    """Return a distribution name in PEP 503 normal form, e.g. ``PyYAML`` -> ``pyyaml``.

    Args:
        name: A distribution name as written in a requirements file or metadata.

    Returns:
        The lower-cased name with runs of ``-``, ``_`` and ``.`` replaced by ``-``.
    """
    return re.sub(r"[-_.]+", "-", name).lower()


def read_requirements(path: Path) -> dict[str, str]:
    """Parse a requirements file, following ``-r`` includes.

    Args:
        path: Requirements file to read.

    Returns:
        ``{normalised_name: specifier}``, e.g. ``{"pandas": "==2.3.3"}``; the
        specifier is ``""`` when a line has no version.

    Raises:
        FileNotFoundError: If ``path`` or an included file does not exist.
    """
    pins = {}
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.split("#", 1)[0].strip()
        if not line:
            continue
        if line.startswith("-r "):
            pins.update(read_requirements(path.parent / line[3:].strip()))
            continue
        match = re.match(r"([A-Za-z0-9_.\-]+)\s*(.*)", line)
        pins[normalise(match.group(1))] = match.group(2).strip()
    return pins


def top_level_imports(source: str) -> set[str]:
    """Return the top-level module names imported by Python source code.

    Relative imports (``from . import x``) are skipped.

    Args:
        source: Python source code.

    Returns:
        Top-level names, e.g. ``{"pandas", "sklearn"}`` for
        ``import pandas`` and ``from sklearn.metrics import r2_score``.
    """
    names = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            names.add(node.module.split(".")[0])
    return names


def notebook_source(path: Path) -> str:
    """Join a notebook's code cells into one Python source, dropping IPython magics.

    Args:
        path: ``.ipynb`` file.

    Returns:
        The code cells' source; lines starting with ``%`` or ``!`` are removed.
    """
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    lines = [
        line
        for cell in cells if cell["cell_type"] == "code"
        for line in "".join(cell["source"]).splitlines()
        if not line.lstrip().startswith(("%", "!"))
    ]
    return "\n".join(lines)


def module_owners() -> dict[str, set[str]]:
    """Map each importable top-level module to the installed distributions providing it.

    Reads ``top_level.txt`` and each distribution's installed file list, because
    Python 3.10's ``packages_distributions()`` misses wheels without
    ``top_level.txt`` (pandas and scikit-learn, for example).

    Returns:
        ``{module: {normalised distribution names}}``, e.g.
        ``{"sklearn": {"scikit-learn"}, "yaml": {"pyyaml"}}``.
    """
    owners = defaultdict(set)
    for dist in distributions():
        name = normalise(dist.metadata["Name"])
        for module in (dist.read_text("top_level.txt") or "").split():
            owners[module].add(name)
        for file in dist.files or []:
            top = file.parts[0] if file.parts else ""
            if top and top != ".." and not top.endswith((".dist-info", ".data")):
                owners[top.split(".")[0]].add(name)
    return owners


def third_party_distributions(sources: list[str]) -> dict[str, set[str]]:
    """Map every third-party module imported by ``sources`` to its distributions.

    Args:
        sources: Python source code strings.

    Returns:
        ``{module: {normalised distribution names}}``; an empty set means the
        module is not installed, so no distribution provides it.
    """
    provided_by = module_owners()
    modules = set().union(*(top_level_imports(source) for source in sources))
    modules -= set(sys.stdlib_module_names) | LOCAL_MODULES
    return {module: {normalise(d) for d in provided_by.get(module, [])} for module in sorted(modules)}


def unlisted(distributions: dict[str, set[str]], pins: dict[str, str]) -> list[str]:
    """Return the imported modules that no listed requirement provides.

    Args:
        distributions: Output of :func:`third_party_distributions`.
        pins: Output of :func:`read_requirements`.

    Returns:
        Sorted module names whose distributions are all missing from ``pins``.
    """
    return sorted(module for module, dists in distributions.items() if not dists & pins.keys())


RUNTIME = read_requirements(ROOT / "requirements.txt")
DEVELOPMENT = read_requirements(ROOT / "requirements-dev.txt")


def test_every_src_import_is_a_runtime_requirement():
    """Every third-party import in src/ is listed in requirements.txt."""
    sources = [path.read_text(encoding="utf-8") for path in (ROOT / "src").glob("*.py")]
    assert unlisted(third_party_distributions(sources), RUNTIME) == []


def test_every_test_and_notebook_import_is_a_development_requirement():
    """Every third-party import in tests/ and notebooks/ is in requirements-dev.txt."""
    sources = [path.read_text(encoding="utf-8") for path in (ROOT / "tests").glob("*.py")]
    sources += [notebook_source(path) for path in (ROOT / "notebooks").glob("*.ipynb")]
    assert unlisted(third_party_distributions(sources), DEVELOPMENT) == []


@pytest.mark.parametrize("name, specifier", sorted(DEVELOPMENT.items()))
def test_every_requirement_is_pinned_exactly(name, specifier):
    """Every requirement is pinned to one exact version with ==."""
    assert re.fullmatch(r"==[^,;*\s]+", specifier), f"{name} must be pinned with ==, got {specifier!r}"


def test_python_pin_matches_between_python_version_and_environment_yml():
    """The Python version in .python-version matches the one environment.yml pins."""
    pinned = (ROOT / ".python-version").read_text(encoding="utf-8").strip()
    env = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    assert f"python={pinned}" in env["dependencies"]


def test_environment_yml_takes_package_versions_from_requirements_dev():
    """environment.yml installs requirements-dev.txt instead of listing its own versions."""
    env = yaml.safe_load((ROOT / "environment.yml").read_text(encoding="utf-8"))
    pip_sections = [dep["pip"] for dep in env["dependencies"] if isinstance(dep, dict)]
    assert pip_sections == [["-r requirements-dev.txt"]]


def test_unlisted_reports_a_missing_import():
    """unlisted() reports an imported module that no requirement provides."""
    distributions = third_party_distributions(["import pandas\nimport made_up_pkg\n"])
    assert unlisted(distributions, {"pandas": "==2.3.3"}) == ["made_up_pkg"]


def test_read_requirements_follows_includes(tmp_path):
    """read_requirements follows -r includes, drops comments and normalises names."""
    (tmp_path / "base.txt").write_text("numpy==2.2.6  # comment\n", encoding="utf-8")
    (tmp_path / "dev.txt").write_text("-r base.txt\nPyYAML==6.0.3\n", encoding="utf-8")
    assert read_requirements(tmp_path / "dev.txt") == {"numpy": "==2.2.6", "pyyaml": "==6.0.3"}
