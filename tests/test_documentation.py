"""Check that every module, class and function in src/ and tests/ is documented."""
import ast
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC_FILES = sorted((ROOT / "src").glob("*.py"))
TEST_FILES = sorted((ROOT / "tests").glob("*.py"))
DEFINITIONS = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)


def undocumented(path: Path) -> list[str]:
    """List the module, classes and functions in a file that have no docstring.

    Nested functions count too.

    Args:
        path: Python source file.

    Returns:
        ``"<module>"`` and the names of undocumented definitions, with line
        numbers, e.g. ``["make_raw (line 16)"]``; empty when all are documented.
    """
    tree = ast.parse(path.read_text(encoding="utf-8"))
    missing = [] if ast.get_docstring(tree) else ["<module>"]
    missing += [
        f"{node.name} (line {node.lineno})"
        for node in ast.walk(tree)
        if isinstance(node, DEFINITIONS) and not ast.get_docstring(node)
    ]
    return missing


def missing_sections(path: Path) -> list[str]:
    """List functions whose docstring lacks the ``Args:`` or ``Returns:`` section.

    ``Args:`` is required only when the function takes parameters other than
    ``self`` or ``cls``. Undocumented functions are reported by
    :func:`undocumented`, not here.

    Args:
        path: Python source file.

    Returns:
        Entries such as ``"run (line 12): Returns:"``; empty when complete.
    """
    problems = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        docstring = ast.get_docstring(node)
        if not docstring:
            continue
        arguments = node.args.posonlyargs + node.args.args + node.args.kwonlyargs
        takes_parameters = any(arg.arg not in ("self", "cls") for arg in arguments)
        needed = (["Args:"] if takes_parameters else []) + ["Returns:"]
        problems += [f"{node.name} (line {node.lineno}): {section}"
                     for section in needed if section not in docstring]
    return problems


@pytest.mark.parametrize("path", SRC_FILES + TEST_FILES, ids=lambda path: path.name)
def test_every_definition_has_a_docstring(path):
    """Every module, class and function, nested ones included, has a docstring."""
    assert undocumented(path) == []


@pytest.mark.parametrize("path", SRC_FILES, ids=lambda path: path.name)
def test_src_docstrings_describe_inputs_and_outputs(path):
    """Pipeline functions document what they receive (Args) and return (Returns)."""
    assert missing_sections(path) == []


def test_undocumented_finds_module_class_and_nested_function(tmp_path):
    """The checker reports a missing module docstring, a class and a nested function."""
    path = tmp_path / "sample.py"
    path.write_text(
        "class Plain:\n"
        "    pass\n\n\n"
        "def outer():\n"
        "    '''Documented.'''\n"
        "    def inner():\n"
        "        return 1\n"
        "    return inner\n",
        encoding="utf-8",
    )
    assert undocumented(path) == ["<module>", "Plain (line 1)", "inner (line 7)"]


def test_missing_sections_requires_args_only_when_there_are_parameters(tmp_path):
    """Args: is required for parameters (not self); Returns: is always required."""
    path = tmp_path / "sample.py"
    path.write_text(
        "def no_params():\n"
        "    '''Do it.\n\n    Returns:\n        None.\n    '''\n\n\n"
        "def with_param(x):\n"
        "    '''Do it.'''\n",
        encoding="utf-8",
    )
    assert missing_sections(path) == ["with_param (line 9): Args:", "with_param (line 9): Returns:"]
