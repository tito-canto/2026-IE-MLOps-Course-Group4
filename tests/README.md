# tests/  [Automated tests, from stage 2]

- **Purpose:** prove each module does its one job, every time code changes
- **Convention:** one test file per module: `src/clean_data.py` -> `tests/test_clean_data.py`
- **Run:** `pytest` from the repo root. Stage 2 runs it automatically on every Pull Request
- **Integration:** the stage test files end with an `integration: <module> -> <next module>` section
  that feeds the module's real output into the next pipeline stage
  (utils -> load_data / infer, load_data -> clean_data, clean_data -> validate, validate -> train,
  train -> evaluate, evaluate -> quality gate)
- **Shared data:** `conftest.py` generates an insurance-like dataset (the real one is personal
  data and is not in Git) plus a messy copy and a temporary project folder with a full config
- **Coverage:** `pytest --cov=src --cov-branch` (target: 95 % branch coverage)
- **Project checks:** `test_documentation.py` fails if a module, class or function in `src/` or
  `tests/` has no docstring, or a `src/` function's docstring lacks `Args:` / `Returns:`;
  `test_dependencies.py` fails if an import is unlisted or a version unpinned; `pytest.ini`
  turns a rank-deficient OLS design (`SingularMatrixWarning`) into a failure;
  `test_logging.py` fails if a module configures logging itself instead of using
  `getLogger(__name__)`, pipeline code calls `print()`, or the log file is not opened in append mode;
  `test_security.py` fails if `.env` is not git-ignored, a data, model or log file is tracked,
  a notebook is committed with outputs, or a tracked file contains a key, token or password
