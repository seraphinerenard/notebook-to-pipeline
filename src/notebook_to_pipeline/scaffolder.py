"""Project scaffolding: generate a complete pipeline project."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from notebook_to_pipeline.analyzer import NotebookAnalysis
from notebook_to_pipeline.refactorer import PipelineModule


@dataclass
class ScaffoldOptions:
    """Options for project scaffolding."""

    include_docker: bool = True
    include_ci: bool = True
    include_tests: bool = True
    project_name: str = "ml-pipeline"


def _generate_pyproject(options: ScaffoldOptions, dependencies: set[str]) -> str:
    """Generate pyproject.toml content."""
    deps_list = sorted(dependencies) if dependencies else ["pandas", "scikit-learn"]
    deps_str = "\n".join(f'    "{dep}",' for dep in deps_list)

    return f'''[build-system]
requires = ["hatchling"]
build-backend = "hatchling.build"

[project]
name = "{options.project_name}"
version = "0.1.0"
description = "Auto-generated ML pipeline"
requires-python = ">=3.10"
dependencies = [
{deps_str}
]

[project.optional-dependencies]
dev = [
    "pytest>=7.0",
]
'''


def _generate_dockerfile(project_name: str) -> str:
    """Generate Dockerfile content."""
    return f"""FROM python:3.11-slim

WORKDIR /app

COPY pyproject.toml .
COPY src/ src/

RUN pip install --no-cache-dir .

ENTRYPOINT ["python", "-m", "{project_name.replace('-', '_')}.main"]
"""


def _generate_ci_yaml() -> str:
    """Generate GitHub Actions CI workflow content."""
    return """name: CI

on:
  push:
    branches: [main]
  pull_request:
    branches: [main]

jobs:
  test:
    runs-on: ubuntu-latest
    strategy:
      matrix:
        python-version: ["3.10", "3.11", "3.12"]

    steps:
      - uses: actions/checkout@v4

      - name: Set up Python
        uses: actions/setup-python@v5
        with:
          python-version: ${{ matrix.python-version }}

      - name: Install dependencies
        run: pip install -e ".[dev]"

      - name: Run tests
        run: pytest -v
"""


def _generate_gitignore() -> str:
    """Generate .gitignore content."""
    return """__pycache__/
*.py[cod]
*$py.class
*.egg-info/
dist/
build/
.eggs/
*.egg
.venv/
venv/
.env
.pytest_cache/
.mypy_cache/
.ruff_cache/
*.ipynb_checkpoints/
.DS_Store
"""


def _generate_makefile(project_name: str) -> str:
    """Generate Makefile content."""
    return f""".PHONY: install test lint docker-build clean

install:
\tpip install -e ".[dev]"

test:
\tpytest -v

lint:
\tblack src/ tests/
\tisort src/ tests/

docker-build:
\tdocker build -t {project_name} .

clean:
\trm -rf build/ dist/ *.egg-info .pytest_cache __pycache__
"""


def _generate_test_stub(module: PipelineModule) -> str:
    """Generate a test stub for a pipeline module."""
    func_name = f"run_{module.name}"
    return f'''"""Tests for {module.name} module."""

from {module.name} import {func_name}


def test_{func_name}_exists():
    """Test that {func_name} function exists."""
    assert callable({func_name})
'''


def scaffold_project(
    modules: list[PipelineModule],
    analysis: NotebookAnalysis,
    output_dir: str | Path,
    options: ScaffoldOptions | None = None,
) -> list[str]:
    """Scaffold a complete pipeline project.

    Args:
        modules: List of PipelineModule to include.
        analysis: NotebookAnalysis for dependency information.
        output_dir: Directory to create the project in.
        options: Scaffolding options.

    Returns:
        List of created file paths (relative to output_dir).
    """
    if options is None:
        options = ScaffoldOptions()

    output_dir = Path(output_dir)
    created_files = []

    # Create directories
    src_dir = output_dir / "src"
    test_dir = output_dir / "tests"
    src_dir.mkdir(parents=True, exist_ok=True)
    test_dir.mkdir(parents=True, exist_ok=True)

    # pyproject.toml
    deps = analysis.code_analysis.dependencies if analysis else set()
    pyproject = _generate_pyproject(options, deps)
    (output_dir / "pyproject.toml").write_text(pyproject)
    created_files.append("pyproject.toml")

    # Source modules
    (src_dir / "__init__.py").write_text("")
    created_files.append("src/__init__.py")

    for module in modules:
        module_path = src_dir / module.filename
        module_path.write_text(module.code)
        created_files.append(f"src/{module.filename}")

    # Tests
    if options.include_tests:
        (test_dir / "__init__.py").write_text("")
        created_files.append("tests/__init__.py")

        for module in modules:
            test_code = _generate_test_stub(module)
            test_path = test_dir / f"test_{module.filename}"
            test_path.write_text(test_code)
            created_files.append(f"tests/test_{module.filename}")

    # Dockerfile
    if options.include_docker:
        dockerfile = _generate_dockerfile(options.project_name)
        (output_dir / "Dockerfile").write_text(dockerfile)
        created_files.append("Dockerfile")

    # CI
    if options.include_ci:
        ci_dir = output_dir / ".github" / "workflows"
        ci_dir.mkdir(parents=True, exist_ok=True)
        ci_yaml = _generate_ci_yaml()
        (ci_dir / "ci.yml").write_text(ci_yaml)
        created_files.append(".github/workflows/ci.yml")

    # .gitignore
    gitignore = _generate_gitignore()
    (output_dir / ".gitignore").write_text(gitignore)
    created_files.append(".gitignore")

    # Makefile
    makefile = _generate_makefile(options.project_name)
    (output_dir / "Makefile").write_text(makefile)
    created_files.append("Makefile")

    return created_files
