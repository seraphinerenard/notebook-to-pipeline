"""Tests for the scaffolder module."""

import pytest

from notebook_to_pipeline.analyzer import CodeAnalysis, NotebookAnalysis
from notebook_to_pipeline.refactorer import PipelineModule
from notebook_to_pipeline.scaffolder import ScaffoldOptions, scaffold_project


def _make_dummy_analysis():
    """Create a minimal NotebookAnalysis for testing."""
    return NotebookAnalysis(
        cell_analyses=[],
        code_analysis=CodeAnalysis(
            imports=["pandas", "scikit-learn"],
            functions=[],
            classes=[],
            global_vars=[],
            data_io=[],
            model_ops=[],
            dependencies={"pandas", "scikit-learn"},
        ),
        dependency_graph={},
        cell_order=[],
    )


def _make_dummy_modules():
    """Create dummy pipeline modules."""
    return [
        PipelineModule(
            name="data",
            filename="data.py",
            code='"""Data module."""\n\ndef run_data():\n    pass\n',
            description="Data loading",
        ),
        PipelineModule(
            name="model",
            filename="model.py",
            code='"""Model module."""\n\ndef run_model():\n    pass\n',
            description="Model training",
        ),
        PipelineModule(
            name="main",
            filename="main.py",
            code='"""Main."""\n\ndef run_pipeline():\n    pass\n',
            description="Pipeline runner",
        ),
    ]


class TestScaffoldProject:
    def test_creates_directory_structure(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()
        options = ScaffoldOptions(project_name="test-project")

        created = scaffold_project(modules, analysis, output, options)

        assert (output / "pyproject.toml").exists()
        assert (output / "src").is_dir()
        assert (output / "tests").is_dir()

    def test_creates_source_modules(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        assert (output / "src" / "data.py").exists()
        assert (output / "src" / "model.py").exists()
        assert (output / "src" / "main.py").exists()

    def test_creates_test_stubs(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        assert (output / "tests" / "test_data.py").exists()
        assert (output / "tests" / "test_model.py").exists()

    def test_creates_dockerfile(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        dockerfile = output / "Dockerfile"
        assert dockerfile.exists()
        content = dockerfile.read_text()
        assert "FROM python" in content
        assert "pip install" in content

    def test_creates_ci_yaml(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        ci = output / ".github" / "workflows" / "ci.yml"
        assert ci.exists()
        content = ci.read_text()
        assert "pytest" in content

    def test_creates_gitignore(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        gitignore = output / ".gitignore"
        assert gitignore.exists()
        assert "__pycache__" in gitignore.read_text()

    def test_creates_makefile(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        scaffold_project(modules, analysis, output)

        makefile = output / "Makefile"
        assert makefile.exists()
        content = makefile.read_text()
        assert "test" in content
        assert "install" in content

    def test_pyproject_content(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()
        options = ScaffoldOptions(project_name="my-ml-project")

        scaffold_project(modules, analysis, output, options)

        content = (output / "pyproject.toml").read_text()
        assert "my-ml-project" in content
        assert "pandas" in content

    def test_no_docker_option(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()
        options = ScaffoldOptions(include_docker=False)

        scaffold_project(modules, analysis, output, options)

        assert not (output / "Dockerfile").exists()

    def test_no_ci_option(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()
        options = ScaffoldOptions(include_ci=False)

        scaffold_project(modules, analysis, output, options)

        assert not (output / ".github" / "workflows" / "ci.yml").exists()

    def test_returns_created_files_list(self, tmp_path):
        output = tmp_path / "project"
        modules = _make_dummy_modules()
        analysis = _make_dummy_analysis()

        created = scaffold_project(modules, analysis, output)

        assert "pyproject.toml" in created
        assert "Dockerfile" in created
        assert ".gitignore" in created
        assert any("main.py" in f for f in created)
