"""Tests for the refactorer module."""

import pytest

from notebook_to_pipeline.analyzer import analyze_notebook
from notebook_to_pipeline.parser import NotebookCell, ParsedNotebook
from notebook_to_pipeline.refactorer import PipelineModule, refactor_notebook


def _make_parsed_notebook(code_sources):
    """Create a ParsedNotebook from a list of code source strings."""
    cells = [
        NotebookCell(cell_type="code", source=src, cell_index=i)
        for i, src in enumerate(code_sources)
    ]
    return ParsedNotebook(cells=cells, metadata={}, format="jupyter")


class TestRefactorNotebook:
    def test_produces_modules(self):
        parsed = _make_parsed_notebook([
            "import pandas as pd",
            "df = pd.read_csv('data.csv')",
            "features = pd.get_dummies(df)",
            "from sklearn.ensemble import RandomForestClassifier\nmodel = RandomForestClassifier()\nmodel.fit(X, y)",
            "accuracy = accuracy_score(y_test, preds)\nprint(accuracy)",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        module_names = [m.name for m in modules]
        assert "main" in module_names
        assert len(modules) >= 2  # at least main + one other

    def test_data_module_generated(self):
        parsed = _make_parsed_notebook([
            "import pandas as pd",
            "df = pd.read_csv('data.csv')",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        data_modules = [m for m in modules if m.name == "data"]
        assert len(data_modules) == 1
        assert "read_csv" in data_modules[0].code

    def test_model_module_generated(self):
        parsed = _make_parsed_notebook([
            "from sklearn.ensemble import RandomForestClassifier",
            "model = RandomForestClassifier()\nmodel.fit(X_train, y_train)",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        model_modules = [m for m in modules if m.name == "model"]
        assert len(model_modules) == 1

    def test_main_module_always_generated(self):
        parsed = _make_parsed_notebook(["x = 1"])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        main_modules = [m for m in modules if m.name == "main"]
        assert len(main_modules) == 1
        assert "run_pipeline" in main_modules[0].code

    def test_main_module_has_entry_point(self):
        parsed = _make_parsed_notebook(["x = 1"])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        main_mod = [m for m in modules if m.name == "main"][0]
        assert '__name__ == "__main__"' in main_mod.code

    def test_modules_have_descriptions(self):
        parsed = _make_parsed_notebook([
            "df = pd.read_csv('data.csv')",
            "model = RandomForestClassifier()\nmodel.fit(X, y)",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        for mod in modules:
            assert mod.description != ""

    def test_module_filenames(self):
        parsed = _make_parsed_notebook([
            "df = pd.read_csv('data.csv')",
            "accuracy = accuracy_score(y_test, preds)",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        for mod in modules:
            assert mod.filename.endswith(".py")

    def test_loose_code_wrapped_in_functions(self):
        parsed = _make_parsed_notebook([
            "df = pd.read_csv('data.csv')\nprint(df.shape)",
        ])
        analysis = analyze_notebook(parsed)
        modules = refactor_notebook(analysis, parsed)

        data_mods = [m for m in modules if m.name == "data"]
        if data_mods:
            assert "def run_data" in data_mods[0].code
