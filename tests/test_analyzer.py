"""Tests for the analyzer module."""

import pytest

from notebook_to_pipeline.analyzer import (
    CellAnalysis,
    CodeAnalysis,
    NotebookAnalysis,
    analyze_cell,
    analyze_notebook,
    build_dependency_graph,
)
from notebook_to_pipeline.parser import NotebookCell, ParsedNotebook


class TestAnalyzeCell:
    def test_classify_import_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="import pandas as pd\nimport numpy as np",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert result.category == "utility"
        assert "pandas" in result.imports[0]

    def test_classify_data_loading_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="df = pd.read_csv('data.csv')\nprint(df.shape)",
            cell_index=1,
        )
        result = analyze_cell(cell)
        assert result.category == "data_loading"

    def test_classify_model_training_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="model = RandomForestClassifier()\nmodel.fit(X_train, y_train)",
            cell_index=2,
        )
        result = analyze_cell(cell)
        assert result.category == "modeling"

    def test_classify_evaluation_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="accuracy = accuracy_score(y_test, predictions)\nprint(f'Accuracy: {accuracy}')",
            cell_index=3,
        )
        result = analyze_cell(cell)
        assert result.category == "evaluation"

    def test_classify_visualization_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="plt.figure(figsize=(10, 6))\nplt.plot(x, y)\nplt.show()",
            cell_index=4,
        )
        result = analyze_cell(cell)
        assert result.category == "visualization"

    def test_classify_markdown_cell(self):
        cell = NotebookCell(
            cell_type="markdown",
            source="# Data Analysis",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert result.category == "documentation"

    def test_classify_preprocessing_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="df = df.dropna()\ndf = df.fillna(0)\ndf = df.rename(columns={'a': 'b'})",
            cell_index=1,
        )
        result = analyze_cell(cell)
        assert result.category == "preprocessing"

    def test_classify_feature_engineering_cell(self):
        cell = NotebookCell(
            cell_type="code",
            source="features = pd.get_dummies(df)\nfrom sklearn.decomposition import PCA\npca = PCA(n_components=10)",
            cell_index=2,
        )
        result = analyze_cell(cell)
        assert result.category == "feature_engineering"

    def test_extract_imports(self):
        cell = NotebookCell(
            cell_type="code",
            source="import pandas as pd\nfrom sklearn.ensemble import RandomForestClassifier",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert any("pandas" in imp for imp in result.imports)
        assert any("sklearn" in imp for imp in result.imports)

    def test_extract_functions(self):
        cell = NotebookCell(
            cell_type="code",
            source="def load_data(path):\n    return pd.read_csv(path)\n\ndef clean_data(df):\n    return df.dropna()",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert "load_data" in result.functions
        assert "clean_data" in result.functions

    def test_extract_classes(self):
        cell = NotebookCell(
            cell_type="code",
            source="class DataProcessor:\n    def __init__(self):\n        pass",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert "DataProcessor" in result.classes

    def test_detect_data_io(self):
        cell = NotebookCell(
            cell_type="code",
            source="df = pd.read_csv('data.csv')\ndf.to_parquet('output.parquet')",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert len(result.data_io) > 0

    def test_detect_model_ops(self):
        cell = NotebookCell(
            cell_type="code",
            source="model.fit(X_train, y_train)\npreds = model.predict(X_test)",
            cell_index=0,
        )
        result = analyze_cell(cell)
        assert len(result.model_ops) > 0


class TestBuildDependencyGraph:
    def test_basic_dependency_graph(self):
        cells = [
            NotebookCell(cell_type="code", source="x = 1", cell_index=0),
            NotebookCell(cell_type="code", source="y = x + 1", cell_index=1),
            NotebookCell(cell_type="code", source="z = x + y", cell_index=2),
        ]
        graph = build_dependency_graph(cells)

        assert "x" in graph
        assert 0 in graph["x"]
        assert "y" in graph
        assert 1 in graph["y"]
        assert "z" in graph

    def test_skip_markdown_cells(self):
        cells = [
            NotebookCell(cell_type="markdown", source="# Title", cell_index=0),
            NotebookCell(cell_type="code", source="x = 1", cell_index=1),
        ]
        graph = build_dependency_graph(cells)
        assert "x" in graph
        assert 1 in graph["x"]

    def test_empty_cells(self):
        graph = build_dependency_graph([])
        assert graph == {}


class TestAnalyzeNotebook:
    def test_analyze_full_notebook(self):
        cells = [
            NotebookCell(cell_type="code", source="import pandas as pd", cell_index=0),
            NotebookCell(cell_type="markdown", source="# Load Data", cell_index=1),
            NotebookCell(cell_type="code", source="df = pd.read_csv('data.csv')", cell_index=2),
            NotebookCell(cell_type="code", source="model.fit(X, y)", cell_index=3),
        ]
        parsed = ParsedNotebook(cells=cells, metadata={}, format="jupyter")
        result = analyze_notebook(parsed)

        assert isinstance(result, NotebookAnalysis)
        assert len(result.cell_analyses) == 4
        assert isinstance(result.code_analysis, CodeAnalysis)
        assert isinstance(result.dependency_graph, dict)

    def test_dependencies_detected(self):
        cells = [
            NotebookCell(cell_type="code", source="import pandas as pd\nimport numpy as np", cell_index=0),
        ]
        parsed = ParsedNotebook(cells=cells, metadata={}, format="jupyter")
        result = analyze_notebook(parsed)

        assert "pandas" in result.code_analysis.dependencies
        assert "numpy" in result.code_analysis.dependencies

    def test_aggregate_functions(self):
        cells = [
            NotebookCell(cell_type="code", source="def foo():\n    pass", cell_index=0),
            NotebookCell(cell_type="code", source="def bar():\n    pass", cell_index=1),
        ]
        parsed = ParsedNotebook(cells=cells, metadata={}, format="jupyter")
        result = analyze_notebook(parsed)

        assert "foo" in result.code_analysis.functions
        assert "bar" in result.code_analysis.functions
