"""Tests for notebook parser module."""

import tempfile
from pathlib import Path

import nbformat
import pytest

from notebook_to_pipeline.parser import (
    NotebookCell,
    ParsedNotebook,
    auto_detect_format,
    parse_databricks,
    parse_jupyter,
    parse_notebook,
    parse_snowflake,
)


def _create_jupyter_notebook(cells=None):
    """Helper to create a temporary Jupyter notebook."""
    nb = nbformat.v4.new_notebook()
    if cells is None:
        cells = [
            nbformat.v4.new_code_cell("import pandas as pd"),
            nbformat.v4.new_markdown_cell("# Data Loading"),
            nbformat.v4.new_code_cell("df = pd.read_csv('data.csv')"),
            nbformat.v4.new_code_cell("print(df.head())"),
        ]
    nb.cells = cells
    return nb


def _write_notebook(nb, suffix=".ipynb"):
    """Write a notebook to a temp file and return the path."""
    tmp = tempfile.NamedTemporaryFile(suffix=suffix, delete=False, mode="w")
    nbformat.write(nb, tmp)
    tmp.close()
    return Path(tmp.name)


class TestParseJupyter:
    def test_parse_jupyter_basic(self):
        nb = _create_jupyter_notebook()
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert isinstance(result, ParsedNotebook)
        assert result.format == "jupyter"
        assert len(result.cells) == 4
        path.unlink()

    def test_parse_jupyter_cell_types(self):
        nb = _create_jupyter_notebook()
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert result.cells[0].cell_type == "code"
        assert result.cells[1].cell_type == "markdown"
        assert result.cells[2].cell_type == "code"
        path.unlink()

    def test_parse_jupyter_cell_source(self):
        nb = _create_jupyter_notebook()
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert result.cells[0].source == "import pandas as pd"
        assert result.cells[1].source == "# Data Loading"
        path.unlink()

    def test_parse_jupyter_cell_index(self):
        nb = _create_jupyter_notebook()
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        for i, cell in enumerate(result.cells):
            assert cell.cell_index == i
        path.unlink()

    def test_parse_jupyter_empty_notebook(self):
        nb = _create_jupyter_notebook(cells=[])
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert len(result.cells) == 0
        assert result.format == "jupyter"
        path.unlink()

    def test_parse_jupyter_with_outputs(self):
        nb = _create_jupyter_notebook()
        # Add output to a code cell
        nb.cells[0].outputs = [nbformat.v4.new_output("stream", text="output text")]
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert len(result.cells[0].outputs) == 1
        assert "output text" in result.cells[0].outputs[0]
        path.unlink()

    def test_parse_jupyter_with_tags(self):
        nb = _create_jupyter_notebook()
        nb.cells[0].metadata["tags"] = ["data", "import"]
        path = _write_notebook(nb)
        result = parse_jupyter(path)

        assert "data" in result.cells[0].tags
        assert "import" in result.cells[0].tags
        path.unlink()


class TestAutoDetectFormat:
    def test_detect_ipynb(self, tmp_path):
        nb = _create_jupyter_notebook()
        path = tmp_path / "test.ipynb"
        nbformat.write(nb, str(path))

        assert auto_detect_format(path) == "jupyter"

    def test_detect_dbc(self, tmp_path):
        path = tmp_path / "test.dbc"
        path.write_text("some content")

        assert auto_detect_format(path) == "databricks"

    def test_detect_sql(self, tmp_path):
        path = tmp_path / "test.sql"
        path.write_text("SELECT * FROM table")

        assert auto_detect_format(path) == "snowflake"

    def test_detect_databricks_by_content(self, tmp_path):
        path = tmp_path / "notebook.py"
        path.write_text("# Databricks notebook source\nimport pandas")

        assert auto_detect_format(path) == "databricks"

    def test_detect_snowflake_by_content(self, tmp_path):
        path = tmp_path / "notebook.py"
        path.write_text("-- Snowflake Notebook Cell\nSELECT 1")

        assert auto_detect_format(path) == "snowflake"

    def test_detect_py_defaults_databricks(self, tmp_path):
        path = tmp_path / "plain.py"
        path.write_text("x = 1")

        assert auto_detect_format(path) == "databricks"


class TestParseDatabricks:
    def test_parse_databricks_basic(self, tmp_path):
        content = """# Databricks notebook source
import pandas as pd

# COMMAND ----------

df = pd.read_csv('data.csv')

# COMMAND ----------

print(df.head())
"""
        path = tmp_path / "db_notebook.py"
        path.write_text(content)

        result = parse_databricks(path)
        assert isinstance(result, ParsedNotebook)
        assert result.format == "databricks"
        assert len(result.cells) == 3

    def test_parse_databricks_markdown_cells(self, tmp_path):
        content = """# Databricks notebook source
# MAGIC %md
# MAGIC # Title

# COMMAND ----------

x = 1
"""
        path = tmp_path / "db_md.py"
        path.write_text(content)

        result = parse_databricks(path)
        md_cells = [c for c in result.cells if c.cell_type == "markdown"]
        assert len(md_cells) == 1
        assert "Title" in md_cells[0].source


class TestParseSnowflake:
    def test_parse_snowflake_sql(self, tmp_path):
        content = """-- Snowflake Notebook Cell
SELECT * FROM customers

-- Snowflake Notebook Cell
SELECT * FROM orders
"""
        path = tmp_path / "sf_notebook.sql"
        path.write_text(content)

        result = parse_snowflake(path)
        assert result.format == "snowflake"
        assert len(result.cells) == 2

    def test_parse_snowflake_with_markdown(self, tmp_path):
        content = """-- Snowflake Notebook Cell
-- type: markdown
-- # Analysis Title
-- This notebook analyzes data

-- Snowflake Notebook Cell
SELECT count(*) FROM table1
"""
        path = tmp_path / "sf_md.sql"
        path.write_text(content)

        result = parse_snowflake(path)
        assert any(c.cell_type == "markdown" for c in result.cells)

    def test_parse_snowflake_single_cell(self, tmp_path):
        content = "SELECT * FROM users WHERE active = 1"
        path = tmp_path / "simple.sql"
        path.write_text(content)

        result = parse_snowflake(path)
        assert len(result.cells) == 1
        assert "sql" in result.cells[0].tags

    def test_parse_snowflake_python_cells(self, tmp_path):
        content = """-- Snowflake Notebook Cell
-- type: python
import pandas as pd

-- Snowflake Notebook Cell
SELECT 1
"""
        path = tmp_path / "sf_py.sql"
        path.write_text(content)

        result = parse_snowflake(path)
        assert len(result.cells) == 2


class TestParseNotebook:
    def test_parse_notebook_jupyter(self):
        nb = _create_jupyter_notebook()
        path = _write_notebook(nb)
        result = parse_notebook(path)

        assert result.format == "jupyter"
        assert len(result.cells) == 4
        path.unlink()

    def test_parse_notebook_databricks(self, tmp_path):
        content = "# Databricks notebook source\nx = 1\n# COMMAND ----------\ny = 2"
        path = tmp_path / "test.py"
        path.write_text(content)

        result = parse_notebook(path)
        assert result.format == "databricks"
