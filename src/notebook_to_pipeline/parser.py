"""Notebook parsing for Jupyter, Databricks, and Snowflake formats."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import nbformat


@dataclass
class NotebookCell:
    """Represents a single cell from a notebook."""

    cell_type: str  # "code" or "markdown"
    source: str
    outputs: list = field(default_factory=list)
    cell_index: int = 0
    tags: list[str] = field(default_factory=list)


@dataclass
class ParsedNotebook:
    """Represents a fully parsed notebook."""

    cells: list[NotebookCell]
    metadata: dict = field(default_factory=dict)
    format: str = "jupyter"


def parse_jupyter(path: str | Path) -> ParsedNotebook:
    """Parse a Jupyter .ipynb notebook file.

    Args:
        path: Path to the .ipynb file.

    Returns:
        ParsedNotebook with cells extracted from the notebook.
    """
    path = Path(path)
    nb = nbformat.read(str(path), as_version=4)
    cells = []
    for i, cell in enumerate(nb.cells):
        tags = cell.get("metadata", {}).get("tags", [])
        outputs = []
        if cell.cell_type == "code":
            for output in cell.get("outputs", []):
                if "text" in output:
                    outputs.append(output["text"])
                elif "data" in output and "text/plain" in output["data"]:
                    outputs.append(output["data"]["text/plain"])
        cells.append(
            NotebookCell(
                cell_type=cell.cell_type,
                source=cell.source,
                outputs=outputs,
                cell_index=i,
                tags=list(tags),
            )
        )
    metadata = dict(nb.metadata) if nb.metadata else {}
    return ParsedNotebook(cells=cells, metadata=metadata, format="jupyter")


def parse_databricks(path: str | Path) -> ParsedNotebook:
    """Parse a Databricks notebook (.py or .dbc file).

    Splits on '# COMMAND ----------' or '# Databricks notebook source' markers.

    Args:
        path: Path to the Databricks notebook file.

    Returns:
        ParsedNotebook with cells extracted from the notebook.
    """
    path = Path(path)
    content = path.read_text(encoding="utf-8")

    # Remove the Databricks header marker if present
    content = re.sub(r"^#\s*Databricks notebook source\s*\n?", "", content, count=1)

    # Split on COMMAND marker
    parts = re.split(r"\n?#\s*COMMAND\s*-{5,}\s*\n?", content)

    cells = []
    for i, part in enumerate(parts):
        source = part.strip()
        if not source:
            continue

        # Detect markdown cells (Databricks uses # MAGIC %md)
        if re.match(r"#\s*MAGIC\s+%md", source):
            # Strip MAGIC %md prefix from each line
            lines = source.splitlines()
            md_lines = []
            for line in lines:
                cleaned = re.sub(r"^#\s*MAGIC\s+%md\s?", "", line)
                cleaned = re.sub(r"^#\s*MAGIC\s*", "", cleaned)
                md_lines.append(cleaned)
            cells.append(
                NotebookCell(
                    cell_type="markdown",
                    source="\n".join(md_lines).strip(),
                    cell_index=len(cells),
                )
            )
        else:
            cells.append(
                NotebookCell(
                    cell_type="code",
                    source=source,
                    cell_index=len(cells),
                )
            )

    return ParsedNotebook(cells=cells, metadata={}, format="databricks")


def parse_snowflake(path: str | Path) -> ParsedNotebook:
    """Parse a Snowflake notebook (.sql or .py file).

    Splits on '-- Snowflake Notebook Cell' markers and handles SQL cells.

    Args:
        path: Path to the Snowflake notebook file.

    Returns:
        ParsedNotebook with cells extracted from the notebook.
    """
    path = Path(path)
    content = path.read_text(encoding="utf-8")

    # Split on Snowflake cell markers
    parts = re.split(r"\n?--\s*Snowflake Notebook Cell\s*\n?", content)

    cells = []
    for part in parts:
        source = part.strip()
        if not source:
            continue

        # Detect cell type from marker comments
        cell_type = "code"
        if source.startswith("-- type: markdown"):
            cell_type = "markdown"
            source = re.sub(r"^--\s*type:\s*markdown\s*\n?", "", source).strip()
            # Remove SQL comment prefixes from markdown
            lines = source.splitlines()
            md_lines = [re.sub(r"^--\s?", "", line) for line in lines]
            source = "\n".join(md_lines).strip()
        elif source.startswith("-- type: python") or source.startswith("# type: python"):
            cell_type = "code"
            source = re.sub(r"^(--|#)\s*type:\s*python\s*\n?", "", source).strip()
        elif source.startswith("-- type: sql") or not source.startswith("#"):
            cell_type = "code"
            source = re.sub(r"^--\s*type:\s*sql\s*\n?", "", source).strip()

        cells.append(
            NotebookCell(
                cell_type=cell_type,
                source=source,
                cell_index=len(cells),
                tags=["sql"] if path.suffix == ".sql" and cell_type == "code" else [],
            )
        )

    # If no markers were found, treat the whole file as a single cell
    if not cells and content.strip():
        cell_type = "code"
        cells.append(
            NotebookCell(
                cell_type=cell_type,
                source=content.strip(),
                cell_index=0,
                tags=["sql"] if path.suffix == ".sql" else [],
            )
        )

    return ParsedNotebook(cells=cells, metadata={}, format="snowflake")


def auto_detect_format(path: str | Path) -> str:
    """Auto-detect the notebook format based on file extension and content.

    Args:
        path: Path to the notebook file.

    Returns:
        Format string: 'jupyter', 'databricks', or 'snowflake'.
    """
    path = Path(path)

    if path.suffix == ".ipynb":
        return "jupyter"

    if path.suffix == ".dbc":
        return "databricks"

    # Read content to detect markers
    try:
        content = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return "jupyter"  # default fallback

    if "Databricks notebook source" in content or "COMMAND ----------" in content:
        return "databricks"

    if "Snowflake Notebook Cell" in content:
        return "snowflake"

    if path.suffix == ".sql":
        return "snowflake"

    if path.suffix == ".py":
        return "databricks"  # .py with no markers defaults to databricks

    return "jupyter"


def parse_notebook(path: str | Path) -> ParsedNotebook:
    """Auto-detect format and parse a notebook file.

    Args:
        path: Path to the notebook file.

    Returns:
        ParsedNotebook with cells from the detected format.
    """
    fmt = auto_detect_format(path)
    if fmt == "jupyter":
        return parse_jupyter(path)
    elif fmt == "databricks":
        return parse_databricks(path)
    elif fmt == "snowflake":
        return parse_snowflake(path)
    else:
        raise ValueError(f"Unsupported notebook format: {fmt}")
