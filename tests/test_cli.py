"""Tests for the CLI module."""

from click.testing import CliRunner

from notebook_to_pipeline import __version__
from notebook_to_pipeline.cli import main


class TestCLI:
    def test_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--help"])
        assert result.exit_code == 0
        assert "Convert Jupyter" in result.output

    def test_version(self):
        runner = CliRunner()
        result = runner.invoke(main, ["--version"])
        assert result.exit_code == 0
        assert __version__ in result.output

    def test_formats_command(self):
        runner = CliRunner()
        result = runner.invoke(main, ["formats"])
        assert result.exit_code == 0
        assert "Jupyter" in result.output
        assert "Databricks" in result.output
        assert "Snowflake" in result.output

    def test_convert_help(self):
        runner = CliRunner()
        result = runner.invoke(main, ["convert", "--help"])
        assert result.exit_code == 0
        assert "--output-dir" in result.output
        assert "--format" in result.output
        assert "--no-docker" in result.output
        assert "--no-ai" in result.output
