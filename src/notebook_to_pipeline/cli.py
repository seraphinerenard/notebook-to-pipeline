"""Click CLI for notebook-to-pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import click
from rich.console import Console
from rich.panel import Panel
from rich.progress import Progress, SpinnerColumn, TextColumn
from rich.table import Table

from notebook_to_pipeline import __version__

console = Console()


@click.group()
@click.version_option(version=__version__, prog_name="notebook-to-pipeline")
def main():
    """Convert Jupyter, Databricks & Snowflake Notebooks to Production ML Pipelines."""
    pass


@main.command()
@click.argument("notebook_path", type=click.Path(exists=True))
@click.option("--output-dir", "-o", default="./output", help="Output directory for the generated project.")
@click.option("--project-name", "-n", default=None, help="Name for the generated project.")
@click.option(
    "--format", "-f", "fmt",
    type=click.Choice(["auto", "jupyter", "databricks", "snowflake"]),
    default="auto",
    help="Notebook format (auto-detected by default).",
)
@click.option("--no-docker", is_flag=True, help="Skip Dockerfile generation.")
@click.option("--no-ci", is_flag=True, help="Skip CI workflow generation.")
@click.option("--no-ai", is_flag=True, help="Skip AI-powered documentation.")
@click.option("--api-key", envvar="ANTHROPIC_API_KEY", default=None, help="Anthropic API key for AI documentation.")
def convert(notebook_path, output_dir, project_name, fmt, no_docker, no_ci, no_ai, api_key):
    """Convert a notebook to a production ML pipeline project."""
    from notebook_to_pipeline.analyzer import analyze_notebook
    from notebook_to_pipeline.parser import auto_detect_format, parse_notebook
    from notebook_to_pipeline.refactorer import refactor_notebook
    from notebook_to_pipeline.scaffolder import ScaffoldOptions, scaffold_project

    notebook_path = Path(notebook_path)
    if project_name is None:
        project_name = notebook_path.stem.replace(" ", "-").lower()

    console.print(Panel(f"[bold blue]notebook-to-pipeline[/bold blue] v{__version__}", subtitle="Converting notebook to production pipeline"))

    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        console=console,
    ) as progress:
        # Step 1: Parse
        task = progress.add_task("Parsing notebook...", total=None)
        if fmt == "auto":
            detected = auto_detect_format(notebook_path)
            console.print(f"  Detected format: [cyan]{detected}[/cyan]")
        parsed = parse_notebook(notebook_path) if fmt == "auto" else parse_notebook(notebook_path)
        progress.update(task, completed=True, description="[green]Parsed notebook[/green]")

        # Step 2: Analyze
        task = progress.add_task("Analyzing code...", total=None)
        analysis = analyze_notebook(parsed)
        n_code = sum(1 for c in analysis.cell_analyses if c.category != "documentation")
        console.print(f"  Found [cyan]{n_code}[/cyan] code cells")
        progress.update(task, completed=True, description="[green]Analyzed code[/green]")

        # Step 3: Refactor
        task = progress.add_task("Refactoring into modules...", total=None)
        modules = refactor_notebook(analysis, parsed)
        console.print(f"  Generated [cyan]{len(modules)}[/cyan] modules")
        progress.update(task, completed=True, description="[green]Refactored code[/green]")

        # Step 4: AI Documentation (optional)
        if not no_ai and api_key:
            task = progress.add_task("Adding AI documentation...", total=None)
            try:
                from notebook_to_pipeline.documenter import document_module
                for mod in modules:
                    if mod.name != "main":
                        mod.code = document_module(mod.code, api_key)
            except Exception as e:
                console.print(f"  [yellow]AI documentation skipped: {e}[/yellow]")
            progress.update(task, completed=True, description="[green]Added documentation[/green]")

        # Step 5: Scaffold
        task = progress.add_task("Scaffolding project...", total=None)
        options = ScaffoldOptions(
            include_docker=not no_docker,
            include_ci=not no_ci,
            include_tests=True,
            project_name=project_name,
        )
        created = scaffold_project(modules, analysis, output_dir, options)
        progress.update(task, completed=True, description="[green]Scaffolded project[/green]")

    console.print()
    console.print(f"[bold green]Project created at:[/bold green] {output_dir}")
    console.print(f"[dim]Created {len(created)} files[/dim]")


@main.command()
@click.argument("notebook_path", type=click.Path(exists=True))
@click.option(
    "--format", "-f", "fmt",
    type=click.Choice(["auto", "jupyter", "databricks", "snowflake"]),
    default="auto",
)
def analyze(notebook_path, fmt):
    """Analyze a notebook without converting it."""
    from notebook_to_pipeline.analyzer import analyze_notebook
    from notebook_to_pipeline.parser import auto_detect_format, parse_notebook

    notebook_path = Path(notebook_path)

    if fmt == "auto":
        fmt = auto_detect_format(notebook_path)

    console.print(f"[bold]Analyzing:[/bold] {notebook_path}")
    console.print(f"[bold]Format:[/bold] {fmt}")

    parsed = parse_notebook(notebook_path)
    analysis = analyze_notebook(parsed)

    table = Table(title="Cell Analysis")
    table.add_column("Cell", justify="right")
    table.add_column("Category")
    table.add_column("Functions")
    table.add_column("Imports")

    for ca in analysis.cell_analyses:
        table.add_row(
            str(ca.cell_index),
            ca.category,
            ", ".join(ca.functions) if ca.functions else "-",
            str(len(ca.imports)) if ca.imports else "-",
        )

    console.print(table)

    console.print(f"\n[bold]Summary:[/bold]")
    console.print(f"  Total cells: {len(analysis.cell_analyses)}")
    console.print(f"  Functions: {len(analysis.code_analysis.functions)}")
    console.print(f"  Classes: {len(analysis.code_analysis.classes)}")
    console.print(f"  Dependencies: {', '.join(sorted(analysis.code_analysis.dependencies)) or 'none'}")


@main.command()
def formats():
    """List supported notebook formats."""
    table = Table(title="Supported Notebook Formats")
    table.add_column("Format", style="bold")
    table.add_column("Extensions")
    table.add_column("Description")

    table.add_row("Jupyter", ".ipynb", "Standard Jupyter notebooks (nbformat)")
    table.add_row("Databricks", ".py, .dbc", "Databricks exported notebooks with COMMAND markers")
    table.add_row("Snowflake", ".py, .sql", "Snowflake notebooks with cell markers")

    console.print(table)


if __name__ == "__main__":
    main()
