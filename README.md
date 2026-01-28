<div align="center">

# notebook-to-pipeline

**Convert Jupyter, Databricks & Snowflake Notebooks to Production ML Pipelines**

[![PyPI](https://img.shields.io/pypi/v/notebook-to-pipeline)](https://pypi.org/project/notebook-to-pipeline/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/downloads/)
[![MIT License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/seraphine-renard/notebook-to-pipeline/ci.yml?label=tests)](https://github.com/seraphine-renard/notebook-to-pipeline/actions)

Transform messy data science notebooks into clean, tested, production-ready ML pipeline packages -- automatically.

</div>

---

## Features

- **Multi-format support** -- Jupyter (.ipynb), Databricks (.py/.dbc), and Snowflake (.py/.sql) notebooks
- **Intelligent code analysis** -- AST-based parsing classifies cells into data loading, feature engineering, modeling, evaluation, and utilities
- **Automatic refactoring** -- Splits notebook code into clean, modular Python files with proper function signatures
- **AI-powered documentation** -- Uses Claude to add docstrings, type hints, and generate project README
- **Full project scaffolding** -- Generates pyproject.toml, Dockerfile, CI/CD workflows, tests, and Makefile
- **Dependency detection** -- Automatically identifies required packages from import statements
- **Rich CLI** -- Beautiful terminal output with progress indicators

## Quick Start

```bash
pip install notebook-to-pipeline
```

Convert a notebook:

```bash
notebook-to-pipeline convert my_analysis.ipynb --output-dir ./my-pipeline
```

Or use the short alias:

```bash
nb2pipe convert my_analysis.ipynb -o ./my-pipeline
```

Analyze without converting:

```bash
nb2pipe analyze my_analysis.ipynb
```

## Supported Formats

| Format     | Extensions   | Detection                                      |
|------------|--------------|-------------------------------------------------|
| Jupyter    | `.ipynb`     | Standard nbformat notebooks                     |
| Databricks | `.py`, `.dbc`| `# COMMAND ----------` or `# Databricks notebook source` markers |
| Snowflake  | `.py`, `.sql`| `-- Snowflake Notebook Cell` markers            |

Format is auto-detected, or specify manually:

```bash
nb2pipe convert notebook.py --format databricks
```

## Example

**Before** -- a messy notebook:

```
my_analysis.ipynb
  Cell 1: import pandas, sklearn, matplotlib...
  Cell 2: df = pd.read_csv('data.csv')
  Cell 3: df.fillna(0)...
  Cell 4: X = df.drop('target')...
  Cell 5: model = RandomForest(); model.fit(X, y)
  Cell 6: print(accuracy_score(...))
  Cell 7: plt.plot(...)
```

**After** -- a clean project:

```
my-pipeline/
  pyproject.toml
  Dockerfile
  Makefile
  .github/workflows/ci.yml
  .gitignore
  src/
    __init__.py
    data.py          # Data loading and preprocessing
    features.py      # Feature engineering
    model.py         # Model training
    evaluate.py      # Evaluation and metrics
    utils.py         # Helper functions
    main.py          # Pipeline runner
  tests/
    __init__.py
    test_data.py
    test_model.py
    test_evaluate.py
    ...
```

## CLI Options

```
notebook-to-pipeline convert <notebook> [OPTIONS]

Options:
  -o, --output-dir PATH     Output directory (default: ./output)
  -n, --project-name TEXT   Project name
  -f, --format FORMAT       auto | jupyter | databricks | snowflake
  --no-docker               Skip Dockerfile generation
  --no-ci                   Skip CI workflow generation
  --no-ai                   Skip AI documentation
  --api-key TEXT            Anthropic API key (or set ANTHROPIC_API_KEY)
```

## Development

```bash
git clone https://github.com/seraphine-renard/notebook-to-pipeline.git
cd notebook-to-pipeline
pip install -e ".[dev]"
pytest -v
```

## License

MIT License. See [LICENSE](LICENSE) for details.
