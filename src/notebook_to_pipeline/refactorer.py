"""Code refactoring: split notebook cells into pipeline modules."""

from __future__ import annotations

import re
import textwrap
from dataclasses import dataclass, field

from notebook_to_pipeline.analyzer import CellAnalysis, NotebookAnalysis
from notebook_to_pipeline.parser import ParsedNotebook


@dataclass
class PipelineModule:
    """A module in the generated pipeline project."""

    name: str
    filename: str
    code: str
    description: str


# Mapping from cell categories to module names
CATEGORY_MODULE_MAP = {
    "data_loading": "data",
    "preprocessing": "data",
    "feature_engineering": "features",
    "modeling": "model",
    "evaluation": "evaluate",
    "visualization": "evaluate",
    "utility": "utils",
    "documentation": None,  # skip
}


def _collect_imports(cell_analyses: list[CellAnalysis]) -> dict[str, list[str]]:
    """Collect imports grouped by target module.

    Args:
        cell_analyses: List of cell analyses.

    Returns:
        Dict mapping module name to list of import statements.
    """
    module_imports: dict[str, set[str]] = {}
    for ca in cell_analyses:
        module_name = CATEGORY_MODULE_MAP.get(ca.category)
        if module_name is None:
            continue
        if module_name not in module_imports:
            module_imports[module_name] = set()
        for imp in ca.imports:
            module_imports[module_name].add(imp)
    return {k: sorted(v) for k, v in module_imports.items()}


def _wrap_in_function(code: str, func_name: str, category: str) -> str:
    """Wrap loose code in a function with appropriate signature.

    Args:
        code: The source code to wrap.
        func_name: Name for the generated function.
        category: Cell category for determining signature.

    Returns:
        Code wrapped in a function definition.
    """
    # Check if code already defines a function
    lines = code.strip().splitlines()
    if any(line.strip().startswith("def ") for line in lines):
        return code

    # Determine function signature based on category
    signatures = {
        "data_loading": f"def {func_name}(path: str = None):",
        "preprocessing": f"def {func_name}(data):",
        "feature_engineering": f"def {func_name}(data):",
        "modeling": f"def {func_name}(X_train, y_train):",
        "evaluation": f"def {func_name}(model, X_test, y_test):",
        "utility": f"def {func_name}():",
    }

    signature = signatures.get(category, f"def {func_name}():")
    indented_code = textwrap.indent(code.strip(), "    ")

    # Add a return statement if the code assigns to a variable at the end
    last_line = lines[-1].strip() if lines else ""
    if "=" in last_line and not last_line.startswith(("if ", "for ", "while ", "#")):
        var_name = last_line.split("=")[0].strip()
        if var_name.isidentifier():
            indented_code += f"\n    return {var_name}"

    return f"{signature}\n{indented_code}\n"


def _generate_module_code(
    module_name: str,
    cells_code: list[tuple[str, str]],
    imports: list[str],
) -> str:
    """Generate complete module code.

    Args:
        module_name: Name of the module.
        cells_code: List of (code, category) tuples.
        imports: List of import strings for the module.

    Returns:
        Complete Python module source code.
    """
    parts = [f'"""Module: {module_name} - Auto-generated pipeline module."""\n']

    # Add imports
    if imports:
        seen = set()
        for imp in imports:
            top = imp.split(".")[0]
            stmt = f"import {top}"
            if stmt not in seen:
                parts.append(stmt)
                seen.add(stmt)
        parts.append("")

    # Add functions
    func_counter = {}
    for code, category in cells_code:
        if not code.strip():
            continue

        base_name = f"run_{module_name}"
        count = func_counter.get(base_name, 0)
        func_counter[base_name] = count + 1
        func_name = base_name if count == 0 else f"{base_name}_{count}"

        wrapped = _wrap_in_function(code, func_name, category)
        parts.append(wrapped)

    # Add main block
    parts.append("")
    parts.append('if __name__ == "__main__":')
    first_func = f"run_{module_name}"
    parts.append(f"    {first_func}()")
    parts.append("")

    return "\n".join(parts)


def _generate_main_module(module_names: list[str]) -> str:
    """Generate main.py pipeline runner.

    Args:
        module_names: Names of the pipeline modules.

    Returns:
        Source code for main.py.
    """
    parts = ['"""Main pipeline runner."""\n']

    # Imports
    for name in module_names:
        parts.append(f"from {name} import run_{name}")
    parts.append("")
    parts.append("")

    # Main function
    parts.append("def run_pipeline():")
    parts.append('    """Execute the full ML pipeline."""')

    if "data" in module_names:
        parts.append("    data = run_data()")
    if "features" in module_names:
        parts.append("    features = run_features(data)")
    if "model" in module_names:
        if "features" in module_names:
            parts.append("    model = run_model(features, None)")
        else:
            parts.append("    model = run_model(None, None)")
    if "evaluate" in module_names:
        parts.append("    run_evaluate(model, None, None)")

    # If none of the specific modules exist, just call each
    has_specific = any(n in module_names for n in ("data", "features", "model", "evaluate"))
    if not has_specific:
        for name in module_names:
            parts.append(f"    run_{name}()")

    parts.append("    print('Pipeline complete.')")
    parts.append("")
    parts.append("")

    # Entry point
    parts.append('if __name__ == "__main__":')
    parts.append("    run_pipeline()")
    parts.append("")

    return "\n".join(parts)


def refactor_notebook(
    analysis: NotebookAnalysis,
    parsed: ParsedNotebook | None = None,
) -> list[PipelineModule]:
    """Refactor a notebook analysis into pipeline modules.

    Args:
        analysis: NotebookAnalysis from the analyzer.
        parsed: Optional ParsedNotebook for source code access.

    Returns:
        List of PipelineModule objects.
    """
    # Group cells by target module
    module_cells: dict[str, list[tuple[str, str]]] = {}
    module_imports = _collect_imports(analysis.cell_analyses)

    for ca in analysis.cell_analyses:
        module_name = CATEGORY_MODULE_MAP.get(ca.category)
        if module_name is None:
            continue

        # Get source code from parsed notebook or use empty
        source = ""
        if parsed and ca.cell_index < len(parsed.cells):
            source = parsed.cells[ca.cell_index].source

        if module_name not in module_cells:
            module_cells[module_name] = []
        module_cells[module_name].append((source, ca.category))

    # Generate modules
    modules = []
    descriptions = {
        "data": "Data loading and preprocessing",
        "features": "Feature engineering",
        "model": "Model training",
        "evaluate": "Model evaluation and metrics",
        "utils": "Utility functions and helpers",
    }

    for name in ["data", "features", "model", "evaluate", "utils"]:
        if name not in module_cells:
            continue

        code = _generate_module_code(
            name,
            module_cells[name],
            module_imports.get(name, []),
        )
        modules.append(
            PipelineModule(
                name=name,
                filename=f"{name}.py",
                code=code,
                description=descriptions.get(name, f"{name} module"),
            )
        )

    # Always generate main.py
    module_names = [m.name for m in modules]
    main_code = _generate_main_module(module_names)
    modules.append(
        PipelineModule(
            name="main",
            filename="main.py",
            code=main_code,
            description="Main pipeline runner",
        )
    )

    return modules
