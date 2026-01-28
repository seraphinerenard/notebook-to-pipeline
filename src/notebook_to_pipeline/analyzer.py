"""AST-based code analysis for notebook cells."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field

from notebook_to_pipeline.parser import NotebookCell, ParsedNotebook


@dataclass
class CellAnalysis:
    """Analysis of a single notebook cell."""

    cell_index: int
    category: str  # data_loading, preprocessing, feature_engineering, modeling, evaluation, visualization, utility
    imports: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    global_vars: list[str] = field(default_factory=list)
    data_io: list[str] = field(default_factory=list)
    model_ops: list[str] = field(default_factory=list)
    variables_defined: list[str] = field(default_factory=list)
    variables_used: list[str] = field(default_factory=list)


@dataclass
class CodeAnalysis:
    """Aggregate code analysis results."""

    imports: list[str] = field(default_factory=list)
    functions: list[str] = field(default_factory=list)
    classes: list[str] = field(default_factory=list)
    global_vars: list[str] = field(default_factory=list)
    data_io: list[str] = field(default_factory=list)
    model_ops: list[str] = field(default_factory=list)
    dependencies: set[str] = field(default_factory=set)


@dataclass
class NotebookAnalysis:
    """Complete analysis of a notebook."""

    cell_analyses: list[CellAnalysis]
    code_analysis: CodeAnalysis
    dependency_graph: dict[str, list[int]]
    cell_order: list[int]


# Keywords for classifying cells
DATA_LOADING_KEYWORDS = {
    "read_csv", "read_excel", "read_parquet", "read_json", "read_sql",
    "load_data", "open", "fetch", "download", "pd.read", "spark.read",
    "pd.DataFrame", "from_pandas", "load_dataset",
}

PREPROCESSING_KEYWORDS = {
    "fillna", "dropna", "replace", "astype", "merge", "concat", "join",
    "rename", "drop", "filter", "clean", "preprocess", "transform",
    "normalize", "standardize", "encode", "LabelEncoder", "OneHotEncoder",
}

FEATURE_KEYWORDS = {
    "feature", "get_dummies", "polynomial", "interaction",
    "FeatureUnion", "ColumnTransformer", "Pipeline",
    "pca", "PCA", "SelectKBest", "feature_importance",
}

MODELING_KEYWORDS = {
    "fit", "train", "model", "classifier", "regressor",
    "RandomForest", "XGBoost", "LinearRegression", "LogisticRegression",
    "Sequential", "compile", "neural", "sklearn", "torch", "tensorflow",
    "keras", "predict", "GridSearchCV", "cross_val",
}

EVALUATION_KEYWORDS = {
    "accuracy", "precision", "recall", "f1", "score", "evaluate",
    "confusion_matrix", "classification_report", "roc", "auc",
    "mean_squared_error", "r2_score", "metric", "loss",
}

VISUALIZATION_KEYWORDS = {
    "plot", "plt", "figure", "ax", "subplot", "seaborn", "sns",
    "matplotlib", "plotly", "chart", "graph", "hist", "scatter",
    "bar", "heatmap", "show", "display", "imshow",
}


def _extract_ast_info(source: str) -> dict:
    """Extract information from Python source using AST parsing.

    Args:
        source: Python source code string.

    Returns:
        Dictionary with imports, functions, classes, global_vars.
    """
    result = {
        "imports": [],
        "functions": [],
        "classes": [],
        "global_vars": [],
        "variables_defined": [],
    }

    try:
        tree = ast.parse(source)
    except SyntaxError:
        return result

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                result["imports"].append(alias.name)
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            for alias in node.names:
                result["imports"].append(f"{module}.{alias.name}")

    for node in ast.iter_child_nodes(tree):
        if isinstance(node, ast.FunctionDef) or isinstance(node, ast.AsyncFunctionDef):
            result["functions"].append(node.name)
        elif isinstance(node, ast.ClassDef):
            result["classes"].append(node.name)
        elif isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    result["global_vars"].append(target.id)
                    result["variables_defined"].append(target.id)
        elif isinstance(node, ast.AugAssign):
            if isinstance(node.target, ast.Name):
                result["variables_defined"].append(node.target.id)

    return result


def _classify_cell(source: str, ast_info: dict) -> str:
    """Classify a cell into a category based on its content.

    Args:
        source: Source code of the cell.
        ast_info: AST-extracted information.

    Returns:
        Category string.
    """
    source_lower = source.lower()

    # If the cell is only imports, classify as utility
    if ast_info["imports"] and not ast_info["functions"] and not ast_info["classes"]:
        non_import_lines = [
            line for line in source.strip().splitlines()
            if line.strip() and not line.strip().startswith(("import ", "from ", "#"))
        ]
        if not non_import_lines:
            return "utility"

    # Check against keyword sets (order matters for priority)
    def _matches(keywords: set) -> int:
        return sum(1 for kw in keywords if kw.lower() in source_lower)

    scores = {
        "visualization": _matches(VISUALIZATION_KEYWORDS),
        "evaluation": _matches(EVALUATION_KEYWORDS),
        "modeling": _matches(MODELING_KEYWORDS),
        "feature_engineering": _matches(FEATURE_KEYWORDS),
        "preprocessing": _matches(PREPROCESSING_KEYWORDS),
        "data_loading": _matches(DATA_LOADING_KEYWORDS),
    }

    best = max(scores, key=scores.get)
    if scores[best] > 0:
        return best

    # Default classification
    if ast_info["functions"] or ast_info["classes"]:
        return "utility"

    return "utility"


def _detect_data_io(source: str) -> list[str]:
    """Detect data I/O operations in source code."""
    ops = []
    io_patterns = [
        r"(?:pd\.)?read_\w+\s*\(",
        r"\.to_\w+\s*\(",
        r"open\s*\(",
        r"\.save\s*\(",
        r"\.load\s*\(",
        r"spark\.read",
        r"\.write\.",
    ]
    for pattern in io_patterns:
        matches = re.findall(pattern, source)
        ops.extend(matches)
    return ops


def _detect_model_ops(source: str) -> list[str]:
    """Detect model operations in source code."""
    ops = []
    model_patterns = [
        r"\.fit\s*\(",
        r"\.predict\s*\(",
        r"\.transform\s*\(",
        r"\.evaluate\s*\(",
        r"\.compile\s*\(",
        r"\.train\s*\(",
    ]
    for pattern in model_patterns:
        matches = re.findall(pattern, source)
        ops.extend(matches)
    return ops


def analyze_cell(cell: NotebookCell) -> CellAnalysis:
    """Analyze a single notebook cell.

    Args:
        cell: The notebook cell to analyze.

    Returns:
        CellAnalysis with classification and extracted information.
    """
    if cell.cell_type != "code":
        return CellAnalysis(
            cell_index=cell.cell_index,
            category="documentation",
        )

    ast_info = _extract_ast_info(cell.source)
    category = _classify_cell(cell.source, ast_info)
    data_io = _detect_data_io(cell.source)
    model_ops = _detect_model_ops(cell.source)

    return CellAnalysis(
        cell_index=cell.cell_index,
        category=category,
        imports=ast_info["imports"],
        functions=ast_info["functions"],
        classes=ast_info["classes"],
        global_vars=ast_info["global_vars"],
        data_io=data_io,
        model_ops=model_ops,
        variables_defined=ast_info["variables_defined"],
        variables_used=[],
    )


def build_dependency_graph(cells: list[NotebookCell]) -> dict[str, list[int]]:
    """Build a mapping of variable names to the cell indices that define them.

    Args:
        cells: List of notebook cells.

    Returns:
        Dictionary mapping variable names to lists of cell indices.
    """
    graph: dict[str, list[int]] = {}
    for cell in cells:
        if cell.cell_type != "code":
            continue
        ast_info = _extract_ast_info(cell.source)
        for var in ast_info["variables_defined"]:
            if var not in graph:
                graph[var] = []
            graph[var].append(cell.cell_index)
    return graph


def _extract_dependencies(imports: list[str]) -> set[str]:
    """Extract package dependencies from import statements."""
    deps = set()
    for imp in imports:
        top_level = imp.split(".")[0]
        # Map common aliases
        alias_map = {
            "sklearn": "scikit-learn",
            "cv2": "opencv-python",
            "PIL": "Pillow",
            "yaml": "pyyaml",
        }
        dep = alias_map.get(top_level, top_level)
        # Skip standard library modules
        stdlib = {
            "os", "sys", "re", "json", "math", "collections", "itertools",
            "functools", "pathlib", "typing", "dataclasses", "abc",
            "datetime", "time", "logging", "warnings", "copy", "io",
            "csv", "ast", "argparse", "unittest", "tempfile", "shutil",
            "glob", "hashlib", "pickle", "random", "string", "textwrap",
        }
        if top_level not in stdlib:
            deps.add(dep)
    return deps


def analyze_notebook(parsed: ParsedNotebook) -> NotebookAnalysis:
    """Analyze a complete parsed notebook.

    Args:
        parsed: ParsedNotebook to analyze.

    Returns:
        NotebookAnalysis with cell classifications and dependency graph.
    """
    cell_analyses = [analyze_cell(cell) for cell in parsed.cells]

    all_imports = []
    all_functions = []
    all_classes = []
    all_globals = []
    all_data_io = []
    all_model_ops = []

    for ca in cell_analyses:
        all_imports.extend(ca.imports)
        all_functions.extend(ca.functions)
        all_classes.extend(ca.classes)
        all_globals.extend(ca.global_vars)
        all_data_io.extend(ca.data_io)
        all_model_ops.extend(ca.model_ops)

    dependencies = _extract_dependencies(all_imports)

    code_analysis = CodeAnalysis(
        imports=all_imports,
        functions=all_functions,
        classes=all_classes,
        global_vars=all_globals,
        data_io=all_data_io,
        model_ops=all_model_ops,
        dependencies=dependencies,
    )

    dep_graph = build_dependency_graph(parsed.cells)
    cell_order = [ca.cell_index for ca in cell_analyses if ca.category != "documentation"]

    return NotebookAnalysis(
        cell_analyses=cell_analyses,
        code_analysis=code_analysis,
        dependency_graph=dep_graph,
        cell_order=cell_order,
    )
