"""The notebooks repeat the code of the .py files, so check that the two still match."""

import ast
import json
from pathlib import Path

NOTEBOOKS = {
    "01_inspect_data": ["inspect_data"],
    "02_make_splits": ["make_splits", "check_overlap"],
    "03_data": ["data"],
    "04_model": ["model"],
    "05_mil": ["mil"],
    "06_train": ["train"],
    "07_finetune": ["finetune"],
    "08_evaluate": ["evaluate"],
    "10_analysis_demo": ["final_run", "errors", "demo", "gradcam"],
}


def definitions(source):
    """Return every top-level function and class, as comparable text."""
    return [ast.dump(node) for node in ast.parse(source).body
            if isinstance(node, (ast.FunctionDef, ast.ClassDef))]


def test_notebooks_match_source():
    for name, modules in NOTEBOOKS.items():
        cells = json.loads(Path(f"notebooks/{name}.ipynb").read_text(encoding="utf-8"))["cells"]
        shown = [item for cell in cells if cell["cell_type"] == "code"
                 for item in definitions("".join(cell["source"]))]
        for module in modules:
            for item in definitions(Path(f"src/{module}.py").read_text(encoding="utf-8")):
                assert item in shown, f"{name} differs from src/{module}.py"


def test_notebooks_run_without_src():
    for path in Path("notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                assert "from src" not in source and "import src" not in source, path.name


def test_copied_code_matches_source():
    """Every copy in notebooks 01-10 must equal a function or class of the same name in src/."""
    originals = {}
    for module in Path("src").glob("*.py"):
        for node in ast.parse(module.read_text(encoding="utf-8")).body:
            if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                originals.setdefault(node.name, set()).add(ast.dump(node))
    for name in NOTEBOOKS:
        for cell in json.loads(Path(f"notebooks/{name}.ipynb").read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                for node in ast.parse("".join(cell["source"])).body:
                    if getattr(node, "name", None) in originals:
                        assert ast.dump(node) in originals[node.name], f"{name}: {node.name}"
