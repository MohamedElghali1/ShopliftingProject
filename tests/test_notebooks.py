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
