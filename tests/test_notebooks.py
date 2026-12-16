"""The notebooks repeat the code of the .py files, so check that the two still match."""

import ast
import json
import re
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

def test_notebooks_import_only_notebook_code():
    for path in Path("notebooks").glob("*.ipynb"):
        for cell in json.loads(path.read_text(encoding="utf-8"))["cells"]:
            if cell["cell_type"] == "code":
                source = "".join(cell["source"])
                for module in re.findall(r"from src\.(\w+) import", source):
                    assert module == "notebook_code", f"{path.name} imports src.{module}"
                for name in re.findall(r"from src import (\w+)", source):
                    assert name == "notebook_code", f"{path.name} imports src.{name}"


def test_notebook_code_matches_source():
    """Each copy in src/notebook_code.py must equal the original, after three renames."""
    originals = []
    for module in Path("src").glob("*.py"):
        if module.stem == "notebook_code":
            continue
        source = module.read_text(encoding="utf-8")
        if module.stem == "train":
            source = source.replace("def main(", "def train_main(")
        if module.stem == "finetune":
            source = source.replace("def main(", "def finetune_main(")
            source = re.sub(r"\btrain_epoch\b", "finetune_epoch", source)
        originals += definitions(source)
    for item in definitions(Path("src/notebook_code.py").read_text(encoding="utf-8")):
        assert item in originals, f"src/notebook_code.py has a changed copy: {item[:80]}"
