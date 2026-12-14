"""Static AST and structure checks ensuring app/dashboard.py stays Pyodide-safe."""

from __future__ import annotations

import ast
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
DASHBOARD_PATH = REPO_ROOT / "app" / "dashboard.py"
NOTEBOOK_PATH = REPO_ROOT / "notebooks" / "CellGemma_Evaluation_Gate.ipynb"
FORBIDDEN_IMPORTS = {"torch", "transformers", "bitsandbytes", "accelerate", "llama_cpp"}


def test_dashboard_has_no_gpu_or_non_pyodide_imports_and_covers_three_views() -> None:
    source = DASHBOARD_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_roots: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                imported_roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_roots.add(node.module.split(".")[0])

    assert imported_roots.isdisjoint(FORBIDDEN_IMPORTS)
    assert "marimo" in imported_roots
    assert "cache/results_cache.json" in source
    assert "View A:" in source
    assert "View B:" in source
    assert "View C:" in source
    assert "temp" not in imported_roots


def test_cookbook_notebook_valid_nbformat_and_checklist_fields() -> None:
    nb = json.loads(NOTEBOOK_PATH.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "tfo-notebook-buttons" in full_text
    assert "colab.research.google.com/github/google-gemma/cookbook" in full_text
    assert "HF_TOKEN" in full_text
    assert "validate-cache" in full_text
    assert "LeanoA" in full_text
