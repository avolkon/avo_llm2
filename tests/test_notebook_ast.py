"""Синтаксическая целостность ноутбука avo_llm2.ipynb."""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "avo_llm2.ipynb"
BUILD_SCRIPT = ROOT / "scripts" / "build_notebook.py"


def _cell_python_source(cell: dict) -> str:
    lines = []
    for line in cell.get("source", []):
        stripped = line.strip()
        if (
            stripped.startswith("%pip")
            or stripped.startswith("%%")
            or stripped.startswith("!")
        ):
            continue
        if stripped.startswith("# @title"):
            continue
        lines.append(line)
    return "".join(lines)


def _load_notebook() -> dict:
    assert NOTEBOOK.is_file(), f"Нет файла {NOTEBOOK}"
    return json.loads(NOTEBOOK.read_text(encoding="utf-8"))


def test_build_notebook_script_succeeds():
    proc = subprocess.run(
        [sys.executable, str(BUILD_SCRIPT)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert proc.returncode == 0, proc.stderr or proc.stdout


def test_all_code_cells_parse_with_ast():
    nb = _load_notebook()
    errors: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = _cell_python_source(cell)
        if not code.strip():
            continue
        try:
            ast.parse(code)
        except SyntaxError as exc:
            errors.append(f"ячейка {idx}: {exc}")
    assert not errors, "\n".join(errors)
    for idx, cell in enumerate(nb["cells"]):
        if cell["cell_type"] != "code":
            continue
        code = _cell_python_source(cell)
        for lineno, line in enumerate(code.splitlines(), start=1):
            if "avo_llm2" in line and (
                line.strip().startswith("from ") or " import " in line
            ):
                pytest.fail(
                    f"ячейка {idx}, строка {lineno}: импорт avo_llm2 в ноутбуке"
                )


def test_leaderboard_markdown_has_png_attachment():
    nb = _load_notebook()
    cells_with_shot = []
    for cell in nb["cells"]:
        if cell.get("cell_type") != "markdown":
            continue
        src = "".join(cell.get("source", []))
        if "attachment:leaderboard.png" in src:
            cells_with_shot.append(cell)
    assert len(cells_with_shot) == 1
    shot = cells_with_shot[0]
    assert "leaderboard.png" in shot.get("attachments", {})
    assert "image/png" in shot["attachments"]["leaderboard.png"]


def test_library_cell_has_dataclasses_and_classes():
    nb = _load_notebook()
    parts: list[str] = []
    for cell in nb["cells"]:
        if cell["cell_type"] != "code":
            continue
        src = _cell_python_source(cell)
        if "@dataclass" in src or "class RAGPipeline" in src or "class Hit" in src:
            parts.append(src)
    big = "\n".join(parts)
    assert big, "Не найден код библиотеки в ячейках ноутбука"
    assert big.count("@dataclass") >= 4
    assert "class Hit" in big
    assert "class PipelineConfig" in big
    tree = ast.parse(big)
    class_names = {
        n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)
    }
    for name in (
        "Hit",
        "PipelineConfig",
        "RunConfig",
        "RAGPipeline",
        "TfidfRetriever",
    ):
        assert name in class_names