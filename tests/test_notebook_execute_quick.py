"""Полное выполнение ноутбука в быстром режиме (CPU, синтетика)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "avo_llm2.ipynb"
OUT = ROOT / "notebooks" / "executed_quick.ipynb"


def _ensure_synthetic_data(data_dir: Path) -> None:
    from tests.conftest import PASSAGES, _train_rows

    data_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(PASSAGES).to_csv(data_dir / "passages.csv", index=False)
    pd.DataFrame(_train_rows()).to_csv(data_dir / "train.csv", index=False)
    pd.DataFrame(
        [
            {"id": "x1", "question": "Столица России?"},
            {"id": "x2", "question": "Год рождения Пушкина?"},
        ]
    ).to_csv(data_dir / "test.csv", index=False)
    pd.DataFrame({"id": ["x1", "x2"], "answer": ["", ""]}).to_csv(
        data_dir / "sample_submission.csv",
        index=False,
    )


def test_notebook_executes_end_to_end_quick(monkeypatch):
    data_dir = ROOT / "data"
    _ensure_synthetic_data(data_dir)
    monkeypatch.chdir(ROOT)
    env = os.environ.copy()
    env["AVO_NOTEBOOK_QUICK"] = "1"
    env["AVO_DATA_DIR"] = str(data_dir.resolve())
    env.pop("PYTHONPATH", None)

    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "jupyter",
            "nbconvert",
            "--to",
            "notebook",
            "--execute",
            str(NOTEBOOK),
            "--output",
            str(OUT.relative_to(ROOT / "notebooks")),
            "--ExecutePreprocessor.timeout=600",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert proc.returncode == 0, (proc.stderr or proc.stdout)[-5000:]
    assert OUT.is_file()