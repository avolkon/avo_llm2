"""Явные пути данных соревнования на Kaggle."""

from __future__ import annotations

from pathlib import Path

from avo_llm2.data import REQUIRED_FILES, _find_kaggle_data_dir


def _touch_csvs(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for name in REQUIRED_FILES:
        (folder / name).write_text("id\n", encoding="utf-8")


def test_explicit_competition_input_path(tmp_path):
    root = tmp_path / "input"
    direct = root / "mephi-llm-rag-sberquad"
    _touch_csvs(direct)
    found = _find_kaggle_data_dir(root)
    assert found == direct


def test_explicit_competitions_subdir_path(tmp_path):
    root = tmp_path / "input"
    nested = root / "competitions" / "mephi-llm-rag-sberquad"
    _touch_csvs(nested)
    found = _find_kaggle_data_dir(root)
    assert found == nested