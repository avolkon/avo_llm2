"""Явные пути данных соревнования на Kaggle."""

from __future__ import annotations

from pathlib import Path

from avo_llm2.data import (
    REQUIRED_FILES,
    _canonical_dir_key,
    _find_kaggle_data_dir,
    iter_kaggle_data_dir_candidates,
)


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


def test_symlink_duplicate_paths_no_error(tmp_path):
    """Два пути к одному каталогу (как на Kaggle) — без RuntimeError."""
    root = tmp_path / "input"
    direct = root / "mephi-llm-rag-sberquad"
    _touch_csvs(direct)
    nested = root / "competitions" / "mephi-llm-rag-sberquad"
    nested.parent.mkdir(parents=True)
    nested.symlink_to(direct.resolve(), target_is_directory=True)

    cands = iter_kaggle_data_dir_candidates(root)
    assert len(cands) >= 2
    keys = {_canonical_dir_key(p) for p in cands}
    assert len(keys) == 1

    found = _find_kaggle_data_dir(root)
    assert found is not None
    assert found.resolve() == direct.resolve()


def test_deterministic_first_explicit_path(tmp_path):
    root = tmp_path / "input"
    direct = root / "mephi-llm-rag-sberquad"
    _touch_csvs(direct)
    other = root / "other-dataset"
    _touch_csvs(other)
    found = _find_kaggle_data_dir(root)
    assert found == direct