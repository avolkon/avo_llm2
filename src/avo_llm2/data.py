"""Загрузка и проверка данных соревнования."""

from __future__ import annotations

import hashlib
import os
import shutil
import subprocess
import zipfile
from pathlib import Path
from typing import Any

import pandas as pd

from avo_llm2 import config

REQUIRED_FILES = (
    "passages.csv",
    "train.csv",
    "test.csv",
    "sample_submission.csv",
)


def sha256_file(path: Path) -> str:
    """SHA-256 файла."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _pick_column(df: pd.DataFrame, candidates: tuple[str, ...]) -> str:
    """Выбирает первый существующий столбец из кандидатов."""
    for name in candidates:
        if name in df.columns:
            return name
    raise ValueError(
        f"Нет столбца из {candidates}; фактически: {list(df.columns)}"
    )


def detect_schema(
    passages: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
) -> dict[str, str]:
    """Определение имён столбцов по фактическим CSV."""
    passage_id = _pick_column(
        passages,
        ("passage_id", "id", "paragraph_id"),
    )
    passage_text = _pick_column(
        passages,
        ("text", "passage", "passage_text", "context"),
    )
    train_id = _pick_column(train, ("id", "qid", "question_id"))
    question = _pick_column(train, ("question", "query", "text"))
    answer = _pick_column(train, ("answer", "answers", "answer_text"))
    gold_passage = _pick_column(
        train,
        ("passage_id", "paragraph_id", "pid"),
    )
    test_id = _pick_column(test, ("id", "qid", "question_id"))
    test_question = _pick_column(test, ("question", "query", "text"))
    return {
        "passage_id": passage_id,
        "passage_text": passage_text,
        "train_id": train_id,
        "question": question,
        "answer": answer,
        "gold_passage": gold_passage,
        "test_id": test_id,
        "test_question": test_question,
    }


def _read_csv(path: Path) -> pd.DataFrame:
    """Читает CSV с единой кодировкой UTF-8."""
    df = pd.read_csv(path)
    for col in df.columns:
        if col.lower().endswith("id") or col in ("id", "passage_id"):
            df[col] = df[col].astype(str)
    return df


def _path_is_readable_dir(path: Path) -> bool:
    """Проверяет, что путь — читаемая папка."""
    try:
        return path.is_dir()
    except OSError:
        return False


def _dir_has_required_csv(directory: Path) -> bool:
    """Проверяет наличие обязательных CSV в каталоге."""
    return all((directory / name).is_file() for name in REQUIRED_FILES)


def _canonical_dir_key(path: Path) -> str:
    """Ключ каталога для дедупликации (realpath)."""
    try:
        return str(path.resolve())
    except OSError:
        return str(path.absolute())


def iter_kaggle_data_dir_candidates(
    root: Path = config.KAGGLE_INPUT_DIR,
) -> list[Path]:
    """Упорядоченный список каталогов с CSV (допускаются дубли по realpath)."""
    ordered: list[Path] = []
    if not _path_is_readable_dir(root):
        return ordered

    explicit = [
        root / config.KAGGLE_COMPETITION,
        root / "competitions" / config.KAGGLE_COMPETITION,
    ]
    for path in explicit:
        if _path_is_readable_dir(path) and _dir_has_required_csv(path):
            ordered.append(path)

    try:
        children = sorted(root.iterdir(), key=lambda p: p.name.lower())
    except OSError:
        children = []
    for child in children:
        if not _path_is_readable_dir(child):
            continue
        if _dir_has_required_csv(child):
            ordered.append(child)
        try:
            subdirs = sorted(child.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            continue
        for sub in subdirs:
            if _path_is_readable_dir(sub) and _dir_has_required_csv(sub):
                ordered.append(sub)
    return ordered


def _find_kaggle_data_dir(root: Path = config.KAGGLE_INPUT_DIR) -> Path | None:
    """
    Первый каталог с CSV в /kaggle/input.

    Несколько путей к одним данным (симлинки) дедуплицируются по realpath.
    """
    seen: set[str] = set()
    for cand in iter_kaggle_data_dir_candidates(root):
        key = _canonical_dir_key(cand)
        if key in seen:
            continue
        seen.add(key)
        return cand
    return None


def _kaggle_credentials_present() -> bool:
    """Проверяет, задан ли токен Kaggle в окружении."""
    if os.environ.get(config.KAGGLE_TOKEN_NAME):
        return True
    if os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"):
        return True
    if Path.home().joinpath(".kaggle", "kaggle.json").is_file():
        return True
    return False


def download_via_kaggle_api(target_dir: Path) -> Path:
    """Запасная загрузка через Kaggle API."""
    if not _kaggle_credentials_present():
        raise RuntimeError(
            "Нет данных и нет учётных данных Kaggle. "
            f"Подключите датасет на Kaggle или задайте "
            f"{config.KAGGLE_TOKEN_NAME} / KAGGLE_USERNAME+KAGGLE_KEY."
        )
    target_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle",
        "competitions",
        "download",
        "-c",
        config.KAGGLE_COMPETITION,
        "-p",
        str(target_dir),
    ]
    subprocess.run(cmd, check=True, timeout=600)
    zip_path = target_dir / f"{config.KAGGLE_COMPETITION}.zip"
    if zip_path.is_file():
        with zipfile.ZipFile(zip_path, "r") as zf:
            zf.extractall(target_dir)
        zip_path.unlink(missing_ok=True)
    if not all((target_dir / f).is_file() for f in REQUIRED_FILES):
        raise RuntimeError("Kaggle API не скачал все обязательные CSV.")
    return target_dir


def resolve_data_dir(
    local_dir: Path | None = None,
    allow_download: bool = True,
) -> tuple[Path, str]:
    """Выбор каталога данных и источника."""
    kaggle_dir = _find_kaggle_data_dir()
    if kaggle_dir is not None:
        return kaggle_dir, "kaggle_input"
    if local_dir is not None:
        local_dir = Path(local_dir)
        if _path_is_readable_dir(local_dir) and all(
            (local_dir / f).is_file() for f in REQUIRED_FILES
        ):
            return local_dir, "local"
    if allow_download:
        cache = Path(local_dir or "data")
        if all((cache / f).is_file() for f in REQUIRED_FILES):
            return cache, "local"
        return download_via_kaggle_api(cache), "kaggle_api"
    missing = [
        f for f in REQUIRED_FILES if not (Path(local_dir) / f).is_file()
    ]
    raise FileNotFoundError(
        "Не найдены файлы данных: " + ", ".join(missing)
    )


def verify_sha256(data_dir: Path, required: bool = False) -> dict[str, str]:
    """Проверка SHA-256 относительно config.DATA_SHA256."""
    actual: dict[str, str] = {}
    for name in REQUIRED_FILES:
        path = data_dir / name
        actual[name] = sha256_file(path)
    expected = config.DATA_SHA256
    if not expected:
        return actual
    for name, digest in expected.items():
        if name not in actual:
            continue
        if actual[name] != digest:
            msg = (
                f"SHA-256 {name}: ожидалось {digest}, "
                f"получено {actual[name]}"
            )
            if required:
                raise ValueError(msg)
    return actual


def load_data(
    data_dir: Path | str | None = None,
    allow_download: bool = True,
    sha256_required: bool = False,
) -> dict[str, Any]:
    """Загрузка таблиц и метаданных."""
    local = Path(data_dir) if data_dir else Path("data")
    resolved, source = resolve_data_dir(local, allow_download=allow_download)
    if source == "kaggle_input":
        print(f"Каталог данных Kaggle: {resolved}")
    hashes = verify_sha256(resolved, required=sha256_required)

    passages = _read_csv(resolved / "passages.csv")
    train = _read_csv(resolved / "train.csv")
    test = _read_csv(resolved / "test.csv")
    sample = _read_csv(resolved / "sample_submission.csv")

    schema = detect_schema(passages, train, test)
    metric_path = resolved / "kaggle_metric.py"
    return {
        "data_dir": resolved,
        "source": source,
        "sha256": hashes,
        "schema": schema,
        "passages": passages,
        "train": train,
        "test": test,
        "sample_submission": sample,
        "kaggle_metric_path": metric_path if metric_path.is_file() else None,
    }


def copy_metric_for_tests(source: Path, dst: Path) -> None:
    """Копирование kaggle_metric.py для сверки (разработка)."""
    if source.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dst)
