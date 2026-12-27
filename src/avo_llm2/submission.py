"""Формирование и проверка файла ответа."""

from __future__ import annotations

from pathlib import Path

import pandas as pd


def validate_submission(
    submission: pd.DataFrame,
    test_ids: pd.Series,
) -> list[str]:
    """Проверка столбцов, полноты и уникальности id."""
    errors: list[str] = []
    expected_cols = {"id", "answer"}
    if set(submission.columns) != expected_cols:
        errors.append(
            "Столбцы должны быть ровно id,answer; "
            f"получено {list(submission.columns)}"
        )
    sub_ids = submission["id"].astype(str)
    gold_ids = test_ids.astype(str)
    if sub_ids.duplicated().any():
        errors.append("Дублирующиеся id в submission")
    missing = set(gold_ids) - set(sub_ids)
    extra = set(sub_ids) - set(gold_ids)
    if missing:
        errors.append(f"Нет ответа для id: {len(missing)} шт.")
    if extra:
        errors.append(f"Лишние id: {len(extra)} шт.")
    if submission["answer"].isna().any():
        errors.append("Пустые answer недопустимы")
    return errors


def write_submission(
    path: Path,
    ids: pd.Series,
    answers: list[str],
) -> pd.DataFrame:
    """Запись CSV id,answer."""
    df = pd.DataFrame(
        {
            "id": ids.astype(str),
            "answer": [str(a) if a is not None else "" for a in answers],
        }
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False, lineterminator="\n")
    return df
