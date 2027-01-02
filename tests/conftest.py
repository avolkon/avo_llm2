"""Общие фикстуры pytest."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

PASSAGES = [
    {
        "passage_id": "p_moscow",
        "text": (
            "Москва — столица России. Город стоит на реке Москве. "
            "Население превышает 13 миллионов человек."
        ),
    },
    {
        "passage_id": "p_spb",
        "text": (
            "Санкт-Петербург основан Петром I в 1703 году. "
            "Город известен как культурная столица."
        ),
    },
    {
        "passage_id": "p_baikal",
        "text": (
            "Озеро Байкал — самое глубокое озеро на Земле. "
            "Оно находится в Сибири и содержит пятое часть пресной воды."
        ),
    },
    {
        "passage_id": "p_pushkin",
        "text": (
            "Александр Пушкин родился в 1799 году. "
            "Он считается основоположником современного русского языка."
        ),
    },
    {
        "passage_id": "p_volga",
        "text": (
            "Волга — самая длинная река Европы. "
            "Она впадает в Каспийское море."
        ),
    },
    {
        "passage_id": "p_tverskaya",
        "text": (
            "Тверская улица проходит через центр Москвы. "
            "Это одна из главных магистралей города."
        ),
    },
]


def _train_rows() -> list[dict]:
    rows = [
        ("t1", "Какая река протекает через Москву?", "Москве", "p_moscow"),
        ("t2", "Сколько человек живёт в Москве?", "13 миллионов", "p_moscow"),
        ("t3", "Кто основал Санкт-Петербург?", "Петром I", "p_spb"),
        ("t4", "В каком году основан Петербург?", "1703", "p_spb"),
        ("t5", "Где находится Байкал?", "Сибири", "p_baikal"),
        ("t6", "Какое озеро самое глубокое?", "Байкал", "p_baikal"),
        ("t7", "Когда родился Пушкин?", "1799", "p_pushkin"),
        ("t8", "Кто основоположник русского языка?", "Пушкин", "p_pushkin"),
        ("t9", "Куда впадает Волга?", "Каспийское море", "p_volga"),
        ("t10", "Самая длинная река Европы?", "Волга", "p_volga"),
        ("t11", "Где Тверская улица?", "Москвы", "p_tverskaya"),
        ("t12", "Что за улица в центре?", "Тверская", "p_tverskaya"),
    ]
    return [
        {
            "id": rid,
            "question": q,
            "answer": a,
            "passage_id": pid,
        }
        for rid, q, a, pid in rows
    ]


@pytest.fixture()
def kaggle_data_bundle(monkeypatch, synthetic_dir):
    """Синтетические CSV, как будто они в /kaggle/input."""
    import avo_llm2.data as data_mod
    from avo_llm2.data import load_data

    def _mock_kaggle(_root=None):
        return synthetic_dir

    monkeypatch.setattr(data_mod, "_find_kaggle_data_dir", _mock_kaggle)
    return load_data()


@pytest.fixture()
def synthetic_dir(tmp_path: Path) -> Path:
    """Каталог с CSV в форме соревнования."""
    d = tmp_path / "data"
    d.mkdir()
    pd.DataFrame(PASSAGES).to_csv(d / "passages.csv", index=False)
    pd.DataFrame(_train_rows()).to_csv(d / "train.csv", index=False)
    pd.DataFrame(
        [
            {"id": "x1", "question": "Столица России?"},
            {"id": "x2", "question": "Год рождения Пушкина?"},
        ]
    ).to_csv(d / "test.csv", index=False)
    pd.DataFrame({"id": ["x1", "x2"], "answer": ["", ""]}).to_csv(
        d / "sample_submission.csv",
        index=False,
    )
    return d
