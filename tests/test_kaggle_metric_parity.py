"""Сверка с локальной копией kaggle_metric.py, если она есть."""

import importlib.util
from pathlib import Path

import pytest

from avo_llm2.metrics import token_f1

REFERENCE_PATH = Path(__file__).resolve().parent / "reference_kaggle_metric.py"


@pytest.mark.skipif(not REFERENCE_PATH.is_file(), reason="нет reference_kaggle_metric")
def test_parity_with_reference():
    spec = importlib.util.spec_from_file_location(
        "kaggle_metric",
        REFERENCE_PATH,
    )
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    cases = [
        ("Москва", "Москва"),
        ("ёлка", "елка"),
        ("", ""),
        ("река Москва", "Москве"),
    ]
    for pred, gold in cases:
        ours = token_f1(pred, [gold])
        theirs = mod.f1_single(pred, gold)
        assert abs(ours - theirs) < 1e-9
