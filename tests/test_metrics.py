"""Тесты метрики token F1."""

from avo_llm2.metrics import normalize, token_f1


def test_normalize_yo_and_punct():
    assert normalize("Ёлка, привет!") == "елка привет"


def test_token_f1_exact():
    assert token_f1("Москва", ["Москва"]) == 1.0


def test_token_f1_partial():
    score = token_f1("река Москва", ["Москва"])
    assert 0.0 < score < 1.0


def test_token_f1_multi_reference():
    assert token_f1("Петр", ["Петром I", "Петр"]) == 1.0


def test_token_f1_both_empty():
    assert token_f1("", [""]) == 1.0
