"""Эталон метрики по описанию соревнования (до сверки с kaggle_metric.py)."""

import re
import string

_PUNCT = set(string.punctuation + "«»„“”–—…")
_YO = str.maketrans({"ё": "е", "Ё": "Е"})


def normalize_answer(text: str) -> str:
    text = str(text).translate(_YO).lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    return re.sub(r"\s+", " ", text).strip()


def f1_single(prediction: str, ground_truth: str) -> float:
    pred_tokens = normalize_answer(prediction).split()
    gold_tokens = normalize_answer(ground_truth).split()
    if not pred_tokens and not gold_tokens:
        return 1.0
    if not pred_tokens or not gold_tokens:
        return 0.0
    from collections import Counter

    common = Counter(pred_tokens) & Counter(gold_tokens)
    num = sum(common.values())
    if num == 0:
        return 0.0
    p = num / len(pred_tokens)
    r = num / len(gold_tokens)
    return 2 * p * r / (p + r)
