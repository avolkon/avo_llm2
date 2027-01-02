"""Метрики качества ответа и поиска."""

from __future__ import annotations

import re
import string
from collections import Counter
from typing import Iterable, Sequence

# Пунктуация: латиница + типичные русские знаки.
_PUNCT = set(string.punctuation + "«»„“”–—…")

_YO_MAP = str.maketrans({"ё": "е", "Ё": "Е"})


def normalize(text: str) -> str:
    """Нормализация текста в стиле SQuAD с ё→е."""
    if text is None:
        text = ""
    text = str(text).translate(_YO_MAP).lower()
    text = "".join(ch for ch in text if ch not in _PUNCT)
    text = re.sub(r"\s+", " ", text, flags=re.UNICODE).strip()
    return text


def _token_f1_single(prediction: str, reference: str) -> float:
    """Считает token F1 для одной пары предсказание/эталон."""
    pred_tokens = normalize(prediction).split()
    ref_tokens = normalize(reference).split()
    if not pred_tokens and not ref_tokens:
        return 1.0
    if not pred_tokens or not ref_tokens:
        return 0.0
    common = Counter(pred_tokens) & Counter(ref_tokens)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    precision = num_same / len(pred_tokens)
    recall = num_same / len(ref_tokens)
    return 2 * precision * recall / (precision + recall)


def parse_references(answer_cell: str) -> list[str]:
    """Разбор одной или нескольких эталонных строк из ячейки train."""
    if answer_cell is None:
        return [""]
    text = str(answer_cell).strip()
    if not text:
        return [""]
    if "|" in text:
        parts = [p.strip() for p in text.split("|") if p.strip()]
        return parts or [""]
    return [text]


def token_f1(prediction: str, references: Sequence[str]) -> float:
    """Token F1 с максимумом по нескольким эталонам."""
    if not references:
        references = [""]
    return max(_token_f1_single(prediction, ref) for ref in references)


def mean_token_f1(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str]],
) -> float:
    """Средний token F1 по списку вопросов."""
    if not predictions:
        return 0.0
    scores = [
        token_f1(pred, refs)
        for pred, refs in zip(predictions, references_list, strict=False)
    ]
    return sum(scores) / len(scores)


def recall_at_k(ranked_ids: Sequence[str], gold_id: str, k: int) -> float:
    """Recall@k для одного вопроса."""
    top = ranked_ids[:k]
    return 1.0 if gold_id in top else 0.0


def mrr_at_k(ranked_ids: Sequence[str], gold_id: str, k: int) -> float:
    """MRR@k для одного вопроса."""
    for idx, pid in enumerate(ranked_ids[:k], start=1):
        if pid == gold_id:
            return 1.0 / idx
    return 0.0


def aggregate_retrieval(
    all_ranked: Iterable[Sequence[str]],
    gold_ids: Sequence[str],
    k_values: Sequence[int] = (1, 3, 5, 10),
) -> dict[str, float]:
    """Средние Recall@k и MRR@10 по выборке."""
    ranked_list = list(all_ranked)
    n = len(ranked_list)
    if n == 0:
        return {}
    out: dict[str, float] = {}
    for k in k_values:
        out[f"recall@{k}"] = sum(
            recall_at_k(r, g, k) for r, g in zip(ranked_list, gold_ids)
        ) / n
    out["mrr@10"] = sum(
        mrr_at_k(r, g, 10) for r, g in zip(ranked_list, gold_ids)
    ) / n
    return out
