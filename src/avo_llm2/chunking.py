"""Разбиение абзацев на фрагменты."""

from __future__ import annotations

import re

import pandas as pd

WORD_RE = re.compile(r"\w+", flags=re.UNICODE)


def _words(text: str) -> list[str]:
    """Возвращает список слов текста."""
    return WORD_RE.findall(str(text))


def split_passages(
    passages: pd.DataFrame,
    passage_id_col: str,
    text_col: str,
    chunk_words: int = 150,
    overlap: int = 30,
    as_chunks: bool = False,
) -> pd.DataFrame:
    """Целые абзацы или перекрывающиеся окна слов."""
    rows: list[dict] = []
    for _, row in passages.iterrows():
        pid = str(row[passage_id_col])
        text = str(row[text_col])
        if not as_chunks:
            rows.append(
                {
                    "passage_id": pid,
                    "chunk_id": f"{pid}__0",
                    "text": text,
                    "word_start": 0,
                    "word_end": len(_words(text)),
                }
            )
            continue
        words = _words(text)
        if not words:
            rows.append(
                {
                    "passage_id": pid,
                    "chunk_id": f"{pid}__0",
                    "text": "",
                    "word_start": 0,
                    "word_end": 0,
                }
            )
            continue
        step = max(chunk_words - overlap, 1)
        idx = 0
        start = 0
        while start < len(words):
            end = min(start + chunk_words, len(words))
            chunk_text = " ".join(words[start:end])
            rows.append(
                {
                    "passage_id": pid,
                    "chunk_id": f"{pid}__{idx}",
                    "text": chunk_text,
                    "word_start": start,
                    "word_end": end,
                }
            )
            if end >= len(words):
                break
            start += step
            idx += 1
    return pd.DataFrame(rows)


def aggregate_chunk_scores(
    hits: list[list[tuple[str, str, float]]],
) -> list[list[tuple[str, str, float]]]:
    """
    Агрегация оценок окон: для каждого passage_id берётся максимум.
    hits: список вопросов; элемент — (passage_id, text, score).
    """
    aggregated: list[list[tuple[str, str, float]]] = []
    for question_hits in hits:
        best: dict[str, tuple[str, float]] = {}
        for pid, text, score in question_hits:
            if pid not in best or score > best[pid][1]:
                best[pid] = (text, score)
        merged = [(pid, text, sc) for pid, (text, sc) in best.items()]
        merged.sort(key=lambda x: (-x[2], x[0]))
        aggregated.append(merged)
    return aggregated
