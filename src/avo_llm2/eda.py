"""Исследовательский анализ корпуса, вопросов и ответов."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from avo_llm2.metrics import normalize, parse_references


def _char_word_stats(series: pd.Series) -> dict[str, float]:
    """Считает длину текстов в символах и словах."""
    lengths_char = series.astype(str).str.len()
    lengths_word = series.astype(str).apply(lambda x: len(x.split()))
    return {
        "count": int(len(series)),
        "chars_mean": float(lengths_char.mean()),
        "chars_p50": float(lengths_char.median()),
        "chars_p90": float(lengths_char.quantile(0.9)),
        "words_mean": float(lengths_word.mean()),
        "words_p50": float(lengths_word.median()),
        "words_p90": float(lengths_word.quantile(0.9)),
    }


def analyze_data(
    passages: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    schema: dict[str, str],
) -> dict[str, Any]:
    """Статистики, согласованность и аномалии."""
    pid_col = schema["passage_id"]
    ptext = schema["passage_text"]
    q_col = schema["question"]
    a_col = schema["answer"]
    g_col = schema["gold_passage"]

    report: dict[str, Any] = {}
    report["sizes"] = {
        "passages": len(passages),
        "train": len(train),
        "test": len(test),
    }
    report["passage_lengths"] = _char_word_stats(passages[ptext])
    report["question_lengths_train"] = _char_word_stats(train[q_col])
    test_qcol = test[schema["test_question"]]
    report["question_lengths_test"] = _char_word_stats(test_qcol)
    report["answer_lengths"] = _char_word_stats(train[a_col])

    report["missing"] = {
        "passages": int(passages.isna().any(axis=1).sum()),
        "train": int(train.isna().any(axis=1).sum()),
        "test": int(test.isna().any(axis=1).sum()),
    }

    dup_passages = int(passages[pid_col].duplicated().sum())
    dup_train_q = int(train[q_col].duplicated().sum())
    report["duplicates"] = {
        "passage_id": dup_passages,
        "train_question": dup_train_q,
    }

    corpus_ids = set(passages[pid_col].astype(str))
    train_pids = train[g_col].astype(str)
    missing_pid = train[~train_pids.isin(corpus_ids)]
    report["train_passage_in_corpus"] = {
        "missing_count": int(len(missing_pid)),
        "missing_fraction": float(len(missing_pid) / max(len(train), 1)),
    }

    in_passage_exact = []
    in_passage_norm = []
    empty_answers = 0
    for _, row in train.iterrows():
        refs = parse_references(row[a_col])
        passage = str(passages.set_index(pid_col).loc[row[g_col], ptext])
        if not refs or refs == [""]:
            empty_answers += 1
        ok_exact = any(ref in passage for ref in refs if ref)
        ok_norm = any(
            normalize(ref) in normalize(passage) for ref in refs if ref
        )
        in_passage_exact.append(ok_exact)
        in_passage_norm.append(ok_norm)

    report["answer_in_passage"] = {
        "exact_fraction": float(np.mean(in_passage_exact)),
        "normalized_fraction": float(np.mean(in_passage_norm)),
        "empty_answers": empty_answers,
    }

    q_per_passage = train.groupby(g_col).size()
    report["questions_per_passage"] = {
        "mean": float(q_per_passage.mean()),
        "max": int(q_per_passage.max()),
        "passages_with_multiple_q": int((q_per_passage > 1).sum()),
    }

    multi_ref = int(train[a_col].astype(str).str.contains(r"\|").sum())
    report["multi_reference_answers"] = multi_ref

    return report
