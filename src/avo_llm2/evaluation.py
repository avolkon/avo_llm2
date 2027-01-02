"""Валидация, сравнение экспериментов и анализ ошибок."""

from __future__ import annotations

import json
import random
import time
from dataclasses import asdict
from typing import Any, Callable

import numpy as np
import pandas as pd

from avo_llm2 import config
from avo_llm2.config import PipelineConfig
from avo_llm2.metrics import (
    aggregate_retrieval,
    mean_token_f1,
    parse_references,
    token_f1,
)
from avo_llm2.pipeline import RAGPipeline
from avo_llm2.retrieval import Hit


def set_seed(seed: int = config.SEED) -> None:
    """Фиксация seed для воспроизводимости."""
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def make_splits(
    train: pd.DataFrame,
    passage_id_col: str,
    seed: int = config.SEED,
) -> dict[str, pd.DataFrame]:
    """Групповое разбиение по passage_id: fit / dev / holdout."""
    grouped = train.groupby(passage_id_col)
    passage_ids = sorted({str(k) for k in grouped.groups.keys()})
    rng = random.Random(seed)
    rng.shuffle(passage_ids)
    n = len(passage_ids)
    n_fit = int(n * config.SPLIT_FIT)
    n_dev = int(n * config.SPLIT_DEV)
    fit_ids = set(passage_ids[:n_fit])
    dev_ids = set(passage_ids[n_fit: n_fit + n_dev])
    holdout_ids = set(passage_ids[n_fit + n_dev:])

    def _mask(ids: set[str]) -> pd.Series:
        """Маска строк train по множеству passage_id."""
        return train[passage_id_col].astype(str).isin(ids)

    return {
        "fit": train[_mask(fit_ids)].reset_index(drop=True),
        "dev": train[_mask(dev_ids)].reset_index(drop=True),
        "holdout": train[_mask(holdout_ids)].reset_index(drop=True),
        "fit_passage_ids": sorted(fit_ids),
        "dev_passage_ids": sorted(dev_ids),
        "holdout_passage_ids": sorted(holdout_ids),
    }


def _references_column(
    train_part: pd.DataFrame,
    answer_col: str,
) -> list[list[str]]:
    """Список эталонных ответов для каждой строки."""
    return [parse_references(x) for x in train_part[answer_col]]


def evaluate_pipeline(
    pipeline: RAGPipeline,
    df: pd.DataFrame,
    schema: dict[str, str],
    top_k_retrieval: int = config.RETRIEVAL_EVAL_K,
) -> dict[str, Any]:
    """Token F1 и метрики поиска на части train."""
    questions = df[schema["question"]].astype(str).tolist()
    gold_pids = df[schema["gold_passage"]].astype(str).tolist()
    refs = _references_column(df, schema["answer"])

    hits = pipeline.retrieve(questions, k=top_k_retrieval)
    ranked_ids = [[h.passage_id for h in row] for row in hits]
    retrieval = aggregate_retrieval(ranked_ids, gold_pids)

    preds = [a.text for a in pipeline.answer_batch(questions, hits)]
    f1 = mean_token_f1(preds, refs)

    oracle_hits: list[list[Hit]] = []
    passage_lookup = pipeline.passage_lookup
    for _, pid in zip(questions, gold_pids, strict=True):
        text = passage_lookup.get(pid, "")
        oracle_hits.append([Hit(passage_id=pid, text=text, score=1.0, rank=1)])
    oracle_preds = [
        a.text for a in pipeline.answer_batch(questions, oracle_hits)
    ]
    oracle_f1 = mean_token_f1(oracle_preds, refs)

    return {
        "token_f1": f1,
        "oracle_token_f1": oracle_f1,
        "retrieval": retrieval,
        "predictions": preds,
        "hits": hits,
    }


def subsample_df(df: pd.DataFrame, n: int, seed: int) -> pd.DataFrame:
    """Случайная подвыборка строк."""
    if len(df) <= n:
        return df
    return df.sample(n=n, random_state=seed).reset_index(drop=True)


def run_experiment_grid(
    base_pipeline_factory: Callable[[PipelineConfig], RAGPipeline],
    configs: list[PipelineConfig],
    dev_df: pd.DataFrame,
    schema: dict[str, str],
) -> list[dict[str, Any]]:
    """Запуск списка конфигураций на dev."""
    rows: list[dict[str, Any]] = []
    for cfg in configs:
        t0 = time.perf_counter()
        pipe = base_pipeline_factory(cfg)
        pipe.fit()
        metrics = evaluate_pipeline(pipe, dev_df, schema)
        elapsed = time.perf_counter() - t0
        rows.append(
            {
                "config": cfg.label(),
                "pipeline_config": asdict(cfg),
                "token_f1": metrics["token_f1"],
                "oracle_token_f1": metrics["oracle_token_f1"],
                "retrieval": metrics["retrieval"],
                "seconds": elapsed,
            }
        )
    return rows


def pick_best_config(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Выбор по token F1; при равенстве — быстрее."""
    if not rows:
        raise ValueError("Нет результатов экспериментов")
    rows_sorted = sorted(
        rows,
        key=lambda r: (-r["token_f1"], r["seconds"]),
    )
    best = rows_sorted[0]
    if len(rows_sorted) > 1:
        second = rows_sorted[1]
        gap = abs(best["token_f1"] - second["token_f1"])
        if gap < config.F1_TIE_THRESHOLD:
            if second["seconds"] < best["seconds"]:
                best = second
    return best


def error_analysis(
    df: pd.DataFrame,
    schema: dict[str, str],
    predictions: list[str],
    hits_batch: list[list[Any]],
    max_examples: int = 8,
) -> dict[str, Any]:
    """Разделение ошибок поиска и извлечения."""
    retrieval_errors = []
    extraction_errors = []
    lucky_wrong_passage = []

    for i, (_, row) in enumerate(df.iterrows()):
        refs = parse_references(row[schema["answer"]])
        pred = predictions[i]
        gold_pid = str(row[schema["gold_passage"]])
        f1 = token_f1(pred, refs)
        hits: list[Hit] = hits_batch[i]
        top_pids = [h.passage_id for h in hits[: config.DEFAULT_TOP_K]]
        found = gold_pid in top_pids

        item = {
            "question": row[schema["question"]],
            "gold_passage_id": gold_pid,
            "top_passage_id": hits[0].passage_id if hits else "",
            "prediction": pred,
            "references": refs,
            "token_f1": f1,
        }
        if not found:
            retrieval_errors.append(item)
            if f1 >= 0.99:
                lucky_wrong_passage.append(item)
        elif f1 < 0.99:
            extraction_errors.append(item)

    def _sample(lst: list[dict]) -> list[dict]:
        """Случайная подвыборка строк с фиксированным seed."""
        return lst[:max_examples]

    n = len(df)
    return {
        "counts": {
            "retrieval_error": len(retrieval_errors),
            "extraction_error": len(extraction_errors),
            "lucky_wrong_passage": len(lucky_wrong_passage),
            "total": n,
        },
        "fractions": {
            "retrieval_error": len(retrieval_errors) / max(n, 1),
            "extraction_error": len(extraction_errors) / max(n, 1),
        },
        "examples": {
            "retrieval": _sample(retrieval_errors),
            "extraction": _sample(extraction_errors),
            "lucky": _sample(lucky_wrong_passage),
        },
    }


def save_json(path, obj: Any) -> None:
    """Сохраняет объект в JSON (только для CLI)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=2)
