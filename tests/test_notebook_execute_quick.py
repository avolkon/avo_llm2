"""Быстрый прогон логики ноутбука на синтетике через src."""

from __future__ import annotations

from dataclasses import asdict

from avo_llm2.config import PipelineConfig
from avo_llm2.evaluation import evaluate_pipeline, make_splits, pick_best_config
from avo_llm2.pipeline import RAGPipeline


def _run_dev_cfg(bundle, schema, dev_df, cfg, llm_example=None):
    pipe = RAGPipeline(
        bundle["passages"],
        schema,
        cfg,
        llm_example=llm_example,
        skip_e5=True,
        skip_llm=True,
        skip_extractive=True,
    )
    pipe.fit()
    return evaluate_pipeline(pipe, dev_df, schema)


def test_notebook_tuning_flow_on_synthetic(kaggle_data_bundle):
    """Сравнение retriever и выбор лучшего на dev (упрощённо, без GPU)."""
    bundle = kaggle_data_bundle
    schema = bundle["schema"]
    splits = make_splits(bundle["train"], schema["gold_passage"])
    dev_df = splits["dev"]
    rows = []
    for retr in ("tfidf", "bm25"):
        cfg = PipelineConfig(
            retriever=retr,
            extractor="baseline",
            top_k=3,
            name=f"{retr}_k3_baseline",
        )
        m = _run_dev_cfg(bundle, schema, dev_df, cfg)
        rows.append(
            {
                "config": cfg.label(),
                "token_f1": m["token_f1"],
                "seconds": 0.0,
                "pipeline_config": asdict(cfg),
            }
        )
    best = pick_best_config(rows)
    assert best["token_f1"] >= 0.0