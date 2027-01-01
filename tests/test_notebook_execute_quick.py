"""Быстрый прогон логики ноутбука (RUN_QUICK) на синтетике через src."""

from __future__ import annotations

import torch

from avo_llm2.config import PipelineConfig
from avo_llm2.data import load_data
from avo_llm2.evaluation import evaluate_pipeline, make_splits
from avo_llm2.pipeline import RAGPipeline


def test_quick_notebook_pipeline_on_synthetic(synthetic_dir):
    """Тот же сценарий, что §6.1 ноутбука при AVO_NOTEBOOK_QUICK=1."""
    bundle = load_data(synthetic_dir)
    schema = bundle["schema"]
    splits = make_splits(bundle["train"], schema["gold_passage"])
    dev_df = splits["dev"]

    skip_llm = not torch.cuda.is_available()
    cfg = PipelineConfig(
        retriever="tfidf",
        extractor="baseline",
        name="tfidf_full_k3_baseline",
    )
    pipe = RAGPipeline(
        bundle["passages"],
        schema,
        cfg,
        skip_e5=True,
        skip_llm=skip_llm,
        skip_extractive=True,
    )
    pipe.fit()
    metrics = evaluate_pipeline(pipe, dev_df, schema)
    assert metrics["token_f1"] >= 0.0