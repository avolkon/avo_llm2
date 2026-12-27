"""Тесты загрузки, поиска и сабмита."""

from avo_llm2.config import PipelineConfig
from avo_llm2.data import load_data
from avo_llm2.evaluation import evaluate_pipeline, make_splits, set_seed
from avo_llm2.pipeline import RAGPipeline
from avo_llm2.submission import validate_submission, write_submission


def test_load_synthetic(synthetic_dir):
    bundle = load_data(synthetic_dir, allow_download=False)
    assert len(bundle["passages"]) == 6
    assert bundle["schema"]["passage_id"] == "passage_id"


def test_splits_no_overlap(synthetic_dir):
    data = load_data(synthetic_dir, allow_download=False)
    splits = make_splits(data["train"], data["schema"]["gold_passage"])
    fit_p = set(splits["fit_passage_ids"])
    dev_p = set(splits["dev_passage_ids"])
    assert fit_p.isdisjoint(dev_p)


def test_baseline_pipeline(synthetic_dir):
    set_seed(42)
    data = load_data(synthetic_dir, allow_download=False)
    cfg = PipelineConfig(retriever="tfidf", extractor="baseline", top_k=1)
    pipe = RAGPipeline(data["passages"], data["schema"], cfg, skip_e5=True)
    pipe.fit()
    dev = make_splits(data["train"], data["schema"]["gold_passage"])["dev"]
    metrics = evaluate_pipeline(pipe, dev, data["schema"])
    assert metrics["token_f1"] >= 0.0
    assert metrics["retrieval"]["recall@1"] >= 0.0


def test_submission_format(synthetic_dir, tmp_path):
    data = load_data(synthetic_dir, allow_download=False)
    path = tmp_path / "submission.csv"
    write_submission(
        path,
        data["test"][data["schema"]["test_id"]],
        ["Москва", "1799"],
    )
    df = __import__("pandas").read_csv(path)
    assert validate_submission(df, data["test"][data["schema"]["test_id"]]) == []
