"""Командный интерфейс для воспроизведения результатов."""

from __future__ import annotations

import argparse
import time
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from avo_llm2 import config
from avo_llm2.config import PipelineConfig, RunConfig
from avo_llm2.data import load_data
from avo_llm2.eda import analyze_data
from avo_llm2.evaluation import (
    error_analysis,
    evaluate_pipeline,
    make_splits,
    pick_best_config,
    run_experiment_grid,
    save_json,
    set_seed,
    subsample_df,
)
from avo_llm2.pipeline import RAGPipeline
from avo_llm2.submission import validate_submission, write_submission


def build_experiment_configs(run: RunConfig) -> list[PipelineConfig]:
    """Сетка экспериментов по техдизайну §4.7."""
    configs: list[PipelineConfig] = [
        PipelineConfig(
            retriever="tfidf",
            extractor="baseline",
            name="baseline_r1_e0",
        ),
    ]
    retrievers = ["tfidf", "bm25"]
    if not run.skip_e5:
        retrievers.extend(["e5", "hybrid"])
    extractors = ["baseline"]
    if not run.skip_extractive:
        extractors.append("extractive")
    if not run.skip_llm:
        extractors.append("llm")

    for retr in retrievers:
        if retr == "tfidf":
            continue
        configs.append(
            PipelineConfig(
                retriever=retr,
                extractor="baseline",
                name=f"{retr}_e0",
            )
        )

    for extr in extractors:
        if extr == "baseline":
            continue
        configs.append(
            PipelineConfig(
                retriever="bm25",
                extractor=extr,
                top_k=3,
                name=f"bm25_{extr}_k3",
            )
        )
        if not run.quick:
            configs.append(
                PipelineConfig(
                    retriever="hybrid" if not run.skip_e5 else "bm25",
                    extractor=extr,
                    top_k=5,
                    name=f"best_retrieval_{extr}_k5",
                )
            )
    if not run.skip_llm and not run.quick:
        configs.append(
            PipelineConfig(
                retriever="hybrid" if not run.skip_e5 else "bm25",
                extractor="llm",
                top_k=3,
                llm_prompt_id="one_shot_ru",
                name="hybrid_llm_one_shot",
            )
        )
    return configs


def _pipeline_factory(
    data_bundle: dict,
    run: RunConfig,
) -> callable:
    passages = data_bundle["passages"]
    schema = data_bundle["schema"]
    fit_df = data_bundle["splits"]["fit"]
    q_col = schema["question"]
    p_col = schema["passage_text"]
    a_col = schema["answer"]
    g_col = schema["gold_passage"]
    example_row = fit_df.iloc[0]
    example = (
        str(example_row[q_col]),
        str(
            passages.set_index(schema["passage_id"]).loc[
                example_row[g_col],
                p_col,
            ]
        ),
        str(example_row[a_col]).split("|")[0],
    )

    def factory(cfg: PipelineConfig) -> RAGPipeline:
        return RAGPipeline(
            passages=passages,
            schema=schema,
            cfg=cfg,
            llm_example=example,
            skip_e5=run.skip_e5,
            skip_llm=run.skip_llm,
            skip_extractive=run.skip_extractive,
        )

    return factory


def run_full(run: RunConfig) -> dict:
    """Полный прогон разработки."""
    set_seed(config.SEED)
    t0 = time.perf_counter()
    allow_dl = not run.quick
    data = load_data(
        run.data_dir,
        allow_download=allow_dl,
        sha256_required=run.sha256_required,
    )
    schema = data["schema"]
    eda_report = analyze_data(
        data["passages"],
        data["train"],
        data["test"],
        schema,
    )
    splits = make_splits(data["train"], schema["gold_passage"])
    data["splits"] = splits

    dev_df = splits["dev"]
    subsample_n = run.dev_subsample or (
        config.DEV_SUBSAMPLE_N if not run.quick else None
    )
    if subsample_n and len(dev_df) > subsample_n:
        dev_eval = subsample_df(dev_df, subsample_n, config.SEED)
    else:
        dev_eval = dev_df

    baseline_cfg = PipelineConfig(
        retriever="tfidf",
        extractor="baseline",
        name="baseline",
    )
    factory = _pipeline_factory(data, run)
    baseline_pipe = factory(baseline_cfg)
    baseline_pipe.fit()
    baseline_metrics = evaluate_pipeline(
        baseline_pipe,
        dev_eval,
        schema,
    )

    grid = build_experiment_configs(run)
    experiment_rows = run_experiment_grid(
        factory,
        grid,
        dev_eval,
        schema,
    )
    best_row = pick_best_config(experiment_rows)
    best_cfg = PipelineConfig(**best_row["pipeline_config"])

    best_pipe = factory(best_cfg)
    best_pipe.fit()
    holdout_metrics = evaluate_pipeline(
        best_pipe,
        splits["holdout"],
        schema,
    )
    dev_best = evaluate_pipeline(best_pipe, dev_eval, schema)
    err = error_analysis(
        dev_eval.reset_index(drop=True),
        schema,
        dev_best["predictions"],
        dev_best["hits"],
    )

    test_questions = data["test"][schema["test_question"]].astype(str).tolist()
    test_preds = [a.text for a in best_pipe.predict(test_questions)]
    baseline_test = [
        a.text for a in baseline_pipe.predict(test_questions)
    ]

    artifacts = Path(run.artifacts_dir)
    artifacts.mkdir(parents=True, exist_ok=True)

    if run.write_submission:
        sub_path = artifacts / "submission.csv"
        base_path = artifacts / "submission_baseline.csv"
        write_submission(
            base_path,
            data["test"][schema["test_id"]],
            baseline_test,
        )
        write_submission(
            sub_path,
            data["test"][schema["test_id"]],
            test_preds,
        )
        for path in (sub_path, base_path):
            df_sub = pd.read_csv(path)
            errs = validate_submission(
                df_sub,
                data["test"][schema["test_id"]],
            )
            if errs:
                raise ValueError(f"Ошибка {path.name}: " + "; ".join(errs))

    result = {
        "data_source": data["source"],
        "sha256": data["sha256"],
        "schema": schema,
        "eda": eda_report,
        "split_sizes": {
            "fit": len(splits["fit"]),
            "dev": len(splits["dev"]),
            "holdout": len(splits["holdout"]),
        },
        "baseline_dev": {
            "token_f1": baseline_metrics["token_f1"],
            "retrieval": baseline_metrics["retrieval"],
        },
        "experiments": experiment_rows,
        "best": best_row,
        "best_config": asdict(best_cfg),
        "holdout": {
            "token_f1": holdout_metrics["token_f1"],
            "retrieval": holdout_metrics["retrieval"],
        },
        "error_analysis": err,
        "elapsed_seconds": time.perf_counter() - t0,
    }
    save_json(artifacts / "dev_results.json", result)
    return result


def main(argv: list[str] | None = None) -> None:
    """Точка входа CLI."""
    parser = argparse.ArgumentParser(description="avo_llm2 RAG CLI")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output", default="artifacts/dev_results.json")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--skip-llm", action="store_true")
    parser.add_argument("--skip-e5", action="store_true")
    parser.add_argument("--skip-extractive", action="store_true")
    parser.add_argument("--no-write-submission", action="store_true")
    args = parser.parse_args(argv)

    run = RunConfig(
        data_dir=Path(args.data_dir),
        artifacts_dir=Path(args.output).parent,
        quick=args.quick,
        skip_llm=args.skip_llm or args.quick,
        skip_e5=args.skip_e5 or args.quick,
        skip_extractive=args.skip_extractive or args.quick,
        write_submission=not args.no_write_submission,
    )
    run_full(run)


if __name__ == "__main__":
    main()
