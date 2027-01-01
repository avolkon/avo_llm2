"""Единый RAG-конвейер."""

from __future__ import annotations

from typing import Sequence

import pandas as pd

from avo_llm2.chunking import split_passages
from avo_llm2.config import PipelineConfig
from avo_llm2.extraction import Answer, ExtractiveQA, baseline_extract
from avo_llm2.llm import LocalLLM
from avo_llm2.retrieval import BaseRetriever, Hit, build_retriever


class RAGPipeline:
    """Поиск абзаца и извлечение ответа."""

    def __init__(
        self,
        passages: pd.DataFrame,
        schema: dict[str, str],
        cfg: PipelineConfig,
        llm_example: tuple[str, str, str] | None = None,
        skip_e5: bool = False,
        skip_llm: bool = False,
        skip_extractive: bool = False,
    ) -> None:
        """Создаёт конвейер RAG с заданной конфигурацией."""
        self.passages = passages
        self.schema = schema
        self.cfg = cfg
        self.llm_example = llm_example
        self.skip_e5 = skip_e5
        self.skip_llm = skip_llm
        self.skip_extractive = skip_extractive

        self.passage_lookup = {
            str(row[schema["passage_id"]]): str(row[schema["passage_text"]])
            for _, row in passages.iterrows()
        }
        self._corpus = split_passages(
            passages,
            schema["passage_id"],
            schema["passage_text"],
            as_chunks=cfg.use_chunks,
        )
        self._retriever: BaseRetriever | None = None
        self._extractive = ExtractiveQA()
        self._llm = LocalLLM()

    def fit(self) -> None:
        """Построение индекса поиска."""
        name = self.cfg.retriever
        if self.skip_e5 and name in ("e5", "hybrid", "r3", "r4"):
            name = "bm25"
        self._retriever = build_retriever(name, bm25_k1=self.cfg.bm25_k1)
        id_col = "chunk_id" if self.cfg.use_chunks else "passage_id"
        self._retriever.fit(self._corpus, text_col="text", id_col=id_col)

    def retrieve(
        self,
        questions: Sequence[str],
        k: int | None = None,
    ) -> list[list[Hit]]:
        """Поиск top-k; для окон возвращаются passage_id родителя."""
        assert self._retriever is not None
        kk = k or self.cfg.top_k
        raw_hits = self._retriever.search(questions, k=kk)
        if not self.cfg.use_chunks:
            return raw_hits
        remapped: list[list[Hit]] = []
        chunk_to_passage = dict(
            zip(
                self._corpus["chunk_id"],
                self._corpus["passage_id"],
                strict=True,
            )
        )
        for row in raw_hits:
            agg: dict[str, Hit] = {}
            for hit in row:
                pid = chunk_to_passage.get(hit.passage_id, hit.passage_id)
                full_text = self.passage_lookup.get(pid, hit.text)
                prev = agg.get(pid)
                if prev is None or hit.score > prev.score:
                    agg[pid] = Hit(
                        passage_id=pid,
                        text=full_text,
                        score=hit.score,
                        rank=hit.rank,
                    )
            ordered = sorted(
                agg.values(),
                key=lambda h: (-h.score, h.passage_id),
            )
            for i, h in enumerate(ordered[:kk], start=1):
                h.rank = i
            remapped.append(ordered[:kk])
        return remapped

    def answer_batch(
        self,
        questions: Sequence[str],
        hits_batch: list[list[Hit]],
    ) -> list[Answer]:
        """Извлечение ответов для пакета вопросов."""
        extractor = self.cfg.extractor
        if extractor in ("baseline", "e0"):
            return baseline_extract(questions, hits_batch)
        if extractor in ("extractive", "e1"):
            if self.skip_extractive:
                return baseline_extract(questions, hits_batch)
            return self._extractive.extract_from_hits(
                questions,
                hits_batch,
                top_k=self.cfg.top_k,
            )
        if extractor in ("llm", "e2"):
            if self.skip_llm:
                return baseline_extract(questions, hits_batch)
            return self._llm.generate_from_hits(
                questions,
                hits_batch,
                prompt_id=self.cfg.llm_prompt_id,
                example=self.llm_example,
                align_to_passage=self.cfg.align_llm_to_passage,
            )
        return baseline_extract(questions, hits_batch)

    def predict(self, questions: Sequence[str]) -> list[Answer]:
        """Полный проход: поиск + извлечение с резервом baseline."""
        hits = self.retrieve(questions, k=self.cfg.top_k)
        answers = self.answer_batch(questions, hits)
        for i, ans in enumerate(answers):
            if not str(ans.text).strip():
                fallback = baseline_extract([questions[i]], [hits[i]])[0]
                answers[i] = Answer(
                    text=fallback.text,
                    passage_id=fallback.passage_id,
                    score=ans.score,
                )
        return answers

    def unload_models(self) -> None:
        """Освобождение VRAM."""
        self._extractive.unload()
        self._llm.unload()
