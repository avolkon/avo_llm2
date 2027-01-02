"""Извлечение короткого ответа из найденных абзацев."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from avo_llm2 import config
from avo_llm2.retrieval import Hit, best_sentence_baseline


@dataclass
class Answer:
    """Ответ системы."""

    text: str
    passage_id: str
    score: float | None = None


class ExtractiveQA:
    """Экстрактивная модель timpal0l/mdeberta-v3-base-squad2."""

    def __init__(self) -> None:
        """Создаёт объект с пустым состоянием."""
        self._tokenizer = None
        self._model = None
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def load(self) -> None:
        """Загружает модель в память."""
        from transformers import AutoModelForQuestionAnswering, AutoTokenizer

        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(
            config.EXTRACTIVE_MODEL,
            revision=config.EXTRACTIVE_REVISION,
        )
        self._model = AutoModelForQuestionAnswering.from_pretrained(
            config.EXTRACTIVE_MODEL,
            revision=config.EXTRACTIVE_REVISION,
        ).to(self._device)
        self._model.eval()

    def unload(self) -> None:
        """Выгружает модель из памяти."""
        if self._model is not None:
            del self._model
            self._model = None
        if self._tokenizer is not None:
            del self._tokenizer
            self._tokenizer = None
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def _answer_one(self, question: str, context: str) -> tuple[str, float]:
        """Извлекает span-ответ для одной пары вопрос-абзац."""
        assert self._tokenizer is not None and self._model is not None
        enc = self._tokenizer(
            question,
            context,
            truncation=True,
            max_length=512,
            return_offsets_mapping=True,
            return_tensors="pt",
        )
        offset = enc.pop("offset_mapping")[0].tolist()
        enc = {k: v.to(self._device) for k, v in enc.items()}
        with torch.no_grad():
            out = self._model(**enc)
        start = int(torch.argmax(out.start_logits, dim=1))
        end = int(torch.argmax(out.end_logits, dim=1))
        if end < start:
            end = start
        if not offset:
            return "", 0.0
        s_off = offset[start][0]
        e_off = offset[end][1]
        span = context[s_off:e_off].strip()
        conf = (
            float(out.start_logits[0, start] + out.end_logits[0, end])
        )
        return span, conf

    def extract_from_hits(
        self,
        questions: Sequence[str],
        hits_batch: list[list[Hit]],
        top_k: int,
        rank_decay: float = 0.85,
    ) -> list[Answer]:
        """Перебор top-k абзацев с учётом ранга."""
        self.load()
        answers: list[Answer] = []
        for question, hits in zip(questions, hits_batch, strict=True):
            best = Answer(text="", passage_id="", score=-1e9)
            for hit in hits[:top_k]:
                span, conf = self._answer_one(question, hit.text)
                rank_bonus = rank_decay ** (hit.rank - 1)
                total = conf * rank_bonus + hit.score * 0.01
                if total > (best.score or -1e9) and span:
                    best = Answer(
                        text=span,
                        passage_id=hit.passage_id,
                        score=total,
                    )
            if not best.text and hits:
                fallback = best_sentence_baseline(question, hits[0].text)
                best = Answer(
                    text=fallback,
                    passage_id=hits[0].passage_id,
                    score=best.score,
                )
            answers.append(best)
        return answers


def baseline_extract(
    questions: Sequence[str],
    hits_batch: list[list[Hit]],
) -> list[Answer]:
    """E0: лучшее предложение в первом найденном абзаце."""
    out: list[Answer] = []
    for question, hits in zip(questions, hits_batch, strict=True):
        if not hits:
            out.append(Answer(text="", passage_id="", score=0.0))
            continue
        span = best_sentence_baseline(question, hits[0].text)
        out.append(
            Answer(
                text=span,
                passage_id=hits[0].passage_id,
                score=hits[0].score,
            )
        )
    return out
