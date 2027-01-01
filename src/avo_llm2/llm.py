"""Генерация короткого ответа локальной LLM."""

from __future__ import annotations

import re
from typing import Sequence

import torch

from avo_llm2 import config
from avo_llm2.extraction import Answer
from avo_llm2.retrieval import Hit

PROMPTS = {
    "short_ru": (
        "По абзацу ниже ответь на вопрос одним коротким фрагментом "
        "текста на русском языке, без пояснений.\n"
        "Вопрос: {question}\n"
        "Абзац: {context}\n"
        "Ответ:"
    ),
    "one_shot_ru": (
        "Ответь коротким фрагментом абзаца без пояснений.\n"
        "Пример:\nВопрос: {ex_q}\nАбзац: {ex_p}\nОтвет: {ex_a}\n"
        "Вопрос: {question}\nАбзац: {context}\nОтвет:"
    ),
}


def postprocess_llm_text(raw: str) -> str:
    """Первая строка без кавычек и служебных префиксов."""
    text = raw.strip().splitlines()[0] if raw.strip() else ""
    text = text.strip("\"'«»")
    text = re.sub(
        r"^(ответ|answer)\s*:\s*",
        "",
        text,
        flags=re.IGNORECASE,
    ).strip()
    return text


def align_answer_to_passage(answer: str, passage: str) -> str:
    """Подгонка ответа к подстроке абзаца, если возможно."""
    answer = answer.strip()
    if not answer:
        return answer
    low_p = passage.lower()
    low_a = answer.lower()
    idx = low_p.find(low_a)
    if idx >= 0:
        return passage[idx: idx + len(answer)]
    return answer


class LocalLLM:
    """Qwen2.5-1.5B-Instruct без ключей."""

    def __init__(self) -> None:
        """Создаёт объект с пустым состоянием."""
        self._tokenizer = None
        self._model = None
        self._device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def load(self) -> None:
        """Загружает модель в память."""
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if self._model is not None:
            return
        self._tokenizer = AutoTokenizer.from_pretrained(
            config.LLM_MODEL,
            revision=config.LLM_REVISION,
            trust_remote_code=True,
        )
        dtype = torch.float16 if self._device.type == "cuda" else torch.float32
        self._model = AutoModelForCausalLM.from_pretrained(
            config.LLM_MODEL,
            revision=config.LLM_REVISION,
            torch_dtype=dtype,
            trust_remote_code=True,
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

    def _generate_one(self, prompt: str) -> str:
        """Генерирует короткий ответ по промпту."""
        assert self._tokenizer is not None and self._model is not None
        inputs = self._tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=2048,
        ).to(self._device)
        with torch.no_grad():
            out = self._model.generate(
                **inputs,
                max_new_tokens=config.LLM_MAX_NEW_TOKENS,
                do_sample=False,
            )
        new_tokens = out[0, inputs["input_ids"].shape[1]:]
        return self._tokenizer.decode(new_tokens, skip_special_tokens=True)

    def generate_from_hits(
        self,
        questions: Sequence[str],
        hits_batch: list[list[Hit]],
        prompt_id: str = "short_ru",
        example: tuple[str, str, str] | None = None,
        align_to_passage: bool = True,
    ) -> list[Answer]:
        """Генерация ответа по первому найденному абзацу."""
        self.load()
        answers: list[Answer] = []
        for question, hits in zip(questions, hits_batch, strict=True):
            if not hits:
                answers.append(Answer(text="", passage_id="", score=None))
                continue
            context = hits[0].text
            if prompt_id == "one_shot_ru" and example:
                prompt = PROMPTS[prompt_id].format(
                    ex_q=example[0],
                    ex_p=example[1],
                    ex_a=example[2],
                    question=question,
                    context=context,
                )
            else:
                prompt = PROMPTS["short_ru"].format(
                    question=question,
                    context=context,
                )
            raw = self._generate_one(prompt)
            text = postprocess_llm_text(raw)
            if align_to_passage:
                text = align_answer_to_passage(text, context)
            answers.append(
                Answer(
                    text=text,
                    passage_id=hits[0].passage_id,
                    score=hits[0].score,
                )
            )
        return answers
