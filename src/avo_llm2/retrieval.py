"""Поиск релевантных абзацев в passages.csv."""

from __future__ import annotations

import math
import re
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from avo_llm2 import config
from avo_llm2.metrics import normalize


@dataclass
class Hit:
    """Один результат поиска."""

    passage_id: str
    text: str
    score: float
    rank: int


class BaseRetriever(ABC):
    """Общий интерфейс поиска."""

    @abstractmethod
    def fit(self, corpus: pd.DataFrame, text_col: str, id_col: str) -> None:
        """Обучает поисковый индекс на корпусе (абстрактный метод)."""
        ...

    @abstractmethod
    def search(self, questions: Sequence[str], k: int) -> list[list[Hit]]:
        """Возвращает top-k результатов поиска."""
        ...


class TfidfRetriever(BaseRetriever):
    """TF-IDF по униграммам и биграммам."""

    def __init__(self) -> None:
        """Создаёт объект с пустым состоянием."""
        self._vectorizer: TfidfVectorizer | None = None
        self._matrix = None
        self._ids: list[str] = []
        self._texts: list[str] = []

    def fit(self, corpus: pd.DataFrame, text_col: str, id_col: str) -> None:
        """Обучает компонент на данных."""
        self._ids = [str(x) for x in corpus[id_col]]
        self._texts = [str(x) for x in corpus[text_col]]
        normed = [normalize(t) for t in self._texts]
        self._vectorizer = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=1,
            token_pattern=r"(?u)\b\w+\b",
        )
        self._matrix = self._vectorizer.fit_transform(normed)

    def search(self, questions: Sequence[str], k: int) -> list[list[Hit]]:
        """Возвращает top-k результатов поиска."""
        assert self._vectorizer is not None and self._matrix is not None
        q_norm = [normalize(q) for q in questions]
        q_mat = self._vectorizer.transform(q_norm)
        sims = cosine_similarity(q_mat, self._matrix)
        out: list[list[Hit]] = []
        for row_idx, sim_row in enumerate(sims):
            order = np.argsort(-sim_row)
            hits: list[Hit] = []
            for rank, col in enumerate(order[:k], start=1):
                hits.append(
                    Hit(
                        passage_id=self._ids[col],
                        text=self._texts[col],
                        score=float(sim_row[col]),
                        rank=rank,
                    )
                )
            out.append(hits)
        return out


class BM25Retriever(BaseRetriever):
    """BM25 на токенах после нормализации."""

    def __init__(self, k1: float = 1.2, b: float = 0.75) -> None:
        """Создаёт объект с пустым состоянием."""
        self.k1 = k1
        self.b = b
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._doc_tokens: list[list[str]] = []
        self._doc_len: np.ndarray | None = None
        self._avgdl = 0.0
        self._idf: dict[str, float] = {}
        self._tf: list[dict[str, int]] = []

    def fit(self, corpus: pd.DataFrame, text_col: str, id_col: str) -> None:
        """Обучает компонент на данных."""
        self._ids = [str(x) for x in corpus[id_col]]
        self._texts = [str(x) for x in corpus[text_col]]
        self._doc_tokens = [
            normalize(t).split() for t in self._texts
        ]
        self._doc_len = np.array([len(t) for t in self._doc_tokens])
        if len(self._doc_len):
            self._avgdl = float(self._doc_len.mean())
        else:
            self._avgdl = 0.0
        df: dict[str, int] = {}
        self._tf = []
        for tokens in self._doc_tokens:
            tf: dict[str, int] = {}
            for tok in tokens:
                tf[tok] = tf.get(tok, 0) + 1
            self._tf.append(tf)
            for tok in set(tokens):
                df[tok] = df.get(tok, 0) + 1
        n_docs = len(self._doc_tokens)
        self._idf = {
            t: math.log(1 + (n_docs - f + 0.5) / (f + 0.5))
            for t, f in df.items()
        }

    def _score_doc(self, query_tokens: list[str], doc_i: int) -> float:
        """Оценивает документ по формуле BM25."""
        assert self._doc_len is not None
        score = 0.0
        tf_d = self._tf[doc_i]
        dl = float(self._doc_len[doc_i])
        for tok in query_tokens:
            if tok not in tf_d:
                continue
            idf = self._idf.get(tok, 0.0)
            freq = tf_d[tok]
            denom = freq + self.k1 * (
                1 - self.b + self.b * dl / (self._avgdl + 1e-9)
            )
            score += idf * freq * (self.k1 + 1) / denom
        return score

    def search(self, questions: Sequence[str], k: int) -> list[list[Hit]]:
        """Возвращает top-k результатов поиска."""
        out: list[list[Hit]] = []
        for q in questions:
            q_tokens = normalize(q).split()
            scores = [
                self._score_doc(q_tokens, i) for i in range(len(self._ids))
            ]
            order = np.argsort(-np.array(scores))
            hits: list[Hit] = []
            for rank, col in enumerate(order[:k], start=1):
                hits.append(
                    Hit(
                        passage_id=self._ids[col],
                        text=self._texts[col],
                        score=float(scores[col]),
                        rank=rank,
                    )
                )
            out.append(hits)
        return out


class E5Retriever(BaseRetriever):
    """Плотный поиск intfloat/multilingual-e5-small."""

    def __init__(self) -> None:
        """Создаёт объект с пустым состоянием."""
        self._model = None
        self._ids: list[str] = []
        self._texts: list[str] = []
        self._emb: np.ndarray | None = None

    def fit(self, corpus: pd.DataFrame, text_col: str, id_col: str) -> None:
        """Обучает компонент на данных."""
        from sentence_transformers import SentenceTransformer

        self._ids = [str(x) for x in corpus[id_col]]
        self._texts = [str(x) for x in corpus[text_col]]
        self._model = SentenceTransformer(
            config.E5_MODEL,
            revision=config.E5_REVISION,
        )
        prefixed = [f"passage: {t}" for t in self._texts]
        self._emb = self._model.encode(
            prefixed,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

    def search(self, questions: Sequence[str], k: int) -> list[list[Hit]]:
        """Возвращает top-k результатов поиска."""
        assert self._model is not None and self._emb is not None
        q_pref = [f"query: {q}" for q in questions]
        q_emb = self._model.encode(
            q_pref,
            batch_size=32,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        sims = np.matmul(q_emb, self._emb.T)
        out: list[list[Hit]] = []
        for sim_row in sims:
            order = np.argsort(-sim_row)
            hits: list[Hit] = []
            for rank, col in enumerate(order[:k], start=1):
                hits.append(
                    Hit(
                        passage_id=self._ids[col],
                        text=self._texts[col],
                        score=float(sim_row[col]),
                        rank=rank,
                    )
                )
            out.append(hits)
        return out


def reciprocal_rank_fusion(
    rankings: list[list[Hit]],
    k_const: int = config.RRF_K,
) -> list[Hit]:
    """Объединение нескольких ранжирований RRF."""
    scores: dict[str, float] = {}
    texts: dict[str, str] = {}
    for ranking in rankings:
        for hit in ranking:
            texts[hit.passage_id] = hit.text
            scores[hit.passage_id] = scores.get(hit.passage_id, 0.0) + (
                1.0 / (k_const + hit.rank)
            )
    ordered = sorted(scores.items(), key=lambda x: (-x[1], x[0]))
    fused: list[Hit] = []
    for rank, (pid, sc) in enumerate(ordered, start=1):
        fused.append(
            Hit(
                passage_id=pid,
                text=texts[pid],
                score=sc,
                rank=rank,
            )
        )
    return fused


class HybridRetriever(BaseRetriever):
    """Гибрид BM25 и эмбеддингов через RRF."""

    def __init__(
        self,
        bm25_k1: float = 1.2,
        e5: E5Retriever | None = None,
        bm25: BM25Retriever | None = None,
    ) -> None:
        """Создаёт гибридный retriever BM25 и e5."""
        self.bm25 = bm25 or BM25Retriever(k1=bm25_k1)
        self.e5 = e5 or E5Retriever()

    def fit(self, corpus: pd.DataFrame, text_col: str, id_col: str) -> None:
        """Обучает компонент на данных."""
        self.bm25.fit(corpus, text_col, id_col)
        self.e5.fit(corpus, text_col, id_col)

    def search(self, questions: Sequence[str], k: int) -> list[list[Hit]]:
        """Возвращает top-k результатов поиска."""
        bm_hits = self.bm25.search(questions, k=max(k, 10))
        e5_hits = self.e5.search(questions, k=max(k, 10))
        out: list[list[Hit]] = []
        for b_row, e_row in zip(bm_hits, e5_hits, strict=True):
            fused = reciprocal_rank_fusion([b_row, e_row])[:k]
            out.append(fused)
        return out


def build_retriever(name: str, bm25_k1: float = 1.2) -> BaseRetriever:
    """Фабрика retriever по коду."""
    key = name.lower()
    if key in ("tfidf", "r1"):
        return TfidfRetriever()
    if key in ("bm25", "r2"):
        return BM25Retriever(k1=bm25_k1)
    if key in ("e5", "r3"):
        return E5Retriever()
    if key in ("hybrid", "r4"):
        return HybridRetriever(bm25_k1=bm25_k1)
    raise ValueError(f"Неизвестный retriever: {name}")


SENT_SPLIT = re.compile(r"(?<=[.!?…])\s+")


def best_sentence_baseline(question: str, passage: str) -> str:
    """E0: предложение с максимальной TF-IDF близостью к вопросу."""
    parts = SENT_SPLIT.split(passage.strip())
    parts = [p.strip() for p in parts if p.strip()]
    if not parts:
        return ""
    if len(parts) == 1:
        return parts[0]
    vec = TfidfVectorizer(token_pattern=r"(?u)\b\w+\b")
    corpus = [normalize(question)] + [normalize(p) for p in parts]
    mat = vec.fit_transform(corpus)
    sims = cosine_similarity(mat[0:1], mat[1:]).ravel()
    best_i = int(np.argmax(sims))
    return parts[best_i]
