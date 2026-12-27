"""Единая конфигурация проекта."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# Основной источник данных итогового ноутбука.
KAGGLE_INPUT_DIR = Path("/kaggle/input")
KAGGLE_COMPETITION = "mephi-llm-rag-sberquad"

# === МЕСТО ПОД ТОКЕН KAGGLE (запасная загрузка через Kaggle API) ===
# Пока пусто: токен будет предоставлен позднее.
# Значение токена сюда не вписывать. Поместить токен в переменную
# окружения или в секреты Kaggle/Colab под именем из KAGGLE_TOKEN_NAME.
KAGGLE_TOKEN_SLOT = ""
KAGGLE_TOKEN_NAME = "KAGGLE_API_TOKEN"
# ====================================================================

SEED = 42

# Ревизии моделей (S7).
E5_MODEL = "intfloat/multilingual-e5-small"
E5_REVISION = "614241f622f53c4eeff9890bdc4f31cfecc418b3"
EXTRACTIVE_MODEL = "timpal0l/mdeberta-v3-base-squad2"
EXTRACTIVE_REVISION = "08d6e89c7a6557f967db2e1021f7f640483400ed"
LLM_MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
LLM_REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

# Контрольные суммы заполняются после первого получения реальных данных.
DATA_SHA256: dict[str, str] = {}

# Имена столбцов по умолчанию; уточняются при загрузке (В3).
PASSAGE_ID_COL = "passage_id"
PASSAGE_TEXT_COL = "text"
TRAIN_ID_COL = "id"
QUESTION_COL = "question"
ANSWER_COL = "answer"
TEST_ID_COL = "id"

SPLIT_FIT = 0.6
SPLIT_DEV = 0.2
SPLIT_HOLDOUT = 0.2

CHUNK_WORDS = 150
CHUNK_OVERLAP = 30

BM25_K1_CANDIDATES = (1.2, 1.5)
BM25_B = 0.75
RRF_K = 60

TOP_K_CANDIDATES = (1, 3, 5)
DEFAULT_TOP_K = 3
RETRIEVAL_EVAL_K = 10

LLM_MAX_NEW_TOKENS = 32
F1_TIE_THRESHOLD = 0.005

# Подвыборка dev для тяжёлых моделей [проектное решение].
DEV_SUBSAMPLE_N = 100


@dataclass
class PipelineConfig:
    """Параметры одного варианта RAG-конвейера."""

    retriever: str = "tfidf"
    extractor: str = "baseline"
    use_chunks: bool = False
    top_k: int = DEFAULT_TOP_K
    bm25_k1: float = 1.2
    llm_prompt_id: str = "short_ru"
    align_llm_to_passage: bool = True
    name: str = ""

    def label(self) -> str:
        """Человекочитаемое имя варианта."""
        if self.name:
            return self.name
        parts = [
            self.retriever,
            "chunks" if self.use_chunks else "full",
            f"k{self.top_k}",
            self.extractor,
        ]
        if self.extractor == "llm":
            parts.append(self.llm_prompt_id)
        return "_".join(parts)


@dataclass
class RunConfig:
    """Параметры полного прогона CLI."""

    data_dir: Path = Path("data")
    artifacts_dir: Path = Path("artifacts")
    quick: bool = False
    skip_llm: bool = False
    skip_e5: bool = False
    skip_extractive: bool = False
    write_submission: bool = True
    dev_subsample: int | None = None
    sha256_required: bool = False
    extra: dict[str, Any] = field(default_factory=dict)
