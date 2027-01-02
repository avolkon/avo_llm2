# avo_llm2 — RAG для ответов на вопросы SberQuAD

Учебный проект Яндекс Практикума «Домашнее задание №2. RAG для ответов на вопросы — SberQuAD»: по вопросу на русском языке система находит абзац в корпусе и извлекает из него короткий ответ. Соревнование — [MEPhI: LLM: RAG: SberQuAD](https://www.kaggle.com/competitions/mephi-llm-rag-sberquad).

## Состояние
Реализованы модули в `src/avo_llm2/`, тесты, CLI и автономный ноутбук `notebooks/avo_llm2.ipynb` (сборка: `python3 scripts/build_notebook.py`). Финальный прогон на Kaggle: [ноутбук avo-llm2](https://www.kaggle.com/code/avolkon/avo-llm2).

## Результаты (Kaggle v13, `bm25_k5_extractive`)
| Вариант | Token F1, dev |
|---|---|
| **Выбранный: BM25 + экстрактивная модель, top-k=5** | **0,7370** |
| Holdout выбранного варианта | 0,7251 |
| BM25 + экстрактивная модель, top-k=3 | 0,7231 |
| BM25 + экстрактивная модель, top-k=1 | 0,6884 |
| BM25 + LLM, `one_shot_ru` | 0,3920 |
| BM25 + LLM, `short_ru` | 0,3260 |
| Baseline BM25 (без экстрактивной модели) | 0,2304 |
| Baseline hybrid | 0,2278 |
| Baseline TF-IDF | 0,2196 |
| Baseline e5 | 0,2112 |

Оценки лидерборда **0,68140** (public) и **0,68748** (private) относятся к более ранней отправке с **top-k=3**; текущий `submission.csv` собран с **top-k=5**.

## Разработка
```bash
pip install -r requirements.txt
PYTHONPATH=src python3 -m pytest -q
PYTHONPATH=src python3 -m avo_llm2.cli --quick --data-dir data
python3 scripts/build_notebook.py
```

Полный CLI (BM25, e5, DeBERTa, Qwen) без флага `--quick` требует GPU и скачивания весов.

## Kaggle
1. Подключить данные соревнования к ноутбуку.
2. Включить GPU и интернет.
3. Запустить `notebooks/avo_llm2.ipynb` сверху вниз.
4. Файлы: `/kaggle/working/submission_baseline.csv`, `/kaggle/working/submission.csv`.
5. Запасная загрузка данных — Kaggle API, токен в `KAGGLE_API_TOKEN` (место в `config.py`, значение не в коде).

## Структура
| Путь | Содержание |
|---|---|
| `data/` | Локальные CSV (в Git не хранятся) |
| `src/avo_llm2/` | Модули RAG |
| `tests/` | pytest |
| `notebooks/avo_llm2.ipynb` | Итоговый ноутбук |
| `Разработка/` | ТЗ, техдизайн, плейбук |

## Документация
См. каталог `Разработка/` (ТЗ, критерии, техдизайн, открытые вопросы).