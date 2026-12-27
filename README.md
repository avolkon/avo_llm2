# avo_llm2 — RAG для ответов на вопросы SberQuAD

Учебный проект Яндекс Практикума «Домашнее задание №2. RAG для ответов на вопросы — SberQuAD»: по вопросу на русском языке система находит абзац в корпусе и извлекает из него короткий ответ. Соревнование — [MEPhI: LLM: RAG: SberQuAD](https://www.kaggle.com/competitions/mephi-llm-rag-sberquad).

## Состояние
Реализованы модули в `src/avo_llm2/`, тесты, CLI и автономный ноутбук `notebooks/avo_llm2.ipynb` (сборка: `python3 scripts/build_notebook.py`). На VM проверка идёт на синтетических CSV; прогон на данных Kaggle — после подключения датасета и GPU.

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