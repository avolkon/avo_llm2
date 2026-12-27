#!/usr/bin/env python3
"""Сборка монолитного ноутбука notebooks/avo_llm2.ipynb из модулей src."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avo_llm2"
OUT = ROOT / "notebooks" / "avo_llm2.ipynb"

MODULES_IN_ORDER = [
    "config.py",
    "metrics.py",
    "data.py",
    "chunking.py",
    "retrieval.py",
    "extraction.py",
    "llm.py",
    "eda.py",
    "evaluation.py",
    "pipeline.py",
    "submission.py",
]

KAGGLE_DATA_DIRS = [
    "/kaggle/input/mephi-llm-rag-sberquad",
    "/kaggle/input/competitions/mephi-llm-rag-sberquad",
]


def _is_module_docstring(node: ast.stmt) -> bool:
    if not isinstance(node, ast.Expr):
        return False
    val = node.value
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        return True
    return isinstance(val, ast.Str)  # type: ignore[attr-defined]


def strip_avo_imports_and_module_docstring(source: str) -> str:
    """Удалить только модульный docstring и импорты avo_llm2 (по AST)."""
    lines = source.splitlines(keepends=True)
    try:
        tree = ast.parse(source)
    except SyntaxError:
        raise

    drop: set[int] = set()
    if tree.body and _is_module_docstring(tree.body[0]):
        node = tree.body[0]
        end = node.end_lineno or node.lineno
        drop.update(range(node.lineno, end + 1))

    for node in tree.body:
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "avo_llm2" or mod.startswith("avo_llm2."):
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))
        elif isinstance(node, ast.Import):
            if any(a.name.split(".")[0] == "avo_llm2" for a in node.names):
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))

    kept: list[str] = []
    for lineno, line in enumerate(lines, start=1):
        if lineno not in drop:
            kept.append(line)
    text = "".join(kept).strip()
    if text:
        text += "\n"
    return text


def count_defs(source: str) -> dict[str, int]:
    tree = ast.parse(source)
    classes = sum(1 for n in ast.walk(tree) if isinstance(n, ast.ClassDef))
    dataclasses = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            for dec in node.decorator_list:
                name = dec.id if isinstance(dec, ast.Name) else None
                if isinstance(dec, ast.Attribute):
                    name = dec.attr
                if name == "dataclass":
                    dataclasses += 1
    return {"classes": classes, "dataclasses": dataclasses}


def validate_stripped_modules() -> None:
    """Сверка: после вырезания импортов не теряются class/@dataclass."""
    for name in MODULES_IN_ORDER:
        raw = (SRC / name).read_text(encoding="utf-8")
        stripped = strip_avo_imports_and_module_docstring(raw)
        ast.parse(stripped)
        if count_defs(raw) != count_defs(stripped):
            raise RuntimeError(f"Потеряны определения при сборке модуля {name}")


def code_cell(title: str, source: str) -> dict:
    body = f"# @title {title}\n" + source
    return {
        "cell_type": "code",
        "metadata": {},
        "source": body.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def md_cell(text: str) -> dict:
    return {
        "cell_type": "markdown",
        "metadata": {},
        "source": [text if text.endswith("\n") else text + "\n"],
    }


def build() -> None:
    validate_stripped_modules()

    lib_blocks: list[str] = []
    for name in MODULES_IN_ORDER:
        raw = (SRC / name).read_text(encoding="utf-8")
        lib_blocks.append(strip_avo_imports_and_module_docstring(raw))

    config_source = (SRC / "config.py").read_text(encoding="utf-8")
    config_names = re.findall(r"^([A-Z][A-Z0-9_]*) =", config_source, re.M)
    library_code = "\n\n".join(lib_blocks)
    for name in config_names:
        library_code = library_code.replace(f"config.{name}", name)
    library_code = library_code.replace("config.DATA_SHA256", "DATA_SHA256")
    ast.parse(library_code)
    for i, line in enumerate(library_code.splitlines(), start=1):
        if "avo_llm2" in line and (
            line.strip().startswith("from ") or " import " in line
        ):
            raise RuntimeError(
                f"В библиотеке ноутбука остался импорт avo_llm2, строка {i}: "
                f"{line.strip()}"
            )

    cells: list[dict] = []

    cells.append(
        md_cell(
            "# RAG для SberQuAD\n\n"
            "Ноутбук воспроизводит пайплайн: поиск абзаца в "
            "`passages.csv` и короткий ответ на вопрос из `test.csv`."
        )
    )

    cells.append(
        code_cell(
            "§1.0: установка зависимостей",
            "%pip install -q pandas numpy scipy scikit-learn matplotlib torch "
            "transformers accelerate sentence-transformers sentencepiece kaggle\n",
        )
    )

    cells.append(
        code_cell(
            "§1.1: импорты и seed",
            "import hashlib\nimport json\nimport math\nimport os\nimport random\n"
            "import re\nimport string\nimport subprocess\nimport time\nimport zipfile\n"
            "from abc import ABC, abstractmethod\nfrom collections import Counter\n"
            "from dataclasses import asdict, dataclass, field\n"
            "from pathlib import Path\nfrom typing import Any, Callable, Iterable, Sequence\n\n"
            "import matplotlib.pyplot as plt\nimport numpy as np\nimport pandas as pd\n"
            "import torch\nfrom sklearn.feature_extraction.text import TfidfVectorizer\n"
            "from sklearn.metrics.pairwise import cosine_similarity\n\n"
            "SEED = 42\nrandom.seed(SEED)\nnp.random.seed(SEED)\n"
            "torch.manual_seed(SEED)\nif torch.cuda.is_available():\n"
            "    torch.cuda.manual_seed_all(SEED)\n"
            "try:\n"
            "    if Path('/kaggle/working').is_dir():\n"
            "        hf_cache = Path('/kaggle/working/.cache/huggingface')\n"
            "        hf_cache.mkdir(parents=True, exist_ok=True)\n"
            "        os.environ.setdefault('HF_HOME', str(hf_cache))\n"
            "        os.environ.setdefault('TRANSFORMERS_CACHE', str(hf_cache))\n"
            "except OSError:\n"
            "    pass\n"
            "print('CUDA devices:', torch.cuda.device_count())\n",
        )
    )

    cells.append(
        code_cell(
            "§1.2: библиотека решения (без внешних импортов пакета)",
            library_code,
        )
    )

    cells.append(
        md_cell(
            "## §2. Загрузка данных\n"
            "Сначала ищем CSV в `/kaggle/input/`, иначе — запасной Kaggle API."
        )
    )

    cells.append(
        code_cell(
            "§2.1: пути и загрузка",
            "SHA256_REQUIRED = False\n"
            "LOCAL_DATA = Path.cwd() / 'data'\n"
            "if not LOCAL_DATA.is_dir():\n"
            "    alt = Path.cwd().parent / 'data'\n"
            "    if alt.is_dir():\n"
            "        LOCAL_DATA = alt\n"
            "try:\n"
            "    bundle = load_data(\n"
            "        LOCAL_DATA, allow_download=False, "
            "sha256_required=SHA256_REQUIRED\n"
            "    )\n"
            "except FileNotFoundError:\n"
            "    bundle = load_data(\n"
            "        LOCAL_DATA, allow_download=True, "
            "sha256_required=SHA256_REQUIRED\n"
            "    )\n"
            "schema = bundle['schema']\n"
            "print('Источник:', bundle['source'])\n"
            "print('Каталог данных:', bundle['data_dir'])\n"
            "display(pd.DataFrame(\n"
            "    [{'file': k, 'sha256': v} for k, v in bundle['sha256'].items()]\n"
            "))\n",
        )
    )

    cells.append(
        md_cell(
            "Проверили контрольные суммы и схему столбцов; дальше — EDA."
        )
    )

    cells.append(
        code_cell(
            "§3.1: EDA",
            "eda = analyze_data(\n"
            "    bundle['passages'], bundle['train'], bundle['test'], schema\n"
            ")\n"
            "print(json.dumps(eda['sizes'], ensure_ascii=False, indent=2))\n"
            "plt.figure(figsize=(6, 3))\n"
            "plt.hist(\n"
            "    bundle['passages'][schema['passage_text']].str.len(), bins=30\n"
            ")\n"
            "plt.title('Длина абзацев, символы')\n"
            "plt.show()\n",
        )
    )

    cells.append(
        md_cell(
            "Распределение длин и согласованность ответов с абзацами задают "
            "выбор top-k и способ извлечения."
        )
    )

    cells.append(
        code_cell(
            "§4.1: разбиение и метрика",
            "splits = make_splits(bundle['train'], schema['gold_passage'])\n"
            "print('fit/dev/holdout:', len(splits['fit']), len(splits['dev']), "
            "len(splits['holdout']))\n"
            "assert token_f1('Москва', ['москва']) == 1.0\n",
        )
    )

    cells.append(
        code_cell(
            "§5.1: baseline TF-IDF + предложение",
            "baseline_cfg = PipelineConfig(\n"
            "    retriever='tfidf', extractor='baseline', name='baseline'\n"
            ")\n"
            "baseline_pipe = RAGPipeline(bundle['passages'], schema, baseline_cfg)\n"
            "baseline_pipe.fit()\n"
            "dev_df = splits['dev']\n"
            "base_dev = evaluate_pipeline(baseline_pipe, dev_df, schema)\n"
            "print('Baseline token F1 dev:', round(base_dev['token_f1'], 4))\n",
        )
    )

    cells.append(
        code_cell(
            "§5.2: файл submission_baseline.csv",
            "WRITE_SUBMISSION = True\n"
            "WORK_DIR = Path.cwd()\n"
            "try:\n"
            "    kaggle_work = Path('/kaggle/working')\n"
            "    if kaggle_work.is_dir():\n"
            "        WORK_DIR = kaggle_work\n"
            "except OSError:\n"
            "    pass\n"
            "test_q = bundle['test'][schema['test_question']].astype(str).tolist()\n"
            "base_test = [a.text for a in baseline_pipe.predict(test_q)]\n"
            "if WRITE_SUBMISSION:\n"
            "    write_submission(\n"
            "        WORK_DIR / 'submission_baseline.csv',\n"
            "        bundle['test'][schema['test_id']],\n"
            "        base_test,\n"
            "    )\n",
        )
    )

    cells.append(
        md_cell(
            "## §6–8. Сравнение retrieval / extraction\n"
            "На Kaggle с GPU включаются BM25, e5, гибрид, DeBERTa и Qwen."
        )
    )

    cells.append(
        code_cell(
            "§6.1: сетка экспериментов",
            "RUN_QUICK = os.environ.get('AVO_NOTEBOOK_QUICK', '0') == '1'\n"
            "skip_llm = RUN_QUICK or not torch.cuda.is_available()\n"
            "skip_e5 = RUN_QUICK\n"
            "skip_ext = RUN_QUICK\n"
            "configs = [PipelineConfig(retriever='tfidf', extractor='baseline')]\n"
            "if not skip_e5:\n"
            "    configs += [\n"
            "        PipelineConfig(retriever='bm25', extractor='baseline'),\n"
            "        PipelineConfig(retriever='e5', extractor='baseline'),\n"
            "        PipelineConfig(retriever='hybrid', extractor='baseline'),\n"
            "    ]\n"
            "if not skip_ext:\n"
            "    configs.append(\n"
            "        PipelineConfig(retriever='bm25', extractor='extractive', top_k=3)\n"
            "    )\n"
            "if not skip_llm:\n"
            "    configs.append(\n"
            "        PipelineConfig(\n"
            "            retriever='hybrid', extractor='llm', top_k=3, "
            "llm_prompt_id='short_ru'\n"
            "        )\n"
            "    )\n"
            "fit_row = splits['fit'].iloc[0]\n"
            "ex = (\n"
            "    str(fit_row[schema['question']]),\n"
            "    str(bundle['passages'].set_index(schema['passage_id']).loc[\n"
            "        fit_row[schema['gold_passage']], schema['passage_text']\n"
            "    ]),\n"
            "    str(fit_row[schema['answer']]).split('|')[0],\n"
            ")\n"
            "rows = []\n"
            "for cfg in configs:\n"
            "    t0 = time.perf_counter()\n"
            "    pipe = RAGPipeline(\n"
            "        bundle['passages'], schema, cfg, llm_example=ex,\n"
            "        skip_e5=skip_e5, skip_llm=skip_llm, skip_extractive=skip_ext,\n"
            "    )\n"
            "    pipe.fit()\n"
            "    m = evaluate_pipeline(pipe, dev_df, schema)\n"
            "    rows.append(\n"
            "        {\n"
            "            'config': cfg.label(),\n"
            "            'token_f1': m['token_f1'],\n"
            "            'seconds': time.perf_counter() - t0,\n"
            "            'pipeline_config': asdict(cfg),\n"
            "        }\n"
            "    )\n"
            "exp_table = pd.DataFrame(rows).sort_values('token_f1', ascending=False)\n"
            "display(exp_table)\n"
            "best = pick_best_config(rows)\n"
            "best_cfg = PipelineConfig(**best['pipeline_config'])\n",
        )
    )

    cells.append(
        code_cell(
            "§9.1: holdout и анализ ошибок",
            "best_pipe = RAGPipeline(\n"
            "    bundle['passages'], schema, best_cfg, llm_example=ex,\n"
            "    skip_e5=skip_e5, skip_llm=skip_llm, skip_extractive=skip_ext,\n"
            ")\n"
            "best_pipe.fit()\n"
            "hold = evaluate_pipeline(best_pipe, splits['holdout'], schema)\n"
            "print('Holdout token F1:', round(hold['token_f1'], 4))\n"
            "dev_best = evaluate_pipeline(best_pipe, dev_df, schema)\n"
            "err = error_analysis(dev_df.reset_index(drop=True), schema, "
            "dev_best['predictions'], dev_best['hits'])\n"
            "print(json.dumps(err['counts'], ensure_ascii=False, indent=2))\n",
        )
    )

    cells.append(
        code_cell(
            "§10.1: submission.csv",
            "final_answers = [a.text for a in best_pipe.predict(test_q)]\n"
            "if WRITE_SUBMISSION:\n"
            "    out = WORK_DIR / 'submission.csv'\n"
            "    write_submission(out, bundle['test'][schema['test_id']], "
            "final_answers)\n"
            "    sub = pd.read_csv(out)\n"
            "    assert validate_submission(sub, bundle['test'][schema['test_id']]) == []\n"
            "    display(sub.head())\n",
        )
    )

    cells.append(
        md_cell(
            "## §11. Скриншот лидерборда\n\n"
            "После отправки `submission.csv` на Kaggle вставьте изображение "
            "лидерборда в ячейку ниже (вложение в ноутбук)."
        )
    )

    cells.append(
        md_cell(
            "*(Место для скриншота лидерборда после сабмита — В5.)*"
        )
    )

    nb = {
        "cells": cells,
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    print("Wrote", OUT, "cells:", len(cells))


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print("build failed:", exc, file=sys.stderr)
        raise