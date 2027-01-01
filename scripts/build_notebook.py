#!/usr/bin/env python3
"""Сборка финального ноутбука notebooks/avo_llm2.ipynb из модулей src."""

from __future__ import annotations

import ast
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src" / "avo_llm2"
OUT = ROOT / "notebooks" / "avo_llm2.ipynb"
HANDOFF_NOTEBOOK = [
    Path("/cursor/stores/bot/handoff/avo-llm2_v9_final.ipynb"),
    Path(
        "/cursor/stores/store-31d09400-fe3e-4758-b573-7357d1fcae1e"
        "/handoff/avo-llm2_v9_final.ipynb"
    ),
    Path("/cursor/stores/bot/handoff/avo-llm2_v8_final.ipynb"),
]

MODULES_IN_ORDER = [
    "config.py",
    "metrics.py",
    "data.py",
    "chunking.py",
    "retrieval.py",
    "extraction.py",
    "llm.py",
    "eda.py",
    "pipeline.py",
    "evaluation.py",
    "submission.py",
]

LIBRARY_INTROS = {
    "config.py": (
        "### Конфигурация и метрика\n\n"
        "Константы моделей, разбиения и token F1 по правилам соревнования."
    ),
    "data.py": (
        "### Загрузка CSV\n\n"
        "Поиск данных в Kaggle input, запасная загрузка и проверка файлов."
    ),
    "chunking.py": (
        "### Разбиение абзацев\n\n"
        "Деление длинных текстов на перекрывающиеся фрагменты при необходимости."
    ),
    "retrieval.py": (
        "### Поиск абзацев\n\n"
        "TF-IDF, BM25, эмбеддинги e5 и гибрид с объединением рангов."
    ),
    "extraction.py": (
        "### Экстрактивный ответ\n\n"
        "Baseline по предложениям и нейросетевая модель span QA."
    ),
    "llm.py": (
        "### Генерация ответа LLM\n\n"
        "Локальная языковая модель для сравнения с экстракцией."
    ),
    "eda.py": (
        "### Разведочный анализ\n\n"
        "Длины текстов и согласованность ответов с абзацами."
    ),
    "evaluation.py": (
        "### Оценка и эксперименты\n\n"
        "Разбиение train, сетка вариантов и разбор ошибок."
    ),
    "pipeline.py": (
        "### Конвейер RAG\n\n"
        "Связка поиска, извлечения и опциональной генерации."
    ),
    "submission.py": (
        "### Формат ответа\n\n"
        "Проверка и запись submission под условия соревнования."
    ),
}

LIBRARY_TITLES = {
    "config.py": "§1.2: конфигурация и метрика token F1",
    "metrics.py": "§1.2: конфигурация и метрика token F1 (продолжение)",
    "data.py": "§1.3: загрузка и проверка данных",
    "chunking.py": "§1.4: разбиение абзацев",
    "retrieval.py": "§1.5: retriever TF-IDF, BM25, e5 и гибрид",
    "extraction.py": "§1.6: экстрактивное извлечение ответа",
    "llm.py": "§1.7: генерация ответа LLM",
    "eda.py": "§1.8: функции EDA",
    "pipeline.py": "§1.9: конвейер RAG",
    "evaluation.py": "§1.11: оценка, сетка и анализ ошибок",
    "submission.py": "§1.12: файл submission",
}


def _is_module_docstring(node: ast.stmt) -> bool:
    if not isinstance(node, ast.Expr):
        return False
    val = node.value
    if isinstance(val, ast.Constant) and isinstance(val.value, str):
        return True
    return isinstance(val, ast.Str)  # type: ignore[attr-defined]


_NOTEBOOK_DROP_FUNCS = frozenset({
    "save_json",
    "copy_metric_for_tests",
    "set_seed",
    "subsample_df",
    "run_experiment_grid",
    "_kaggle_credentials_present",
    "download_via_kaggle_api",
    "aggregate_chunk_scores",
})
_NOTEBOOK_DROP_CLASSES = frozenset({"RunConfig"})


def strip_for_notebook(source: str) -> str:
    """Убрать импорты, SEED и код, не нужный в ноутбуке."""
    lines = source.splitlines(keepends=True)
    tree = ast.parse(source)
    drop: set[int] = set()
    lazy_roots = ("transformers", "sentence_transformers", "torch")
    if tree.body and _is_module_docstring(tree.body[0]):
        node = tree.body[0]
        end = node.end_lineno or node.lineno
        drop.update(range(node.lineno, end + 1))

    for node in tree.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            end = node.end_lineno or node.lineno
            drop.update(range(node.lineno, end + 1))
        elif isinstance(node, ast.Assign):
            names = []
            for tgt in node.targets:
                if isinstance(tgt, ast.Name):
                    names.append(tgt.id)
            if "SEED" in names:
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))
        elif isinstance(node, ast.FunctionDef) and node.name in _NOTEBOOK_DROP_FUNCS:
            start = node.lineno
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
            end = node.end_lineno or node.lineno
            drop.update(range(start, end + 1))
        elif isinstance(node, ast.ClassDef) and node.name in _NOTEBOOK_DROP_CLASSES:
            start = node.lineno
            if node.decorator_list:
                start = min(d.lineno for d in node.decorator_list)
            end = node.end_lineno or node.lineno
            drop.update(range(start, end + 1))

    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "avo_llm2" or mod.startswith("avo_llm2."):
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))
            elif mod.split(".")[0] in lazy_roots and node.lineno not in drop:
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))
        elif isinstance(node, ast.Import):
            names = [alias.name.split(".")[0] for alias in node.names]
            if any(n in lazy_roots for n in names) and node.lineno not in drop:
                end = node.end_lineno or node.lineno
                drop.update(range(node.lineno, end + 1))

    kept: list[str] = []
    for lineno, line in enumerate(lines, start=1):
        if lineno not in drop:
            kept.append(line)
    text = "".join(kept).strip()
    if text:
        text += "\n"
    text = re.sub(r"(@dataclass)\n\n+", r"\1\n", text)
    text = re.sub(r"(@abstractmethod)\n\n+", r"\1\n", text)
    return text


def split_top_level_chunks(source: str, max_lines: int = 140) -> list[str]:
    """Делит модуль на фрагменты не длиннее max_lines по целым top-level узлам."""
    tree = ast.parse(source)
    lines = source.splitlines(keepends=True)
    segments: list[str] = []
    for node in tree.body:
        start = node.lineno - 1
        decs = getattr(node, "decorator_list", None) or []
        if decs:
            start = min(dec.lineno for dec in decs) - 1
        end = node.end_lineno or node.lineno
        segment = "".join(lines[start:end]).strip()
        if segment:
            segments.append(segment + "\n")

    chunks: list[str] = []
    bucket: list[str] = []
    bucket_lines = 0
    for seg in segments:
        seg_lines = len(seg.splitlines())
        if bucket and bucket_lines + seg_lines > max_lines:
            chunks.append("\n\n".join(bucket).strip() + "\n")
            bucket = []
            bucket_lines = 0
        bucket.append(seg)
        bucket_lines += seg_lines
    if bucket:
        chunks.append("\n\n".join(bucket).strip() + "\n")
    return chunks or [source]


def apply_config_names(library_code: str, config_source: str) -> str:
    """Заменить config.CONST на CONST из конфигурации."""
    config_names = re.findall(r"^([A-Z][A-Z0-9_]*) =", config_source, re.M)
    for name in config_names:
        library_code = library_code.replace(f"config.{name}", name)
    library_code = re.sub(r"\bconfig\.([A-Z][A-Z0-9_]*)\b", r"\1", library_code)
    return library_code


ATTACHMENT_LINK = re.compile(r"attachment:([^\s\)\]]+)")


def load_v8_markdown() -> dict[str, dict]:
    """Текст и вложения markdown-ячеек из эталона v9."""
    path = next((p for p in HANDOFF_NOTEBOOK if p.is_file()), None)
    if path is None:
        raise FileNotFoundError(
            "Не найден эталон avo-llm2_v9_final.ipynb в store"
        )
    nb = json.loads(path.read_text(encoding="utf-8"))
    keys = [
        "title",
        "s2_intro",
        "s2_out",
        "s3_out",
        "s4_out",
        "s5_baseline_out",
        "s5_sub_out",
        "s6_intro",
        "s6_out",
        "s9_out",
        "s10_out",
        "s11_intro",
        "s11_shot",
        "s12_out",
    ]
    indices = [0, 27, 29, 31, 33, 35, 37, 38, 40, 42, 44, 45, 46, 47]
    out: dict[str, dict] = {}
    for key, idx in zip(keys, indices):
        ref = nb["cells"][idx]
        out[key] = {
            "source": "".join(ref.get("source", [])),
            "attachments": dict(ref.get("attachments") or {}),
        }
    return out


def validate_md_attachments(cells: list[dict]) -> None:
    """Проверить, что каждая ссылка attachment:… имеет вложение в ячейке."""
    for index, cell in enumerate(cells):
        if cell.get("cell_type") != "markdown":
            continue
        src = cell.get("source", "")
        text = "".join(src) if isinstance(src, list) else src
        attachments = cell.get("attachments") or {}
        for match in ATTACHMENT_LINK.finditer(text):
            name = match.group(1)
            if name not in attachments:
                raise ValueError(
                    f"markdown-ячейка {index}: нет вложения {name!r} "
                    f"(ссылка {match.group(0)!r})"
                )


def code_cell(title: str, source: str) -> dict:
    body = f"# @title {title}\n" + source
    return {
        "cell_type": "code",
        "metadata": {},
        "source": body.splitlines(keepends=True),
        "outputs": [],
        "execution_count": None,
    }


def md_cell(text: str, attachments: dict | None = None) -> dict:
    if not text.endswith("\n"):
        text += "\n"
    cell: dict = {"cell_type": "markdown", "metadata": {}, "source": [text]}
    if attachments:
        cell["attachments"] = attachments
    return cell


def md_from_handoff(entry: dict) -> dict:
    """Markdown-ячейка из эталона (текст и вложения)."""
    return md_cell(entry["source"], entry.get("attachments") or None)


def imports_cell_source() -> str:
    return (
        "import hashlib\n"
        "import json\n"
        "import math\n"
        "import os\n"
        "import random\n"
        "import re\n"
        "import string\n"
        "import time\n"
        "import warnings\n"
        "from abc import ABC, abstractmethod\n"
        "from collections import Counter\n"
        "from dataclasses import asdict, dataclass\n"
        "from pathlib import Path\n"
        "from typing import Any, Iterable, Sequence\n\n"
        "from IPython.display import display\n\n"
        "os.environ.setdefault('HF_HUB_DISABLE_PROGRESS_BARS', '1')\n"
        "os.environ.setdefault('TQDM_DISABLE', '1')\n"
        "warnings.filterwarnings('ignore', category=FutureWarning)\n\n"
        "import matplotlib.pyplot as plt\n"
        "import numpy as np\n"
        "import pandas as pd\n"
        "import torch\n"
        "from sklearn.feature_extraction.text import TfidfVectorizer\n"
        "from sklearn.metrics.pairwise import cosine_similarity\n"
        "from sentence_transformers import SentenceTransformer\n"
        "from transformers import (\n"
        "    AutoModelForCausalLM,\n"
        "    AutoModelForQuestionAnswering,\n"
        "    AutoTokenizer,\n"
        ")\n"
        "from transformers.utils import logging as hf_logging\n\n"
        "hf_logging.set_verbosity_error()\n\n"
        "SEED = 42\n"
        "random.seed(SEED)\n"
        "np.random.seed(SEED)\n"
        "torch.manual_seed(SEED)\n"
        "if torch.cuda.is_available():\n"
        "    torch.cuda.manual_seed_all(SEED)\n"
        "try:\n"
        "    if Path('/kaggle/working').is_dir():\n"
        "        hf_cache = Path('/kaggle/working/.cache/huggingface')\n"
        "        hf_cache.mkdir(parents=True, exist_ok=True)\n"
        "        os.environ.setdefault('HF_HOME', str(hf_cache))\n"
        "        os.environ.setdefault(\n"
        "            'TRANSFORMERS_CACHE', str(hf_cache)\n"
        "        )\n"
        "except OSError:\n"
        "    pass\n"
        "print('CUDA devices:', torch.cuda.device_count())\n"
    )


def build_library_cells() -> list[dict]:
    config_raw = (SRC / "config.py").read_text(encoding="utf-8")
    cells: list[dict] = []
    cells.append(
        md_cell(
            "## §1. Вспомогательный код\n\n"
            "Функции метрик, данных, поиска и извлечения; "
            "вызываются в следующих разделах."
        )
    )
    part_counter: dict[str, int] = {}
    for mod_name in MODULES_IN_ORDER:
        raw = (SRC / mod_name).read_text(encoding="utf-8")
        stripped = strip_for_notebook(raw)
        if mod_name != "config.py":
            stripped = apply_config_names(stripped, config_raw)
        else:
            stripped = apply_config_names(stripped, config_raw)
        ast.parse(stripped)
        chunks = split_top_level_chunks(stripped, max_lines=85)
        if mod_name == "submission.py":
            chunks = [
                "# WRITE_SUBMISSION — флаг записи файлов ответа\n" + ch
                for ch in chunks
            ]
        intro_key = mod_name.replace(".py", "")
        intro = LIBRARY_INTROS.get(intro_key, "")
        if intro:
            cells.append(md_cell(intro))
        base_title = LIBRARY_TITLES.get(mod_name, f"§1: {mod_name}")
        for idx, chunk in enumerate(chunks):
            part_counter[mod_name] = idx + 1
            title = base_title if idx == 0 and len(chunks) == 1 else (
                f"{base_title} (часть {idx + 1})"
            )
            cells.append(code_cell(title, chunk))
    merged = "\n".join(
        "".join(c["source"]) for c in cells if c["cell_type"] == "code"
    )
    if "avo_llm2" in merged:
        for i, line in enumerate(merged.splitlines(), 1):
            if "avo_llm2" in line and (
                line.strip().startswith("from ") or " import " in line
            ):
                raise RuntimeError(f"Остался импорт avo_llm2, строка {i}")
    return cells


def build() -> None:
    md = load_v8_markdown()
    cells: list[dict] = []

    cells.append(md_from_handoff(md["title"]))
    cells.append(
        code_cell(
            "§1.0: установка зависимостей",
            "%pip install -q pandas numpy scipy scikit-learn matplotlib torch "
            "transformers accelerate sentence-transformers sentencepiece\n",
        )
    )
    cells.append(
        md_cell(
            "Установка зависимостей для Kaggle. "
            "Сообщение о перезапуске ядра после pip — ожидаемое."
        )
    )
    cells.append(code_cell("§1.1: импорты, seed и тихие логи", imports_cell_source()))
    cells.extend(build_library_cells())

    cells.append(md_from_handoff(md["s2_intro"]))
    cells.append(
        code_cell(
            "§2.1: загрузка и проверка CSV",
            "SHA256_REQUIRED = False\n"
            "_data_override = os.environ.get('AVO_DATA_DIR')\n"
            "bundle = load_data(\n"
            "    Path(_data_override) if _data_override else None,\n"
            "    sha256_required=SHA256_REQUIRED,\n"
            ")\n"
            "schema = bundle['schema']\n"
            "print('Источник:', bundle['source'])\n"
            "print('Каталог данных:', bundle['data_dir'])\n"
            "display(\n"
            "    pd.DataFrame(\n"
            "        [{'file': k, 'sha256': v} for k, v in bundle['sha256'].items()]\n"
            "    )\n"
            ")\n",
        )
    )
    cells.append(md_from_handoff(md["s2_out"]))

    cells.append(
        code_cell(
            "§3.1: EDA корпуса и разметки",
            "eda = analyze_data(\n"
            "    bundle['passages'], bundle['train'], bundle['test'], schema\n"
            ")\n"
            "pl = eda['passage_lengths']\n"
            "qt = eda['question_lengths_train']\n"
            "ans = eda['answer_lengths']\n"
            "print('Размеры:', json.dumps(eda['sizes'], ensure_ascii=False))\n"
            "print(\n"
            "    f\"Абзацы (симв.): mean={pl['chars_mean']:.1f} \"\n"
            "    f\"p50={pl['chars_p50']:.0f} p90={pl['chars_p90']:.0f}; \"\n"
            "    f\"слова: mean={pl['words_mean']:.1f}\"\n"
            ")\n"
            "print(\n"
            "    f\"Вопросы train (симв.): mean={qt['chars_mean']:.1f} \"\n"
            "    f\"p50={qt['chars_p50']:.0f} p90={qt['chars_p90']:.0f}; \"\n"
            "    f\"слова: mean={qt['words_mean']:.1f}\"\n"
            ")\n"
            "print(\n"
            "    f\"Ответы train (симв.): mean={ans['chars_mean']:.1f} \"\n"
            "    f\"p50={ans['chars_p50']:.0f}; слова: mean={ans['words_mean']:.1f}\"\n"
            ")\n"
            "print(\n"
            "    'Согласованность:',\n"
            "    json.dumps(\n"
            "        {\n"
            "            'answer_in_passage': eda['answer_in_passage'],\n"
            "            'questions_per_passage': eda['questions_per_passage'],\n"
            "            'missing_passage_ids': eda['train_passage_in_corpus'],\n"
            "        },\n"
            "        ensure_ascii=False,\n"
            "        indent=2,\n"
            "    ),\n"
            ")\n"
            "plt.figure(figsize=(6, 3))\n"
            "plt.hist(\n"
            "    bundle['passages'][schema['passage_text']].str.len(),\n"
            "    bins=30,\n"
            ")\n"
            "plt.title('Длина абзацев, символы')\n"
            "plt.show()\n",
        )
    )
    cells.append(md_from_handoff(md["s3_out"]))

    cells.append(
        code_cell(
            "§4.1: разбиение train и проверка метрики",
            "splits = make_splits(bundle['train'], schema['gold_passage'])\n"
            "print(\n"
            "    'fit/dev/holdout:',\n"
            "    len(splits['fit']),\n"
            "    len(splits['dev']),\n"
            "    len(splits['holdout']),\n"
            ")\n"
            "assert token_f1('Москва', ['москва']) == 1.0\n",
        )
    )
    cells.append(md_from_handoff(md["s4_out"]))

    cells.append(
        code_cell(
            "§5.1: baseline TF-IDF + предложение",
            "baseline_cfg = PipelineConfig(\n"
            "    retriever='tfidf',\n"
            "    extractor='baseline',\n"
            "    name='baseline',\n"
            ")\n"
            "baseline_pipe = RAGPipeline(\n"
            "    bundle['passages'], schema, baseline_cfg\n"
            ")\n"
            "baseline_pipe.fit()\n"
            "dev_df = splits['dev']\n"
            "base_dev = evaluate_pipeline(baseline_pipe, dev_df, schema)\n"
            "print('Baseline token F1 dev:', round(base_dev['token_f1'], 4))\n",
        )
    )
    cells.append(md_from_handoff(md["s5_baseline_out"]))

    cells.append(
        code_cell(
            "§5.2: submission_baseline.csv",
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
            "    )\n"
            "print('Записан baseline:', WORK_DIR / 'submission_baseline.csv')\n",
        )
    )
    cells.append(md_from_handoff(md["s5_sub_out"]))
    cells.append(md_from_handoff(md["s6_intro"]))

    cells.append(
        code_cell(
            "§6.1: сетка экспериментов на dev",
            "RUN_QUICK = os.environ.get('AVO_NOTEBOOK_QUICK', '0') == '1'\n"
            "skip_llm = RUN_QUICK or not torch.cuda.is_available()\n"
            "skip_e5 = RUN_QUICK\n"
            "skip_ext = RUN_QUICK\n"
            "configs = [\n"
            "    PipelineConfig(\n"
            "        retriever='tfidf',\n"
            "        extractor='baseline',\n"
            "        name='tfidf_full_k3_baseline',\n"
            "    ),\n"
            "]\n"
            "if not skip_e5:\n"
            "    configs += [\n"
            "        PipelineConfig(\n"
            "            retriever='bm25',\n"
            "            extractor='baseline',\n"
            "            name='bm25_full_k3_baseline',\n"
            "        ),\n"
            "        PipelineConfig(\n"
            "            retriever='e5',\n"
            "            extractor='baseline',\n"
            "            name='e5_full_k3_baseline',\n"
            "        ),\n"
            "        PipelineConfig(\n"
            "            retriever='hybrid',\n"
            "            extractor='baseline',\n"
            "            name='hybrid_full_k3_baseline',\n"
            "        ),\n"
            "        PipelineConfig(\n"
            "            retriever='bm25',\n"
            "            extractor='extractive',\n"
            "            top_k=3,\n"
            "            name='bm25_full_k3_extractive',\n"
            "        ),\n"
            "    ]\n"
            "if not skip_llm:\n"
            "    configs.append(\n"
            "        PipelineConfig(\n"
            "            retriever='hybrid',\n"
            "            extractor='llm',\n"
            "            top_k=3,\n"
            "            llm_prompt_id='short_ru',\n"
            "            name='hybrid_full_k3_llm_short_ru',\n"
            "        )\n"
            "    )\n"
            "fit_row = splits['fit'].iloc[0]\n"
            "ex = (\n"
            "    str(fit_row[schema['question']]),\n"
            "    str(\n"
            "        bundle['passages']\n"
            "        .set_index(schema['passage_id'])\n"
            "        .loc[fit_row[schema['gold_passage']], schema['passage_text']]\n"
            "    ),\n"
            "    str(fit_row[schema['answer']]).split('|')[0],\n"
            ")\n"
            "rows = []\n"
            "for cfg in configs:\n"
            "    t0 = time.perf_counter()\n"
            "    pipe = RAGPipeline(\n"
            "        bundle['passages'],\n"
            "        schema,\n"
            "        cfg,\n"
            "        llm_example=ex,\n"
            "        skip_e5=skip_e5,\n"
            "        skip_llm=skip_llm,\n"
            "        skip_extractive=skip_ext,\n"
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
            "best_cfg = PipelineConfig(**best['pipeline_config'])\n"
            "print(\n"
            "    'Выбран вариант:',\n"
            "    best_cfg.label(),\n"
            "    'dev F1=',\n"
            "    round(best['token_f1'], 4),\n"
            ")\n",
        )
    )
    cells.append(md_from_handoff(md["s6_out"]))

    cells.append(
        code_cell(
            "§9.1: holdout и анализ ошибок",
            "best_pipe = RAGPipeline(\n"
            "    bundle['passages'],\n"
            "    schema,\n"
            "    best_cfg,\n"
            "    llm_example=ex,\n"
            "    skip_e5=skip_e5,\n"
            "    skip_llm=skip_llm,\n"
            "    skip_extractive=skip_ext,\n"
            ")\n"
            "best_pipe.fit()\n"
            "hold = evaluate_pipeline(best_pipe, splits['holdout'], schema)\n"
            "print('Holdout token F1:', round(hold['token_f1'], 4))\n"
            "dev_best = evaluate_pipeline(best_pipe, dev_df, schema)\n"
            "err = error_analysis(\n"
            "    dev_df.reset_index(drop=True),\n"
            "    schema,\n"
            "    dev_best['predictions'],\n"
            "    dev_best['hits'],\n"
            ")\n"
            "print(json.dumps(err['counts'], ensure_ascii=False, indent=2))\n",
        )
    )
    cells.append(md_from_handoff(md["s9_out"]))

    cells.append(
        code_cell(
            "§10.1: submission.csv",
            "final_answers = [a.text for a in best_pipe.predict(test_q)]\n"
            "if WRITE_SUBMISSION:\n"
            "    out = WORK_DIR / 'submission.csv'\n"
            "    write_submission(\n"
            "        out,\n"
            "        bundle['test'][schema['test_id']],\n"
            "        final_answers,\n"
            "    )\n"
            "    sub = pd.read_csv(out)\n"
            "    bad = validate_submission(sub, bundle['test'][schema['test_id']])\n"
            "    assert bad == []\n"
            "    display(sub.head())\n"
            "print('Итоговый файл:', WORK_DIR / 'submission.csv')\n",
        )
    )
    cells.append(md_from_handoff(md["s10_out"]))
    cells.append(md_from_handoff(md["s11_intro"]))
    cells.append(md_from_handoff(md["s11_shot"]))
    cells.append(md_from_handoff(md["s12_out"]))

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

    validate_md_attachments(cells)

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
    code_cells = sum(1 for c in cells if c["cell_type"] == "code")
    print("Wrote", OUT, "cells:", len(cells), "code:", code_cells)


if __name__ == "__main__":
    try:
        build()
    except Exception as exc:
        print("build failed:", exc, file=sys.stderr)
        raise