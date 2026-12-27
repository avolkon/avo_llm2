Page image: https://www.kaggle.com/open-graph/images/Competitions/165436

MEPhI: LLM: RAG: SberQuAD | Kaggle

# MEPhI: LLM: RAG: SberQuAD

Retrieve a Wikipedia passage and extract a short Russian answer. SberQuAD slice, MEPhI LLM course homework.

# MEPhI: LLM: RAG: SberQuAD

Homework for the MEPhI master’s LLM course. Answer Russian questions with a RAG pipeline: retrieve a passage, then extract a short span.

## Description

A slice of SberQuAD (Wikipedia paragraphs + crowd questions). `passages.csv` is the corpus. Train has question + answer (+ `passage_id`). Test has questions only — no gold passage.

## Goal

For every row in `test.csv` return a short answer string. Retrieve from `passages.csv`; do not assume you know the passage id.

## Evaluation

SQuAD-style token F1 (lowercase, punctuation stripped, whitespace tokens). Public ≈ 30% of test, private ≈ 70%. Course grade uses private plus the notebook.

Submit CSV: `id,answer`.

## Code requirement

Clean Kaggle Notebook: baseline + real submission, rerunnable. CSV-only without the notebook does not count.

## Timeline

Deadline: 31 December 2026, 23:59 UTC.

## Prizes

None. Course credit.

## Organization

Individual only. Restricted to the course email list. Five submissions per day, two final submissions.

Start

4 months ago

4 days to go

### Description

# MEPhI: LLM: RAG: SberQuAD

Homework for the MEPhI master’s LLM course. Answer Russian questions with a RAG pipeline: retrieve a passage, then extract a short span.

## Description

A slice of SberQuAD (Wikipedia paragraphs + crowd questions). `passages.csv` is the corpus. Train has question + answer (+ `passage_id`). Test has questions only — no gold passage.

## Goal

For every row in `test.csv` return a short answer string. Retrieve from `passages.csv`; do not assume you know the passage id.

SQuAD-style token F1 (lowercase, punctuation stripped, whitespace tokens). Public ≈ 30% of test, private ≈ 70%. Course grade uses private plus the notebook.

Submit CSV: `id,answer`.

Clean Kaggle Notebook: baseline + real submission, rerunnable. CSV-only without the notebook does not count.

None. Course credit.

## Organization

Individual only. Restricted to the course email list. Five submissions per day, two final submissions.

### Evaluation

# Evaluation

Metric: token F1 (SQuAD-style).

Normalize: lowercase, `ё`→`е`, strip punctuation, collapse spaces. Tokenize on whitespace. F1 of token bags. If gold has several aliases, take max F1.

`id,answer
a1b2c3d4e5f60789,Москва
`

- one row per `id` in `test.csv`;
- `answer` is a short string (a span from a retrieved passage).

Public ≈ 30% (`Usage=Public`), private ≈ 70%. Grade uses private.

Code: `kaggle_metric.py`, function `score`.

### Citation

Fedor Kurushin. MEPhI: LLM: RAG: SberQuAD. https://www.kaggle.com/competitions/mephi-llm-rag-sberquad, 2026. Kaggle.

## Competition Host

Fedor Kurushin

## Prizes & Awards

Kudos

Does not award Points or Medals

## Participation

47 Entrants

32 Participants

32 Teams

116 Submissions