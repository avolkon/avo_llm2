Page image: https://www.kaggle.com/open-graph/images/Competitions/165436

MEPhI: LLM: RAG: SberQuAD | Kaggle

# MEPhI: LLM: RAG: SberQuAD

Retrieve a Wikipedia passage and extract a short Russian answer. SberQuAD slice, MEPhI LLM course homework.

# Data

Homework-sized slice of SberQuAD (`kuznetsoffandrey/sberquad`). Unique Wikipedia paragraphs are the retrieval corpus.

Train and test questions come from disjoint passages (no passage leak). The corpus still contains both.

## Files

| file | columns |
| --- | --- |
| passages.csv | 5000 |
| train.csv | 1500 |
| test.csv | 600 |
| sample_submission.csv | 600 |

`id` / `passage_id` are hashes. Test has no passage id and no gold answer.

License: original SberQuAD terms; this slice is for the course only (CC BY-NC 4.0 packaging).

Hidden `solution.csv` is only for scoring.

## Files

## Size

7.42 MB

## Type

csv, py

## License

Unset

### kaggle_metric.py(2.94 kB)

get_app

To see this data you need to agree to the competition rules. Please sign in or register to accept the rules.

## Data Explorer

7.42 MB

- code

kaggle_metric.py
- calendar_view_week

passages.csv
- calendar_view_week

sample_submission.csv
- calendar_view_week

test.csv
- calendar_view_week

train.csv

## Summary