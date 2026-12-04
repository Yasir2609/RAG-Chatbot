# Basic RAG evaluation

Run from the project root after building or updating the vector index:

```powershell
python scripts/evaluate.py
```

The starter benchmark is `qa_dataset.json`. Each item has a question, a short
reference answer, and the expected source filename(s). Edit or extend it with
questions that represent your own documents, including questions the documents
cannot answer.

The script writes a timestamped JSON report under `data/evaluations/runs/`.
Retrieval precision and recall are calculated over unique source filenames,
not individual chunks, so they are a useful first signal but a coarse measure.
For unanswerable examples, recall is omitted and precision is 1 only if no
source was retrieved. Faithfulness, relevance, and correctness are judged by
the configured chat model on a 1–5 scale; inspect the per-question reasons and
manually review important cases.

The run calls the configured chat provider for answer generation and judging.
