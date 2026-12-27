# tech-news-v2

Fetches Hacker News stories and picks the ones that match a reader's technical interests.

## Classifier versions

| Version | How it decides |
|---|---|
| v1 | One generic "technical computer science" prompt, with no knowledge of the reader |
| v2 | RAG: searches the reader's documents for every story title and adds the matching chunks to the prompt |
| v3 | Agentic RAG: the model calls the document search itself, then judges each story against the chunks it found |
| v4 | Generates a list of interests from the reader's documents once, then puts that list in the prompt (no search) |
| v5 | Uses the same list of interests as v4, but asks a decision model for the probability that each story matches, and picks those at or above a threshold |

## Evaluation runs

Each run classifies the same 341 labelled stories (331 unique, 10 appear twice), in 12 batches, and is stored in Langfuse.

- **TP**: relevant stories picked. **FP**: irrelevant stories picked. **FN**: relevant stories missed.
- **Precision**: the share of picked stories that are relevant.
- **Recall**: the share of relevant stories that were picked.
- **F1**: precision and recall combined into one number.

Precision and recall are the scores saved in Langfuse. TP, FP, FN and F1 are worked out from the saved outputs and labels.

### Results

Dataset: `hn-golden-v2` (87 relevant labels).

| Run (UTC) | Version | Settings | TP | FP | FN | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| 2026-12-26 17:00 | v1 | not recorded | 50 | 86 | 37 | 0.368 | 0.575 | 0.448 |
| 2026-12-26 17:03 | v2 | `gemini-3.1-flash-lite`, chunks 500/100, search limit 1 | 60 | 40 | 27 | 0.600 | 0.690 | 0.642 |
| 2026-12-26 17:13 | v3 | `gemini-3.1-flash-lite`, chunks 500/100, search limit 3 | 62 | 47 | 25 | 0.569 | 0.713 | 0.633 |
| 2026-12-26 17:18 | v4 | `gemini-3.1-flash-lite`, profile v1 | 54 | 24 | 33 | 0.692 | 0.621 | 0.655 |
| 2026-12-27 08:32 | v5 | `gemini-decision-2`, threshold 0.5, profile v1 | 51 | 17 | 36 | 0.750 | 0.586 | 0.658 |

- v1 doesn't save its settings with the run.
- v2 and v3 use `gemini-embedding-001` embeddings (3072 dimensions).

### Reading the results

- v2, v3, v4 and v5 all score clearly higher than v1.
- v2, v3, v4 and v5 are too close to rank by F1. v5 has the best precision and v3 has the best recall.

### Running an evaluation

```bash
uv run scripts/dataset_upload.py   # upload the labelled dataset to Langfuse (dataset files are not in this repo)
uv run scripts/run_eval.py v5      # v1, v2, v3, v4 or v5 (makes paid Gemini calls)
```
