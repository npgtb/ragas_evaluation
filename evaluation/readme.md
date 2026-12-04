# RAG Evaluation with RAGAS

Evaluation pipeline for a RAG system: fetches generated answers and retrieved contexts, scores them with RAGAS judge metrics, and computes retrieval metrics (Recall@K, MRR@K) against single-hop, multi-hop, unrelated and unanswerable datasets.

## Setup

```bash
pip install -r requirements.txt
```

- Datasets must live in `../datasets/<name>/` (dataset + selection JSON files).
- Provide the required config files `api.toml` and `datasets.toml` (structure below).

## Files

| File | Purpose |
|---|---|
| `eval.py` | Main entry point. Fills the request cache (`./cache/request_cache.json`) with RAG answers + retrieved contexts for all selected questions, then runs RAGAS metrics (Faithfulness, Context Precision/Recall, Answer Relevancy, Factual Correctness, Noise Sensitivity, Response Groundedness) and saves `output/<dataset>_result.csv`. Skips datasets already evaluated. |
| `process_ragas_metrics.py` | Post-processing. Computes Recall@K / MRR@K, mean top-1 and originating-document scores, and averages of the RAGAS metrics from the result CSV. Set `dataset_selection` (1 = single-hop, 2 = multi-hop) at the top. Saves `output/<dataset>_additional.csv`. |
| `inspect_qa.py` | Debug tool. Given a question UUID, prints its ground truth, cached answer/context, RAG result row, additional metrics row and a ground-truth-vs-retrieved source comparison across all datasets. |
| `rag_unfound_source.py` | Finds selected questions whose ground-truth source document was never retrieved. Saves UUIDs to `output/questions_without_source.json`. |
| `comms.py` | API layer: OpenAI-compatible RAG client (chat completions + `/v1/context`), request caching, retry with backoff, and judge LLM / embeddings setup via RAGAS factories. |
| `io_funcs.py` | Small I/O helpers: `load_dataset`, `read_toml`, `log`, `output_to_file`. |
| `api.toml` | RAG server and judge LLM/embeddings configuration (required). |
| `datasets.toml` | Dataset and cache file names (required). |

## Usage

```bash
python eval.py                    # 1) answers + RAGAS evaluation (checkpointed)
python process_ragas_metrics.py   # 2) retrieval metrics (set dataset_selection first)
python inspect_qa.py <question_uuid>  # 3) inspect one question end-to-end
python rag_unfound_source.py      # 4) list questions with no retrieved source
```

Outputs go to `./output/`; the shared request cache is `./cache/request_cache.json`.

## Configuration

### `api.toml` (structure only)

```toml
[SYSTEM]
url = ""                # RAG server base URL
rag_model = ""          # model for chat completions
key = ""                # RAG server API key
judge_provider = ""     # judge LLM/embeddings base URL (OpenAI-compatible)
judge_provider_key = ""
llm_id = ""             # judge LLM model ID
embedding_id = ""       # embeddings model ID

[ENDPOINTS]
context_v1 = ""         # context endpoint path
completetions_v1 = ""   # chat completions endpoint path
```

### `datasets.toml` (structure only)

```toml
[single_hop]
dataset_file = ""   # dataset JSON
selected = ""       # selected question UUIDs JSON

[multi_hop]
dataset_file = ""
selected = ""

[unrelated]
dataset_file = ""
selected = ""

[non_sense]
dataset_file = ""
selected = ""

[cache]
file = ""           # request cache JSON
```
