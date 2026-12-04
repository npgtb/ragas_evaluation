
import json
import ast
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

# 1 = Single-hop
# 2 = Multi-hop
dataset_selection = 1

DATASET_CONFIGS = {
    1: {
        "DATASET_PATH": Path("../datasets/single_hop/single_hop_dataset.json"),
        "SELECTION_PATH": Path("../datasets/single_hop/single_hop_selection.json"),
        "RESULT_PATH": Path("./output/single_hop_result.csv"),
        "OUTPUT_PATH": Path("./output/single_hop_additional.csv"),
    },
    2: {
        "DATASET_PATH": Path("../datasets/multi_hop/multi_hop_dataset.json"),
        "SELECTION_PATH": Path("../datasets/multi_hop/multi_hop_selection.json"),
        "RESULT_PATH": Path("./output/multi_hop_result.csv"),
        "OUTPUT_PATH": Path("./output/multi_hop_additional.csv"),
    },
}

if dataset_selection not in DATASET_CONFIGS:
    raise ValueError(
        f"Invalid dataset_selection: {dataset_selection}. "
        "Choose 1 (single-hop) or 2 (multi-hop)."
    )

DATASET_PATH = DATASET_CONFIGS[dataset_selection]["DATASET_PATH"]
SELECTION_PATH = DATASET_CONFIGS[dataset_selection]["SELECTION_PATH"]
RESULT_PATH = DATASET_CONFIGS[dataset_selection]["RESULT_PATH"]
OUTPUT_PATH = DATASET_CONFIGS[dataset_selection]["OUTPUT_PATH"]

K_VALUES = [1, 3, 5, 10, 20]


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def parse_list(value):
    if isinstance(value, list):
        return value

    if pd.isna(value):
        return []

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return []


def normalize_source(source):
    return str(source).strip()


# --------------------------------------------------
# Load datasets
# --------------------------------------------------

with open(DATASET_PATH, "r", encoding="utf-8") as f:
    dataset = json.load(f)

with open(SELECTION_PATH, "r", encoding="utf-8") as f:
    selection = set(json.load(f))

results_df = pd.read_csv(RESULT_PATH)


# --------------------------------------------------
# Evaluate retrieval
# --------------------------------------------------

detailed_results = []

for _, row in results_df.iterrows():

    question_id = str(row["question_id"])

    if question_id not in selection:
        continue

    if question_id not in dataset["metadata"]:
        print(f"Warning: Missing metadata for {question_id}")
        continue

    # Ground-truth originating documents
    ground_truth_sources = {
        normalize_source(source)
        for source in dataset["metadata"][question_id]["sources"]
    }

    # Retrieved documents and their scores
    retrieved_sources = [
        normalize_source(source)
        for source in parse_list(row["retrieval_sources"])
    ]

    retrieval_scores = [
        float(score)
        for score in parse_list(row["retrieval_scores"])
    ]

    if len(retrieved_sources) != len(retrieval_scores):
        raise ValueError(
            f"Mismatch between retrieval sources and scores "
            f"for question {question_id}"
        )

    # Top-1 score
    top1_score = (
        retrieval_scores[0]
        if retrieval_scores else None
    )

    # Find originating document rank and score
    source_rank = None
    source_score = None

    for rank, (source, score) in enumerate(
        zip(retrieved_sources, retrieval_scores),
        start=1
    ):
        if source in ground_truth_sources:
            source_rank = rank
            source_score = score
            break

    result = {
        "question_id": question_id,
        "question": row["question"],
        "source_rank": source_rank,
        "top1_score": top1_score,
        "originating_document_score": source_score,
    }

    # Recall@K and MRR@K
    for k in K_VALUES:

        # Recall@K:
        # Fraction of ground-truth documents retrieved in top K
        retrieved_top_k = set(retrieved_sources[:k])

        relevant_retrieved = (
            retrieved_top_k & ground_truth_sources
        )

        result[f"Recall@{k}"] = (
            len(relevant_retrieved) / len(ground_truth_sources)
            if ground_truth_sources else 0.0
        )

        # MRR@K:
        # Reciprocal rank of the first relevant document
        found = source_rank is not None and source_rank <= k

        result[f"MRR@{k}"] = (
            1.0 / source_rank if found else 0.0
        )

    detailed_results.append(result)


# --------------------------------------------------
# Create detailed results
# --------------------------------------------------

detailed_df = pd.DataFrame(detailed_results)

total_questions = len(detailed_df)

if total_questions == 0:
    raise ValueError("No questions were evaluated.")


# --------------------------------------------------
# Calculate aggregate retrieval metrics
# --------------------------------------------------

print("\n========== Retrieval Evaluation ==========")

print(
    f"Dataset             : "
    f"{'Single-hop' if dataset_selection == 1 else 'Multi-hop'}"
)

print(f"Questions evaluated : {total_questions}")

print("\nRecall:")
for k in K_VALUES:
    print(
        f"Recall@{k:<2}          : "
        f"{detailed_df[f'Recall@{k}'].mean():.4f}"
    )

print("\nMRR:")
for k in K_VALUES:
    print(
        f"MRR@{k:<2}             : "
        f"{detailed_df[f'MRR@{k}'].mean():.4f}"
    )


# --------------------------------------------------
# Additional similarity metrics
# --------------------------------------------------

mean_top1_score = detailed_df["top1_score"].mean()

mean_originating_score = (
    detailed_df["originating_document_score"].mean()
)

top1_score_count = detailed_df["top1_score"].count()

originating_score_count = (
    detailed_df["originating_document_score"].count()
)

print("\nSimilarity metrics:")

print(
    f"Mean Top-1 Score               : "
    f"{mean_top1_score:.4f}"
    if pd.notna(mean_top1_score)
    else "Mean Top-1 Score               : N/A"
)

print(
    f"Mean Originating Document Score: "
    f"{mean_originating_score:.4f}"
    if pd.notna(mean_originating_score)
    else "Mean Originating Document Score: N/A"
)

print(
    f"Questions with top-1 score     : {top1_score_count}"
)

print(
    f"Questions with source score    : {originating_score_count}"
)


# --------------------------------------------------
# Average RAGAS metrics
# --------------------------------------------------

ragas_metrics = {
    "Faithfulness": "faithfulness",
    "Context Precision": "context_precision",
    "Context Recall": "context_recall",
    "Answer Relevancy": "answer_relevancy",
    "Factual Correctness": "factual_correctness",
    "Noise Sensitivity": "noise_sensitivity",
    "Response Groundedness": "response_groundedness",
}

print("\n========== RAGAS Evaluation ==========")

# Only evaluate selected questions
selected_results = results_df.loc[
    results_df["question_id"].astype(str).isin(selection)
]

for metric_name, column_name in ragas_metrics.items():

    # Skip metrics that do not exist in the CSV
    if column_name not in results_df.columns:
        continue

    # Convert values to numeric, ignoring invalid values
    selected_metrics = pd.to_numeric(
        selected_results[column_name],
        errors="coerce"
    )

    mean_score = selected_metrics.mean()

    if pd.notna(mean_score):
        print(
            f"Mean {metric_name:<25}: "
            f"{mean_score:.4f} "
            f"(n={selected_metrics.count()})"
        )
    else:
        print(
            f"Mean {metric_name:<25}: N/A"
        )


# --------------------------------------------------
# Save detailed results
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

detailed_df.to_csv(OUTPUT_PATH, index=False)

print(f"\nDetailed results saved to: {OUTPUT_PATH}")
