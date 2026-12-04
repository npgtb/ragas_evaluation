
import json
import ast
import sys
import pandas as pd

from pathlib import Path
from pprint import pprint


# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASETS = {
    "single_hop": {
        "dataset": Path("../datasets/single_hop/single_hop_dataset.json"),
        "result": Path("./output/single_hop_result.csv"),
        "additional": Path("./output/single_hop_additional.csv"),
    },
    "multi_hop": {
        "dataset": Path("../datasets/multi_hop/multi_hop_dataset.json"),
        "result": Path("./output/multi_hop_result.csv"),
        "additional": Path("./output/multi_hop_additional.csv"),
    },
    "unanswerable": {
        "dataset": Path("../datasets/unanswerable/unanswerable_dataset.json"),
        "result": Path("./output/unanswerable_result.csv"),
        "additional": None,
    },
    "unrelated": {
        "dataset": Path("../datasets/unanswerable/unrelated_dataset.json"),
        "result": Path("./output/unrelated_result.csv"),
        "additional": None,
    },
}

CACHE_PATH = Path("./cache/request_cache.json")


# --------------------------------------------------
# Helpers
# --------------------------------------------------

def parse_value(value):
    if isinstance(value, (list, dict)):
        return value

    if pd.isna(value):
        return None

    try:
        return json.loads(value)
    except (json.JSONDecodeError, TypeError):
        try:
            return ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return value


def print_section(title, data):
    print("\n" + "=" * 110)
    print(f" {title}")
    print("=" * 110)

    if data is None:
        print("Not found.")
        return

    pprint(data, width=120, sort_dicts=False, compact=False)


def load_json(path):
    if path is None or not path.exists():
        return None

    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def load_csv(path):
    if path is None or not path.exists():
        return None

    return pd.read_csv(path)


def get_csv_record(df, question_id):
    if df is None or "question_id" not in df.columns:
        return None

    matches = df[
        df["question_id"].astype(str) == str(question_id)
    ]

    if matches.empty:
        return None

    record = matches.iloc[0].to_dict()

    for key, value in record.items():
        if isinstance(value, str) and value.startswith(("[", "{")):
            record[key] = parse_value(value)

    return record


def get_generated_answer(cache_entry):
    if not cache_entry:
        return None

    completions = cache_entry.get("completions")

    if not completions:
        return None

    choices = completions.get("choices", [])

    if not choices:
        return None

    message = choices[0].get("message", {})

    return message.get("content")


def get_ground_truth_answer(question_data):
    if not isinstance(question_data, dict):
        return None

    for key in ["answer", "ground_truth", "answers", "reference"]:
        if key in question_data:
            return question_data[key]

    return None


def get_question_data(questions, question_id):

    if isinstance(questions, dict):
        return questions.get(question_id)

    if isinstance(questions, list):
        return next(
            (
                q for q in questions
                if isinstance(q, dict)
                and str(q.get("question_id", q.get("id"))) == question_id
            ),
            None
        )

    return None


# --------------------------------------------------
# Dataset inspection
# --------------------------------------------------

def inspect_dataset(dataset_name, config, question_id):

    dataset = load_json(config["dataset"])

    if dataset is None:
        print_section(
            f"{dataset_name.upper()} - DATASET",
            f"Dataset file not found: {config['dataset']}"
        )
        return None

    metadata = dataset.get("metadata", {}).get(question_id)

    questions = dataset.get("eval_questions", [])

    question_data = get_question_data(questions, question_id)

    # If metadata exists but eval_questions does not, still report it.
    if metadata is None and question_data is None:
        return None

    ground_truth_answer = get_ground_truth_answer(question_data)

    ground_truth = {
        "dataset": dataset_name,
        "question_id": question_id,
        "question_data": question_data,
        "metadata": metadata,
        "ground_truth_answer": ground_truth_answer,
        "originating_sources": (
            metadata.get("sources", [])
            if metadata else None
        ),
    }

    print_section(
        f"1. {dataset_name.upper()} - GROUND TRUTH",
        ground_truth
    )

    # ----------------------------------------------
    # RAG results CSV
    # ----------------------------------------------

    rag_df = load_csv(config["result"])
    rag_info = get_csv_record(rag_df, question_id)

    print_section(
        f"2. {dataset_name.upper()} - RAG RESULTS",
        rag_info
    )

    # ----------------------------------------------
    # Additional evaluation CSV
    # ----------------------------------------------

    additional_df = load_csv(config["additional"])
    additional_info = get_csv_record(additional_df, question_id)

    if config["additional"] is not None:
        print_section(
            f"3. {dataset_name.upper()} - ADDITIONAL EVALUATION",
            additional_info
        )

    # ----------------------------------------------
    # Ground truth vs RAG retrieval
    # ----------------------------------------------

    if metadata and rag_info:

        gt_sources = {
            str(source).strip()
            for source in metadata.get("sources", [])
        }

        retrieved_sources = {
            str(source).strip()
            for source in (
                parse_value(rag_info.get("retrieval_sources")) or []
            )
        }

        retrieved_gt = gt_sources & retrieved_sources
        missing_gt = gt_sources - retrieved_sources

        comparison = {
            "ground_truth_sources": list(gt_sources),
            "retrieved_ground_truth_sources": list(retrieved_gt),
            "missing_ground_truth_sources": list(missing_gt),
            "all_sources_retrieved": len(missing_gt) == 0,
            "any_source_retrieved": len(retrieved_gt) > 0,
        }

        print_section(
            f"4. {dataset_name.upper()} - GROUND TRUTH VS RAG RETRIEVAL",
            comparison
        )

    return {
        "dataset": dataset_name,
        "question_id": question_id,
        "found_in_dataset": True,
        "found_in_rag_csv": rag_info is not None,
        "found_in_additional_csv": additional_info is not None,
        "found_ground_truth_answer": ground_truth_answer is not None,
        "question_data": question_data,
        "metadata": metadata,
        "ground_truth_answer": ground_truth_answer,
        "rag_info": rag_info,
        "additional_info": additional_info,
    }


# --------------------------------------------------
# Main inspection function
# --------------------------------------------------

def inspect_qa(question_id):

    question_id = str(question_id)

    print("\n" + "#" * 110)
    print(f" SEARCHING FOR QUESTION UUID: {question_id}")
    print("#" * 110)

    # ----------------------------------------------
    # Load shared request cache
    # ----------------------------------------------

    request_cache = load_json(CACHE_PATH) or {}

    cache_entry = request_cache.get(question_id)
    generated_answer = get_generated_answer(cache_entry)

    print_section(
        "REQUEST CACHE - ANSWER",
        {
            "question_id": question_id,
            "generated_answer": generated_answer,
            "found_in_request_cache": cache_entry is not None,
        }
    )

    if cache_entry:
        print_section(
            "REQUEST CACHE - CONTEXT",
            cache_entry.get("context")
        )

    # ----------------------------------------------
    # Search all datasets
    # ----------------------------------------------

    results = []

    for dataset_name, config in DATASETS.items():

        result = inspect_dataset(
            dataset_name,
            config,
            question_id
        )

        if result is not None:
            results.append(result)

    # ----------------------------------------------
    # Answer comparison
    # ----------------------------------------------

    for result in results:

        print_section(
            f"ANSWER COMPARISON - {result['dataset'].upper()}",
            {
                "ground_truth_answer": result["ground_truth_answer"],
                "rag_generated_answer": generated_answer,
            }
        )

    # ----------------------------------------------
    # Final summary
    # ----------------------------------------------

    summary = {
        "question_id": question_id,
        "found_in_request_cache": cache_entry is not None,
        "found_generated_answer": generated_answer is not None,
        "found_in_any_dataset": len(results) > 0,
        "matching_datasets": [
            result["dataset"] for result in results
        ],
        "dataset_results": {
            name: {
                "found_in_dataset": any(
                    r["dataset"] == name for r in results
                ),
                "found_in_rag_csv": next(
                    (
                        r["found_in_rag_csv"]
                        for r in results if r["dataset"] == name
                    ),
                    False
                ),
                "found_in_additional_csv": next(
                    (
                        r["found_in_additional_csv"]
                        for r in results if r["dataset"] == name
                    ),
                    False
                ),
            }
            for name in DATASETS
        },
    }

    print_section("FINAL INSPECTION SUMMARY", summary)


# --------------------------------------------------
# Entry point
# --------------------------------------------------

if __name__ == "__main__":

    if len(sys.argv) != 2:
        print("Usage: python qa_inspector.py <question_uuid>")
        sys.exit(1)

    inspect_qa(sys.argv[1])
