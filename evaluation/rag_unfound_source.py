import json
import ast
import pandas as pd
from pathlib import Path

# --------------------------------------------------
# Configuration
# --------------------------------------------------

DATASET_PATH = Path("../datasets/single_hop/single_hop_dataset.json")
SELECTION_PATH = Path("../datasets/single_hop/single_hop_selection.json")
RESULT_PATH = Path("./output/single_hop_result.csv")
OUTPUT_PATH = Path("./output/questions_without_source.json")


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
# Find questions without retrieved source
# --------------------------------------------------

missing_source_ids = []

for _, row in results_df.iterrows():

    question_id = str(row["question_id"])

    if question_id not in selection:
        continue

    if question_id not in dataset["metadata"]:
        continue

    # Ground-truth originating documents
    ground_truth_sources = {
        normalize_source(source)
        for source in dataset["metadata"][question_id]["sources"]
    }

    # Retrieved RAG documents
    retrieved_sources = {
        normalize_source(source)
        for source in parse_list(row["retrieval_sources"])
    }

    # Check whether any originating document was retrieved
    if not ground_truth_sources.intersection(retrieved_sources):
        missing_source_ids.append(question_id)


# --------------------------------------------------
# Save UUIDs
# --------------------------------------------------

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
    json.dump(missing_source_ids, f, indent=4)


# --------------------------------------------------
# Summary
# --------------------------------------------------

print("========== Missing Source Analysis ==========")
print(f"Selected questions : {len(selection)}")
print(f"Questions evaluated: {len(results_df)}")
print(f"Missing sources    : {len(missing_source_ids)}")

print("\nQuestion UUIDs without retrieved source:")

for question_id in missing_source_ids:
    print(question_id)

print(f"\nSaved to: {OUTPUT_PATH}")