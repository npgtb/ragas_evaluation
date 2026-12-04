import os
import sys
import time
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.run_config import RunConfig
from ragas.metrics.collections import (
    Faithfulness,
    AnswerRelevancy,
    ContextPrecision,
    ContextRecall,
    FactualCorrectness,
    NoiseSensitivity,
    ResponseGroundedness
)
import asyncio

from comms import init_cache, write_cache, get_cache, make_client, completions, context, evaluation_llm_and_embeddings, repeat
from io_funcs import load_dataset, log, read_toml, output_to_file

def evaluation_completed(output_file):
    return os.path.exists(output_file) and os.path.getsize(output_file) > 0

def fill_cache(client, api_config, dataset, selected_qa, cache_file, sleep=5):
    """
    Fill the request cache with required information
    """
    for qa_uuid in selected_qa:
        print(f"Checking cache status for qa_uuid {qa_uuid}")
        input = dataset["eval_questions"][qa_uuid]["question"]
        completion_ok, completion_cached = repeat(lambda: completions(qa_uuid, client, api_config["SYSTEM"]["rag_model"], input))
        context_ok, context_cached = repeat(lambda: context(qa_uuid, api_config["SYSTEM"]["url"], api_config["SYSTEM"]["key"], input))
        if not (completion_cached and context_cached):
            time.sleep(sleep)
        if not completion_ok or not context_ok:
            print(f"Failed to fetch data for {qa_uuid}")
            time.sleep(sleep)

        write_cache(cache_file)


def extract_answer(completion):
    return completion["choices"][0]["message"]["content"]

def extract_contexts(context):
    return [
        item["text"]
        for item in context["contexts"]
    ]

def build_ragas_dataset(dataset, selected_qa, qa_category, cache):
    """
    Using the generated cache build a dataset for ragas eval,
    including retrieval metadata.
    """
    rows = []

    for qa_uuid in selected_qa:
        qa = dataset["eval_questions"][qa_uuid]
        completion = cache[qa_uuid]["completions"]
        context_data = cache[qa_uuid]["context"]

        retrieved_contexts = context_data.get("contexts", [])

        rows.append({
            "question_id": qa_uuid,
            "user_input": qa["question"],
            "response": extract_answer(completion),
            "retrieved_contexts": [
                item["text"] for item in retrieved_contexts
            ],
            "retrieval_scores": [
                item.get("score") for item in retrieved_contexts
            ],
            "retrieval_sources": [
                item.get("source") for item in retrieved_contexts
            ],
            "retrieval_pages": [
                item.get("page") for item in retrieved_contexts
            ],
            "reference": qa["ground_truth"],
            "category": qa_category
        })

    return rows

async def run_evaluation(rows, eval_metrics, judge, embeddings, metric_parameters):
    results = []

    for row in rows:
        print(f"Evaluating UUID: {row['question_id']}")
        sample = {
            "user_input": row["user_input"],
            "response": row["response"],
            "retrieved_contexts": row["retrieved_contexts"],
            "reference": row["reference"],
        }

        scores = {}

        for metric in eval_metrics:
            print(f"  Running metric: {metric.name}")
            required_parameters = metric_parameters[metric.name]

            metric_sample = {
                key: sample[key]
                for key in required_parameters
            }

            result = await metric.ascore(**metric_sample)
            scores[metric.name] = result.value
            print(f"  {metric.name}: {result.value:.4f}")
        results.append(scores)

    return pd.DataFrame(results)

def save_results(result, rows, output="ragas_results.csv"):
    scores = result
    metadata = pd.DataFrame([
        {
            "question_id": row["question_id"],
            "question": row["user_input"],
            "category": row["category"],
            "retrieval_scores": row["retrieval_scores"],
            "retrieval_sources": row["retrieval_sources"],
            "retrieval_pages": row["retrieval_pages"],
        }
        for row in rows
    ])

    final = pd.concat(
        [
            metadata.reset_index(drop=True),
            scores.reset_index(drop=True)
        ],
        axis=1
    )

    final.to_csv(output, index=False)

    return final

external_system_config_config = read_toml("api.toml")
cache_file = "./cache/request_cache.json"

#Open up the cache
init_cache(cache_file)

rag_client = make_client(
    external_system_config_config["SYSTEM"]["url"],
    "v1",
    external_system_config_config["SYSTEM"]["key"]
)

if not rag_client:
    print("No rag client available!")
    sys.exit(0)

judge, embeddings = evaluation_llm_and_embeddings(
    external_system_config_config["SYSTEM"]["judge_provider"],
    external_system_config_config["SYSTEM"]["judge_provider_key"],
    external_system_config_config["SYSTEM"]["llm_id"],
    external_system_config_config["SYSTEM"]["embedding_id"]
)

if not judge or not embeddings:
    print("No judge or embeddings available!")
    sys.exit(0)

datasets = ["single_hop", "multi_hop", "unrelated", "unanswerable"]
dataset_files = {
    "single_hop": "../datasets/single_hop/single_hop_dataset.json", "multi_hop": "../datasets/multi_hop/multi_hop_dataset.json",
    "unrelated": "../datasets/unrelated/unrelated_dataset.json", "unanswerable": "../datasets/unanswerable/unanswerable_dataset.json",
}
selected_files = {
    "single_hop":"../datasets/single_hop/single_hop_selection.json", "multi_hop":"../datasets/multi_hop/multi_hop_selection.json",
    "unrelated":"../datasets/unrelated/unrelated_selection.json", "unanswerable":"../datasets/unanswerable/unanswerable_selection.json",
}

metric_run_config = RunConfig(max_workers = 1)
dataset_metrics = {
    "single_hop": [
        Faithfulness(llm=judge, run_config=metric_run_config),
        ContextPrecision(llm=judge, run_config=metric_run_config),
        ContextRecall(llm=judge, run_config=metric_run_config),
        AnswerRelevancy(llm=judge, embeddings=embeddings, run_config=metric_run_config),
        FactualCorrectness(llm=judge, run_config=metric_run_config),
    ],
    "multi_hop": [
        Faithfulness(llm=judge, run_config=metric_run_config),
        ContextPrecision(llm=judge, run_config=metric_run_config),
        ContextRecall(llm=judge, run_config=metric_run_config),
        AnswerRelevancy(llm=judge, embeddings=embeddings, run_config=metric_run_config),
        FactualCorrectness(llm=judge, run_config=metric_run_config),
        NoiseSensitivity(llm=judge, run_config=metric_run_config),
    ],
    "unrelated": [
        ResponseGroundedness(llm=judge, run_config=metric_run_config)
    ],
    "unanswerable": [
        ResponseGroundedness(llm=judge, run_config=metric_run_config)
    ],
}
metric_parameters = {
    "faithfulness": [
        "user_input",
        "response",
        "retrieved_contexts",
    ],
    "context_precision": [
        "user_input",
        "reference",
        "retrieved_contexts",
    ],
    "context_recall": [
        "user_input",
        "retrieved_contexts",
        "reference",
    ],
    "answer_relevancy": [
        "user_input",
        "response",
    ],
    "factual_correctness": [
        "response",
        "reference",
    ],
    "noise_sensitivity": [
        "user_input",
        "response",
        "reference",
        "retrieved_contexts",
    ],
    "response_groundedness":[
        "response",
        "retrieved_contexts"
    ],
}


#First just fetch everything, and run ragas later
for dataset_key in datasets:
    print(f"Filling cache for dataset {dataset_key}")
    qa_data = load_dataset(dataset_files[dataset_key], {})
    selected_qa = load_dataset(selected_files[dataset_key], [])


    fill_cache(rag_client, external_system_config_config, qa_data, selected_qa, cache_file)

#dump the cache as a checkpoint
write_cache(cache_file)

print("Starting evaluations")
#Do the ragas bit
for dataset_key in datasets:
    print(f"evaluating dataset {dataset_key}")
    output_file = f"output/{dataset_key}_result.csv"
    #Check for checkpoint
    if evaluation_completed(output_file):
        print(f"Skipping {dataset_key}: evaluation already completed.")
        continue

    qa_data = load_dataset(dataset_files[dataset_key], {})
    selected_qa = load_dataset(selected_files[dataset_key], [])
    cache = get_cache()
    #Build rows for the ragas dataset
    rows = build_ragas_dataset(qa_data, selected_qa, dataset_key, cache)
    eval_result = asyncio.run(
        run_evaluation(
            rows,
            dataset_metrics[dataset_key],
            judge,
            embeddings,
            metric_parameters
        )
    )
    save_results(eval_result, rows, output_file)


