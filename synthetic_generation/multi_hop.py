
from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

import tiktoken
from openai import OpenAI

from common import (
    files_in_folder,
    generate_id,
    load_dataset,
    log,
    make_client,
    output_to_file,
    pdf_to_text,
    prompt,
    read_file,
    read_toml,
    unload_model,
)


# ============================================================================
# Configuration
# ============================================================================

PREPARATION_CONFIG = "preparation.toml"

SAMPLING_CONFIG = (
    {
        "group_size": 2,
        "num_samples": 20,
        "seed": 2673801,
        "token_budget": 40_000,
    },
    {
        "group_size": 3,
        "num_samples": 12,
        "seed": 81108937,
        "token_budget": 25_000,
    },
    {
        "group_size": 4,
        "num_samples": 8,
        "seed": 7191547,
        "token_budget": 17_500,
    },
)

DEFAULT_DATASET = {
    "generation_dataset": {},
    "accepted_dataset": {},
}

DEFAULT_FINAL_DATASET = {
    "metadata": {},
    "eval_questions": {},
}

REQUIRED_VALIDATION_FIELDS = (
    "is_question_valid",
    "is_answer_complete",
    "is_answer_supported",
    "is_multi_hop_valid",
    "is_sources_valid",
)


# ============================================================================
# Output schemas
# ============================================================================

GENERATION_OUTPUT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ai_engineering_multi_hop_qa_dataset",
        "strict": True,
        "schema": {
            "type": "array",
            "maxItems": 3,
            "items": {
                "type": "object",
                "properties": {
                    "Question": {"type": "string"},
                    "Ground truth": {"type": "string"},
                    "Sources": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "Paper name": {"type": "string"},
                                "Section": {"type": "string"},
                                "Contribution": {"type": "string"},
                            },
                            "required": [
                                "Paper name",
                                "Section",
                                "Contribution",
                            ],
                            "additionalProperties": False,
                        },
                    },
                },
                "required": [
                    "Question",
                    "Ground truth",
                    "Sources",
                ],
                "additionalProperties": False,
            },
        },
    },
}

VALIDATION_OUTPUT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "multi_hop_qa_validation",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "is_question_valid": {"type": "boolean"},
                "is_answer_complete": {"type": "boolean"},
                "is_answer_supported": {"type": "boolean"},
                "is_multi_hop_valid": {"type": "boolean"},
                "is_sources_valid": {"type": "boolean"},
                "explanation": {"type": "string"},
            },
            "required": [
                "is_question_valid",
                "is_answer_complete",
                "is_answer_supported",
                "is_multi_hop_valid",
                "is_sources_valid",
                "explanation",
            ],
            "additionalProperties": False,
        },
    },
}


# ============================================================================
# Persistence and serialization
# ============================================================================

def save_dataset(path: str, dataset: dict) -> None:
    """Persist a dataset as JSON."""
    output_to_file(
        path,
        json.dumps(dataset, ensure_ascii=False),
    )


def load_json_response(response: str, default: Any) -> Any:
    """Parse a JSON response, returning a default on failure."""
    try:
        return json.loads(response)
    except (json.JSONDecodeError, TypeError):
        return default


def hash_papers(paper_names: list[str]) -> str:
    """Generate a deterministic hash for a collection of paper names."""
    hashable_names = ",".join(sorted(paper_names))

    return hashlib.sha256(
        hashable_names.encode("utf-8")
    ).hexdigest()


# ============================================================================
# LLM operations
# ============================================================================

def generate(
    llm_client: OpenAI,
    llm_config: dict,
    system: str,
    out_format: dict,
    paper_text: str,
) -> list:
    """Generate a multi-hop QA dataset from paper text."""

    response = prompt(
        llm_client,
        llm_config["generation_model"],
        system,
        out_format,
        paper_text,
    )

    result = load_json_response(response, [])

    return result if isinstance(result, list) else []


def validate(
    llm_client: OpenAI,
    llm_config: dict,
    system: str,
    out_format: dict,
    qa_set: dict,
    paper_text: str,
) -> dict:
    """Validate a generated QA item against its source papers."""

    validation_input = (
        f"---QA json---\n"
        f"{json.dumps(qa_set, ensure_ascii=False)}\n\n"
        f"----Paper Text----\n"
        f"{paper_text}"
    )

    response = prompt(
        llm_client,
        llm_config["validation_model"],
        system,
        out_format,
        validation_input,
    )

    result = load_json_response(response, {})

    return result if isinstance(result, dict) else {}


def is_accepted(validation_result: dict) -> bool:
    """Check whether all required validation criteria pass."""

    return all(
        validation_result.get(field, False)
        for field in REQUIRED_VALIDATION_FIELDS
    )


# ============================================================================
# Paper discovery and sampling
# ============================================================================

def load_papers(data_path: str) -> list[Path]:
    """Discover PDF files in the configured data directory."""

    return [
        Path(file)
        for file in files_in_folder(data_path)
        if Path(file).suffix.lower() == ".pdf"
    ]


def sample_paper_group(
    papers: list[Path],
    group_size: int,
    num_of_samples: int,
    seed: int,
    token_budget: int = 80_000,
) -> list[list[str]]:
    """
    Sample paper groups while preserving the original sampling strategy.

    1. Randomly select papers within the token budget.
    2. Fill remaining slots using the smallest oversized papers.
    3. Never select the same paper twice within a group.
    """

    random_gen = random.Random(seed)
    encoding = tiktoken.get_encoding("cl100k_base")

    paper_tokens = {}

    for paper in papers:
        paper_text = pdf_to_text(
            str(paper),
            token_budget=float("inf"),
        )

        paper_tokens[paper.name] = len(
            encoding.encode(paper_text)
        )

    eligible_papers = [
        paper
        for paper in papers
        if paper_tokens[paper.name] <= token_budget
    ]

    oversized_papers = sorted(
        (
            paper
            for paper in papers
            if paper_tokens[paper.name] > token_budget
        ),
        key=lambda paper: paper_tokens[paper.name],
    )

    groups = []

    for _ in range(num_of_samples):
        shuffled_papers = eligible_papers.copy()
        random_gen.shuffle(shuffled_papers)

        selected = shuffled_papers[:group_size]

        if len(selected) < group_size:
            remaining = group_size - len(selected)
            selected.extend(oversized_papers[:remaining])

        groups.append([
            paper.name
            for paper in selected
        ])

    return groups


def build_paper_text(
    paper_names: list[str],
    paper_paths: dict[str, Path],
    token_budget: int,
) -> str:
    """Extract and concatenate text from a collection of papers."""

    sections = []

    for paper_name in paper_names:
        paper_text = pdf_to_text(
            str(paper_paths[paper_name]),
            token_budget,
        )

        sections.append(
            f"\n\n----Paper {paper_name} full text ---\n"
            f"{paper_text}"
        )

    return "".join(sections)


# ============================================================================
# Generation pipeline
# ============================================================================

def generate_datasets(
    llm_client: OpenAI,
    llm_config: dict,
    generation_system: str,
    output_config: dict,
    paper_groups: list[list[list[str]]],
    paper_paths: dict[str, Path],
) -> dict:
    """Generate QA datasets for all configured paper group sizes."""

    dataset = load_dataset(
        load_path=output_config["dataset_output_multi"],
        default_value=DEFAULT_DATASET,
    )

    generation_dataset = dataset["generation_dataset"]

    for i, size_group in enumerate(paper_groups):
        print(f"\nGenerating questions for size group {i}")

        generation_dataset[i] = {}

        token_budget = SAMPLING_CONFIG[i]["token_budget"]

        for j, group in enumerate(size_group):
            group_hash = hash_papers(group)

            print(f"\nGroup {j}, hash {group_hash}")

            full_text = build_paper_text(
                group,
                paper_paths,
                token_budget,
            )

            log(
                output_config["generator_output_multi"],
                (
                    f"\n\nProcessing Papers: {','.join(group)}, "
                    f"hash {group_hash}"
                ),
            )

            qa_dataset = generate(
                llm_client,
                llm_config,
                generation_system,
                GENERATION_OUTPUT_FORMAT,
                full_text,
            )

            log(
                output_config["generator_output_multi"],
                f"\njson {json.dumps(qa_dataset, ensure_ascii=False)}",
            )

            generation_dataset[i][group_hash] = {
                "souce_files": group,
                "qa": qa_dataset,
            }

    save_dataset(
        output_config["dataset_output_multi"],
        dataset,
    )

    return dataset


# ============================================================================
# Validation pipeline
# ============================================================================

def validate_datasets(
    llm_client: OpenAI,
    llm_config: dict,
    validation_system: str,
    output_config: dict,
    dataset: dict,
    paper_paths: dict[str, Path],
) -> dict:
    """Validate generated QA items and collect accepted questions."""

    generation_dataset = dataset["generation_dataset"]
    accepted_dataset = dataset["accepted_dataset"]

    accepted_dataset.clear()

    for size_group, size_datasets in generation_dataset.items():
        accepted_dataset[size_group] = []

        print(f"\nValidating size group: {size_group}")

        log(
            output_config["validator_output_multi"],
            f"\n\nValidating size group: {size_group}",
        )

        token_budget = SAMPLING_CONFIG[
            int(size_group)
        ]["token_budget"]

        for group_hash, group_qa_dataset in size_datasets.items():

            print(f"\nValidating questions for group: {group_hash}")

            log(
                output_config["validator_output_multi"],
                f"\n\nProcessing group: {group_hash}",
            )

            source_files = group_qa_dataset.get(
                "souce_files",
                group_qa_dataset.get("source_files", []),
            )

            full_text = build_paper_text(
                source_files,
                paper_paths,
                token_budget,
            )

            for qa in group_qa_dataset["qa"]:

                validation_result = validate(
                    llm_client,
                    llm_config,
                    validation_system,
                    VALIDATION_OUTPUT_FORMAT,
                    qa,
                    full_text,
                )

                accepted = is_accepted(validation_result)

                if accepted:
                    accepted_dataset[size_group].append(qa)

                log(
                    output_config["validator_output_multi"],
                    (
                        f"QA: {json.dumps(qa, ensure_ascii=False)}\n"
                        f"VA:{json.dumps(validation_result, ensure_ascii=False)}\n"
                        f"Accepted:{accepted}"
                    ),
                )

    save_dataset(
        output_config["dataset_output_multi"],
        dataset,
    )

    return accepted_dataset


# ============================================================================
# Final dataset assembly
# ============================================================================

def build_final_dataset(
    accepted_dataset: dict,
    output_path: str,
) -> None:
    """Convert accepted QA items into the final evaluation dataset."""

    final_dataset = load_dataset(
        load_path=output_path,
        default_value=DEFAULT_FINAL_DATASET,
    )

    metadata = final_dataset["metadata"]
    eval_questions = final_dataset["eval_questions"]

    for accepted_qa_dataset in accepted_dataset.values():

        for eval_question in accepted_qa_dataset:
            eval_uuid = generate_id()

            sources = {
                source["Paper name"]: source["Section"]
                for source in eval_question["Sources"]
            }

            metadata[eval_uuid] = {
                "sources": sources,
            }

            eval_questions[eval_uuid] = {
                "question": eval_question["Question"],
                "ground_truth": eval_question["Ground truth"],
            }

    save_dataset(output_path, final_dataset)


# ============================================================================
# Application entry point
# ============================================================================

def main() -> None:
    """Run the multi-hop QA dataset preparation pipeline."""

    prep_config = read_toml(PREPARATION_CONFIG)

    rag_config = prep_config["RAG"]
    llm_config = prep_config["LLM"]
    output_config = prep_config["OUTPUT"]

    generation_system = read_file(
        llm_config["generation_multi_system"]
    )

    validation_system = read_file(
        llm_config["validation_multi_system"]
    )

    llm_client = make_client(
        llm_config["server"],
        llm_config["version"],
        llm_config["api_key"],
    )

    if not llm_client:
        return

    papers = load_papers(rag_config["data_path"])

    paper_paths = {
        paper.name: paper.resolve()
        for paper in papers
    }

    paper_groups = [
        sample_paper_group(
            papers,
            config["group_size"],
            config["num_samples"],
            config["seed"],
            config["token_budget"],
        )
        for config in SAMPLING_CONFIG
    ]

    # Generate QA datasets.
    dataset = generate_datasets(
        llm_client,
        llm_config,
        generation_system,
        output_config,
        paper_groups,
        paper_paths,
    )

    # Unload generation model before validation.
    unload_model(
        llm_client,
        llm_config["generation_model"],
    )

    # Validate generated datasets.
    accepted_dataset = validate_datasets(
        llm_client,
        llm_config,
        validation_system,
        output_config,
        dataset,
        paper_paths,
    )

    # Assemble final evaluation dataset.
    build_final_dataset(
        accepted_dataset,
        output_config["final_multi_dataset"],
    )


if __name__ == "__main__":
    main()