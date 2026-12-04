
import json
import sys
from pathlib import Path
from typing import Any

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


# ---------------------------------------------------------------------------
# Constants and output schemas
# ---------------------------------------------------------------------------

CONFIG_PATH = Path("preparation.toml")

DEFAULT_DATASET = {
    "generation_dataset": {},
    "accepted_dataset": [],
}

DEFAULT_FINAL_DATASET = {
    "metadata": {},
    "eval_questions": {},
}

GENERATION_OUTPUT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "ai_engineering_qa_dataset",
        "strict": True,
        "schema": {
            "type": "array",
            "maxItems": 1,
            "items": {
                "type": "object",
                "properties": {
                    "Question": {"type": "string"},
                    "Ground truth": {"type": "string"},
                    "Section": {"type": "string"},
                },
                "required": [
                    "Question",
                    "Ground truth",
                    "Section",
                ],
                "additionalProperties": False,
            },
        },
    },
}

VALIDATION_OUTPUT_FORMAT = {
    "type": "json_schema",
    "json_schema": {
        "name": "qa_validation_result",
        "strict": True,
        "schema": {
            "type": "object",
            "properties": {
                "is_question_valid": {"type": "boolean"},
                "is_answer_complete": {"type": "boolean"},
                "is_answer_supported": {"type": "boolean"},
                "explanation": {"type": "string"},
            },
            "required": [
                "is_question_valid",
                "is_answer_complete",
                "is_answer_supported",
                "explanation",
            ],
            "additionalProperties": False,
        },
    },
}


# ---------------------------------------------------------------------------
# LLM operations
# ---------------------------------------------------------------------------

def generate(
    client: OpenAI,
    config: dict[str, Any],
    system_prompt: str,
    output_format: dict[str, Any],
    paper_text: str,
) -> list[dict[str, str]]:
    """Generate a QA dataset from a paper."""

    response = prompt(
        client,
        config["generation_model"],
        system_prompt,
        output_format,
        paper_text,
    )

    try:
        result = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("Generation model returned invalid JSON.") from exc

    if not isinstance(result, list):
        raise ValueError("Generation model must return a JSON array.")

    return result


def validate(
    client: OpenAI,
    config: dict[str, Any],
    system_prompt: str,
    output_format: dict[str, Any],
    qa_item: dict[str, str],
    paper_text: str,
) -> dict[str, Any]:
    """Validate a generated QA item against its source paper."""

    validation_input = (
        f"--- QA JSON ---\n"
        f"{json.dumps(qa_item, ensure_ascii=False)}\n\n"
        f"--- Paper Text ---\n"
        f"{paper_text}"
    )

    response = prompt(
        client,
        config["validation_model"],
        system_prompt,
        output_format,
        validation_input,
    )

    try:
        result = json.loads(response)
    except json.JSONDecodeError as exc:
        raise ValueError("Validation model returned invalid JSON.") from exc

    if not isinstance(result, dict):
        raise ValueError("Validation model must return a JSON object.")

    return result


def is_accepted(validation_result: dict[str, Any]) -> bool:
    """Determine whether a QA item passes all validation criteria."""

    required_checks = (
        "is_question_valid",
        "is_answer_complete",
        "is_answer_supported",
    )

    return all(
        validation_result.get(check) is True
        for check in required_checks
    )


# ---------------------------------------------------------------------------
# Dataset generation
# ---------------------------------------------------------------------------

def generate_datasets(
    client: OpenAI,
    llm_config: dict[str, Any],
    generation_system: str,
    rag_config: dict[str, Any],
    output_config: dict[str, Any],
    dataset: dict[str, Any],
) -> dict[str, Path]:
    """Generate QA datasets for all PDF files that have not been processed."""

    generation_dataset = dataset["generation_dataset"]

    papers = sorted(
        (
            file
            for file in files_in_folder(rag_config["data_path"])
            if file.suffix.lower() == ".pdf"
        ),
        key=lambda file: file.name,
    )

    paper_paths = {
        paper.name: paper.resolve()
        for paper in papers
    }

    for paper in papers:
        if paper.name in generation_dataset:
            continue

        print(f"\nGenerating questions for paper: {paper.name}")
        log(
            output_config["generator_output"],
            f"\n\nProcessing Paper: {paper.name}",
        )

        paper_text = pdf_to_text(paper_paths[paper.name])

        qa_dataset = generate(
            client,
            llm_config,
            generation_system,
            GENERATION_OUTPUT_FORMAT,
            paper_text,
        )

        generation_dataset[paper.name] = qa_dataset

        log(
            output_config["generator_output"],
            f"\nJSON: {json.dumps(qa_dataset, ensure_ascii=False)}",
        )

        # Checkpoint after each paper to minimize lost work.
        output_to_file(
            output_config["dataset_output"],
            json.dumps(dataset, ensure_ascii=False, indent=4),
        )

    return paper_paths


# ---------------------------------------------------------------------------
# Dataset validation
# ---------------------------------------------------------------------------

def validate_datasets(
    client: OpenAI,
    llm_config: dict[str, Any],
    validation_system: str,
    paper_paths: dict[str, Path],
    output_config: dict[str, Any],
    dataset: dict[str, Any],
) -> None:
    """Validate generated QA items and collect accepted questions."""

    generation_dataset = dataset["generation_dataset"]
    accepted_dataset = dataset["accepted_dataset"]

    # Track existing accepted entries to avoid duplicating them
    # when the pipeline is restarted.
    accepted_keys = {
        (item.get("file"), item.get("Question"), item.get("Section"))
        for item in accepted_dataset
    }

    for paper, qa_dataset in generation_dataset.items():
        if paper not in paper_paths:
            raise FileNotFoundError(
                f"Source PDF not found for generated dataset: {paper}"
            )

        print(f"\nValidating questions for paper: {paper}")

        log(
            output_config["validator_output"],
            f"\n\nProcessing Paper: {paper}",
        )

        paper_text = pdf_to_text(paper_paths[paper])

        for qa_item in qa_dataset:
            validation_result = validate(
                client,
                llm_config,
                validation_system,
                VALIDATION_OUTPUT_FORMAT,
                qa_item,
                paper_text,
            )

            accepted = is_accepted(validation_result)

            if accepted:
                accepted_item = {
                    **qa_item,
                    "file": paper,
                }

                accepted_key = (
                    paper,
                    qa_item["Question"],
                    qa_item["Section"],
                )

                if accepted_key not in accepted_keys:
                    accepted_dataset.append(accepted_item)
                    accepted_keys.add(accepted_key)

            log(
                output_config["validator_output"],
                (
                    f"QA: {json.dumps(qa_item, ensure_ascii=False)}\n"
                    f"VA: {json.dumps(validation_result, ensure_ascii=False)}\n"
                    f"Accepted: {accepted}"
                ),
            )

            # Checkpoint after each validation.
            output_to_file(
                output_config["dataset_output"],
                json.dumps(dataset, ensure_ascii=False, indent=4),
            )


# ---------------------------------------------------------------------------
# Final dataset construction
# ---------------------------------------------------------------------------

def build_final_dataset(
    accepted_dataset: list[dict[str, str]],
    output_path: str,
) -> None:
    """Convert accepted QA items into the final evaluation dataset."""

    final_dataset = load_dataset(
        load_path=output_path,
        default_value=DEFAULT_FINAL_DATASET.copy(),
    )

    metadata = final_dataset["metadata"]
    eval_questions = final_dataset["eval_questions"]

    for item in accepted_dataset:
        eval_uuid = generate_id()

        metadata[eval_uuid] = {
            "sources": {
                item["file"]: item["Section"],
            },
        }

        eval_questions[eval_uuid] = {
            "question": item["Question"],
            "ground_truth": item["Ground truth"],
        }

    output_to_file(
        output_path,
        json.dumps(final_dataset, ensure_ascii=False, indent=4),
    )


# ---------------------------------------------------------------------------
# Application entry point
# ---------------------------------------------------------------------------

def main() -> None:
    """Execute the complete QA dataset generation pipeline."""

    # Load configuration.
    prep_config = read_toml(str(CONFIG_PATH))

    rag_config = prep_config["RAG"]
    llm_config = prep_config["LLM"]
    output_config = prep_config["OUTPUT"]

    # Load system prompts.
    generation_system = read_file(llm_config["generation_system"])
    validation_system = read_file(llm_config["validation_system"])

    # Initialize LLM client.
    client = make_client(
        llm_config["server"],
        llm_config["version"],
        llm_config["api_key"],
    )

    if client is None:
        raise RuntimeError("Failed to initialize the LLM client.")

    # Load existing datasets.
    dataset = load_dataset(
        load_path=output_config["dataset_output"],
        default_value=DEFAULT_DATASET.copy(),
    )

    # Generate QA datasets.
    paper_paths = generate_datasets(
        client,
        llm_config,
        generation_system,
        rag_config,
        output_config,
        dataset,
    )

    # Release the generation model before validation.
    unload_model(client, llm_config["generation_model"])

    # Independently validate generated QA datasets.
    validate_datasets(
        client,
        llm_config,
        validation_system,
        paper_paths,
        output_config,
        dataset,
    )

    # Save the final evaluation dataset.
    build_final_dataset(
        dataset["accepted_dataset"],
        output_config["final_dataset"],
    )

    print("\nQA dataset generation and validation completed successfully.")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nPipeline failed: {exc}", file=sys.stderr)
        raise
