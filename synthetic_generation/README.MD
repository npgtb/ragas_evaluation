# QA Dataset Preparation

This project generates single-hop and multi-hop QA datasets from PDF papers using an LLM API.

## Files

- `single_hop.py`: Generates and validates single-hop QA pairs from individual PDFs.
- `multi_hop.py`: Generates and validates multi-hop QA pairs from groups of papers.
- `preparation.toml`: Main configuration file.

## Setup

Install dependencies:

```bash
pip install -r requirement.txt
```

Prepare a folder containing the source PDFs.

Create and edit `preparation.toml`:

```toml
[RAG]
data_path = "Path to source PDF documents"

[LLM]
server = "LLM API server endpoint"
version = "API version"
api_key = "LLM API authentication key"
generation_model = "Model used for QA generation"
generation_system = "Single-hop generation system prompt file"
generation_multi_system = "Multi-hop generation system prompt file"
validation_model = "Model used for QA validation"
validation_system = "Single-hop validation system prompt file"
validation_multi_system = "Multi-hop validation system prompt file"

[OUTPUT]
generator_output = "Single-hop generation log file"
validator_output = "Single-hop validation log file"
dataset_output = "Single-hop intermediate checkpoint"
generator_output_multi = "Multi-hop generation log file"
validator_output_multi = "Multi-hop validation log file"
dataset_output_multi = "Multi-hop intermediate checkpoint"

final_dataset = "Final single-hop QA dataset"
final_multi_dataset = "Final multi-hop QA dataset"
```

Make sure the prompt files referenced in the `[LLM]` section exist.

## Running

Run single-hop QA preparation:

```bash
python single_hop.py
```

Run multi-hop QA preparation:

```bash
python multi_hop.py
```

## Notes

- Single-hop processing resumes from the checkpoint in `dataset_output`.
- Multi-hop sampling uses fixed group sizes: `2`, `3`, and `4` papers.
- Final datasets are written to `final_dataset` and `final_multi_dataset`.
