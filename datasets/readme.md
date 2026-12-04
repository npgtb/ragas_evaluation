# Dataset File Formats

## `x_selection.json`

A JSON array of dataset item IDs.

```json
[
  "id-1",
  "id-2"
]
```

Each ID should match a key in the `eval_questions` object of the corresponding `x_dataset.json` file.

## `x_dataset.json`

A JSON object containing dataset metadata and evaluation questions.

```json
{
  "metadata": {
    "id-1":{
        "sources":{
            "paper_file":"section attribution",
        }
    }
  },
  "eval_questions": {
    "id-1": {
      "question": "Example question",
      "ground_truth": "Example answer"
    }
  }
}
```

Fields:

- `metadata`: reserved for dataset metadata
- `eval_questions`: map of unique question IDs to question objects.
  - `question`: the question text.
  - `ground_truth`: the expected answer.

  
.txt files contain logs for the generation and validation of the synthetic data
