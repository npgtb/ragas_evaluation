import json
import uuid
import tomllib
import pymupdf
import tiktoken
from pathlib import Path
from copy import deepcopy
from openai import OpenAI

def generate_id() -> str:
    """
    Generate 20 charecter uuid
    """
    return uuid.uuid4().hex[:20]

def files_in_folder(folder_path: str) -> list[Path]:
    """
    Returns all files present in the given folder_path
    """
    #Try to open path as directory
    directory = Path(folder_path)
    if directory.is_dir():
        #Iterate all entities in directory, return file paths
        return [file for file in directory.iterdir() if file.is_file()]
    raise NotADirectoryError(f"Folder not found: {folder_path}")
    
def pdf_to_text(pdf_path: str, token_budget: int = 80000) -> str:
    """
    Extract text from a PDF, up to the specified token budget.

    Args:
        pdf_path: Path to the PDF file.
        token_budget: Maximum number of tokens to extract (default: 80,000).

    Returns:
        Extracted PDF text within the token budget.
    """
    encoding = tiktoken.get_encoding("cl100k_base")

    text_contents = []
    total_tokens = 0

    with pymupdf.open(pdf_path) as pdf:
        for page_num, page in enumerate(pdf, start=1):
            page_text = page.get_text()

            if not page_text.strip():
                continue

            page_content = f"\n--- PDF PAGE {page_num} ---\n{page_text}"
            page_tokens = len(encoding.encode(page_content))

            # Stop if adding this page exceeds the budget
            if total_tokens + page_tokens > token_budget:
                break

            text_contents.append(page_content)
            total_tokens += page_tokens

    return "\n".join(text_contents)

def read_toml(path: str) -> dict:
    """
    Reads the toml file in path into a dictionary
    """
    with open(path, "rb") as config:
        return tomllib.load(config)

def read_file(file_path: str) -> str:
    """
    Reads the given file into string
    """
    with open(file_path, "r", encoding="utf-8") as file:
        return file.read()

def load_dataset(load_path: str, default_value: dict) -> dict:
    """
    Return dataset file contents or default value.
    """
    load_path = Path(load_path)

    if not load_path.exists() or load_path.stat().st_size == 0:
        return deepcopy(default_value)

    with load_path.open("r", encoding="utf-8") as f:
        dataset = json.load(f)

    return dataset if dataset else deepcopy(default_value)


def log(file_name: str, output: str):
    """
    Logs the contents into the given file
    """
    with open(file_name, "a", encoding="utf-8") as file:
        file.write(f"{output}\n")

def output_to_file(file_name: str, output: str):
    """
    Outputs the contents into the given file
    """
    with open(file_name, "w", encoding="utf-8") as file:
        file.write(f"{output}\n")

def make_client(
    server_url: str,
    api_version: str,
    api_key: str,
) -> OpenAI:
    """
    Tries to create a OpenAI client usign the given information
    """
    try:
        client = OpenAI(base_url = (f"{server_url}/{api_version}"), api_key=api_key, timeout=2400)
        return client
    except Exception:
        pass
    return None

def prompt(
    client: OpenAI,
    model_name: str,
    system_prompt: str,
    output_format: dict,
    input_text: str,
) -> str:
    """
    Prompts the given model on the given server using the given prompts
    """
    try:
        #Prompt the server
        response = client.chat.completions.create(
            model = model_name,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": input_text}
            ],
            response_format = output_format,
            timeout=2400
        )
        #Return the message
        return response.choices[0].message.content
    except Exception:
        return ""

def unload_model(client: OpenAI, instance_id: str) -> dict:
    """
    Unload a model from LLama. Avoids any weirdness with JIT loading and memory.
    """
    try:
        response = client.post(
            "/../api/v1/models/unload",
            cast_to = dict[str, object],
            body={"instance_id": instance_id}
        )
        return response
    except Exception:
        return None