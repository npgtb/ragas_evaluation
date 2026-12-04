import json
import tomllib
from pathlib import Path
from copy import deepcopy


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

def read_toml(path: str) -> dict:
    """
    Reads the toml file in path into a dictionary
    """
    with open(path, "rb") as config:
        return tomllib.load(config)

def output_to_file(file_name: str, output: str, method = "w"):
    """
    Outputs the contents into the given file
    """
    with open(file_name, method, encoding="utf-8") as file:
        file.write(f"{output}\n")
