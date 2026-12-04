import json
import time
import requests
import instructor
from openai import OpenAI, AsyncOpenAI
from io_funcs import output_to_file, load_dataset
from ragas.llms import llm_factory
from ragas.embeddings import embedding_factory
from ragas.cache import DiskCacheBackend


cache = {}

def init_cache(cache_file: str):
    """
    load cache from cache file
    """
    global cache
    cache = load_dataset(
        cache_file, {}
    )

def write_cache(cache_file: str):
    """
    output cache to cache file
    """
    output_to_file(cache_file, json.dumps(cache))

def get_cache():
    global cache
    return cache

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
    except Exception as e:
        print(e)
        pass
    return None

def completions(
    cache_uuid: str,
    client: OpenAI,
    model_id: str,
    input_text: str,
) -> str | int:
    """
    Prompts the server for completion
    """
    cache.setdefault(cache_uuid, {})
    if "completions" in cache[cache_uuid]:
        return cache[cache_uuid]["completions"], True
    try:
        #Prompt the server
        response = client.chat.completions.create(
            model = model_id,
            messages=[
                {"role": "user", "content": input_text}
            ]
        )
        cache[cache_uuid]["completions"] = response.model_dump()
        #Return the message
        return response, False
    except Exception as e:
        print(f"Failed completions request: {str(e)}")
        if getattr(e, "status_code", None) in (429, 502):
            return 429, False
    return "", False

def context(
    cache_uuid: str,
    url: str,
    api_key: str,
    input_text: str,
) -> tuple[dict | int, bool]:
    """
    Sends a request to the context API and caches the retrieved contexts.
    """
    cache.setdefault(cache_uuid, {})

    if "context" in cache[cache_uuid]:
        return cache[cache_uuid]["context"], True

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }

    payload = {"query": input_text}

    try:
        response = requests.post(
            f"{url}/v1/context",
            headers=headers,
            json=payload,
            timeout=2400,
        )
        response.raise_for_status()

        result = response.json()

        # Validate response structure
        if not isinstance(result, dict) or not isinstance(result.get("contexts"), list):
            print("Invalid context API response format")
            return "", False

        # Cache the complete response
        cache[cache_uuid]["context"] = result

        return result, False

    except requests.RequestException as e:
        print(f"API request failed: {e}")

        if getattr(e.response, "status_code", None) in (429, 502):
            return 429, False

        return "", False

    except (ValueError, TypeError) as e:
        print(f"Response parsing failed: {e}")
        return "", False


def repeat(func, times = 3, delay = 60):
    for attempt in range(times):
        output, cached = func()
        if not isinstance(output, int):
            return True, cached
        
        if attempt < times - 1:
            time.sleep(delay)
    return False, False

def evaluation_llm_and_embeddings(
    base_url: str,
    api_key: str,
    model_name: str,
    model_embedding: str
):
    try:
        client = OpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=300,
        )

        async_client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=300,
        )

        judge_cache = DiskCacheBackend(
            cache_dir="./cache/judge_cache"
        )

        embedding_cache = DiskCacheBackend(
            cache_dir="./cache/embeddings_cache"
        )

        evaluator_llm = llm_factory(
            model_name,
            client=client,
            cache=judge_cache,
            mode=instructor.Mode.MD_JSON,
            max_tokens=25000,
        )

        evaluator_embeddings = embedding_factory(
            "openai",
            model=model_embedding,
            client=async_client,
            interface="modern",
            cache=embedding_cache,
        )

        return evaluator_llm, evaluator_embeddings

    except Exception as e:
        print(f"Failed to initialize evaluation LLM or embeddings: {e}")
        return None, None