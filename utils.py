import ast
import json
import os
import re
import shutil
import time
import numpy as np
import yaml

_CLIENT_CACHE = {}


def get_client(model="gpt-3.5-turbo"):
    """Return a cached OpenAI-compatible client configured via environment variables.

    Environment variables:
      - OPENAI_API_KEY: required API key (can also be overridden per-model with
        OPENAI_API_KEY_<NORMALIZED_MODEL>, e.g. OPENAI_API_KEY_GPT_4O_MINI).
      - OPENAI_BASE_URL: optional custom API base URL for OpenAI-compatible endpoints.
    """
    normalized = re.sub(r"[^A-Za-z0-9]+", "_", str(model)).upper().strip("_")
    api_key = os.getenv(f"OPENAI_API_KEY_{normalized}") or os.getenv("OPENAI_API_KEY", "")
    base_url = os.getenv(f"OPENAI_BASE_URL_{normalized}") or os.getenv("OPENAI_BASE_URL", "")

    if not api_key:
        raise ValueError(
            "OpenAI API key is not set. Please export OPENAI_API_KEY before running SSD-LLM "
            "(optionally set OPENAI_BASE_URL for OpenAI-compatible endpoints)."
        )

    cache_key = (api_key, base_url)
    client = _CLIENT_CACHE.get(cache_key)
    if client is None:
        kwargs = {"api_key": api_key}
        if base_url:
            kwargs["base_url"] = base_url
        from openai import OpenAI
        client = OpenAI(**kwargs)
        _CLIENT_CACHE[cache_key] = client
    return client


def get_captions(main_subject, captions_root, return_attribute=False):
    json_path = os.path.join(captions_root, main_subject + ".json")
    print("\nLoaded from %s" % json_path)
    with open(json_path, "r", encoding="utf-8") as read_file:
        raw = json.load(read_file)
        raw = raw[main_subject]
    captions = []
    for _, captions_obj in raw.items():
        for caption in captions_obj.values():
            captions.append(caption)
    attributes = list(raw.keys())
    if return_attribute:
        return captions, attributes
    return captions


def get_completion(prompt, model="gpt-3.5-turbo", max_retries=3, retry_delay=2.0, temperature=0):
    """Query the chat completion API with bounded exponential backoff retries."""
    client = get_client(model)
    messages = [{"role": "user", "content": prompt}]
    last_error = None
    for attempt in range(max_retries):
        try:
            response = client.chat.completions.create(
                model=model,
                messages=messages,
                temperature=temperature,
            )
            return response.choices[0].message.content
        except Exception as e:
            last_error = e
            print(f"[get_completion] attempt {attempt + 1}/{max_retries} failed: {e}")
            if attempt + 1 < max_retries:
                time.sleep(retry_delay * (2 ** attempt))
    print(f"[get_completion] exhausted {max_retries} attempts: {last_error}")
    return None


def parse_json_response(raw_text):
    """Parse a JSON or Python-dict response from an LLM, stripping Markdown fences safely."""
    if not raw_text:
        return None
    text = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)\s*```", text, flags=re.IGNORECASE)
    if fence_match:
        text = fence_match.group(1).strip()

    brace_start = text.find("{")
    brace_end = text.rfind("}")
    if brace_start != -1 and brace_end != -1 and brace_end > brace_start:
        candidate = text[brace_start : brace_end + 1]
    else:
        candidate = text

    try:
        return json.loads(candidate)
    except json.JSONDecodeError:
        pass

    try:
        parsed = ast.literal_eval(candidate)
        if isinstance(parsed, dict):
            return parsed
    except (ValueError, SyntaxError):
        pass

    return None


def extraction(completion):
    if not completion:
        return ""
    completion = completion.split("{")[-1]
    completion = completion.split("}")[0]
    return completion.strip()


def extract_dimensions(completion):
    if not completion:
        return ""
    completion = completion.split("{")[-1]
    completion = completion.split("}")[0]
    completion = completion.split(":")[-1]
    completion = completion.split("[")[-1]
    completion = completion.split("]")[0]
    completion = completion.replace("'", "").replace('"', "")
    return completion.strip()


def extract_set(criteria):
    if not criteria:
        return ""
    extracted = criteria.split("[")[-1]
    extracted = extracted.split("]")[0]
    return extracted.strip()


def extract_criteria(criteria_str):
    if not criteria_str:
        return ""
    criteria = ""
    items = criteria_str.split(",")
    while len(items) > 0:
        point = items[0]
        if items.count(point) >= 12:
            criteria += point + ","
        items = [i for i in items if i != point]
    return criteria


def get_elements_over_count(lst, n):
    result = []
    counts = {}

    for elem in lst:
        cleaned = elem.strip() if isinstance(elem, str) else elem
        if cleaned == "":
            continue
        counts[cleaned] = counts.get(cleaned, 0) + 1

    for elem, count in counts.items():
        if count > n:
            result.append(elem)

    return result


def extract_feature(feature_str):
    if not feature_str:
        return []
    features = []
    feature_str = feature_str.split(":")[-1]
    for f in feature_str.split(","):
        cleaned = f.replace("'", "").replace('"', "").strip()
        if cleaned:
            features.append(cleaned)
    return features


def merge_dimensions(data, thresh):
    new_dict = {}
    keys = list(data.keys())
    n = len(keys)
    merged = set()

    for i in range(n):
        key1 = keys[i]
        if key1 in merged:
            continue

        current_attrs = set(data[key1])

        for j in range(i + 1, n):
            key2 = keys[j]
            if key2 in merged:
                continue

            attrs1 = set(data[key1])
            attrs2 = set(data[key2])
            min_size = min(len(attrs1), len(attrs2))
            if min_size == 0:
                continue
            intersection = attrs1.intersection(attrs2)

            if len(intersection) / min_size > thresh:
                current_attrs.update(attrs2)
                merged.add(key2)

        new_dict[key1] = list(current_attrs)

    for key in keys:
        if key not in merged and key not in new_dict:
            new_dict[key] = list(data[key])

    return new_dict


def load_yaml(file_path):
    """Load a YAML file and return the content as a Python dictionary."""
    with open(file_path, "r", encoding="utf-8") as file:
        try:
            return yaml.safe_load(file)
        except yaml.YAMLError as exc:
            print(f"Error reading YAML file: {exc}")
            return None


def load_prompt_from_file(filepath):
    """Read a prompt template from a UTF-8 text file."""
    with open(filepath, "r", encoding="utf-8") as file:
        return file.read().strip()


def save_dict_to_yaml(data, output_dir, filename="output.yaml"):
    """Save a dictionary to a YAML file at the specified path."""
    os.makedirs(output_dir, exist_ok=True)
    file_path = os.path.join(output_dir, filename)
    with open(file_path, "w", encoding="utf-8") as yaml_file:
        yaml.dump(data, yaml_file, default_flow_style=False, allow_unicode=True)
    print(f"Config file has been saved in {file_path}")


def copy_file(source_file, destination_dir):
    """Copy a file to the specified directory, creating the directory if needed."""
    os.makedirs(destination_dir, exist_ok=True)
    destination_file = os.path.join(destination_dir, os.path.basename(source_file))
    try:
        shutil.copy2(source_file, destination_file)
        print(f"Config file has been saved in: {destination_file}")
    except FileNotFoundError:
        print(f"File Not Found Error: {source_file}")
    except Exception as e:
        print(f"Error when copying file: {e}")
