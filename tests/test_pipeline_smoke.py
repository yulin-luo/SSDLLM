import ast
import csv
import importlib.util
import json
import sys
from pathlib import Path
from unittest import mock
import pandas as pd
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import utils


def _load_module(name, rel_path):
    path = REPO_ROOT / rel_path
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_get_client_supports_arbitrary_models_and_env(monkeypatch):
    utils._CLIENT_CACHE.clear()
    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.delenv("OPENAI_BASE_URL", raising=False)

    client_4o = utils.get_client("gpt-4o-mini")
    client_cached = utils.get_client("gpt-4o")
    assert client_4o is client_cached

    monkeypatch.setenv("OPENAI_BASE_URL", "https://example.invalid/v1")
    client_custom = utils.get_client("custom-model")
    assert client_custom is not client_4o
    assert "example.invalid" in str(client_custom.base_url)


def test_get_client_requires_api_key(monkeypatch):
    utils._CLIENT_CACHE.clear()
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_API_KEY_GPT_4O_MINI", raising=False)
    with pytest.raises(ValueError, match="OPENAI_API_KEY"):
        utils.get_client("gpt-4o-mini")


def test_parse_json_response_handles_fences_and_apostrophes():
    fenced = """```json
    {"missing": ["dog's toy"], "hallucination": []}
    ```"""
    assert utils.parse_json_response(fenced) == {
        "missing": ["dog's toy"],
        "hallucination": [],
    }
    single_quoted = "{'redundant': ['indoor_scene']}"
    assert utils.parse_json_response(single_quoted) == {"redundant": ["indoor_scene"]}
    assert utils.parse_json_response(None) is None
    assert utils.parse_json_response("not json at all") is None


def test_merge_dimensions_guards_empty_attribute_lists():
    merged = utils.merge_dimensions(
        {"action": ["running", "sitting"], "empty": [], "activity": ["running", "jumping"]},
        thresh=0.3,
    )
    assert "empty" in merged
    assert set(merged["action"]) == {"running", "sitting", "jumping"}


def test_extraction_helpers_handle_none():
    assert utils.extraction(None) == ""
    assert utils.extract_dimensions(None) == ""
    assert utils.extract_set(None) == ""
    assert utils.extract_feature("") == []


def test_flag_embedding_is_lazy_and_handles_single_candidate(monkeypatch):
    fe = _load_module("flag_embedding_test", "step2_criteria_initialization/flag_embedding.py")
    assert fe._MODEL is None  # Must not load FlagModel at import time

    import numpy as np

    fake_vecs = {
        "mood": np.array([1.0, 0.0]),
        "emotion": np.array([0.9, 0.1]),
    }
    monkeypatch.setattr(fe, "get_embedding", lambda text: fake_vecs[text])
    most, second = fe.find_most_similar_indices(["mood"], ["emotion"])
    assert most == [0]
    assert second == [0]


def test_step2_1_convert_csv_to_json(tmp_path):
    step21 = _load_module("step21_test", "step2_criteria_initialization/Step2.1_PreprocessData.py")
    csv_path = tmp_path / "mood.csv"
    json_path = tmp_path / "mood.json"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["mood", "img_name", "caption"])
        writer.writeheader()
        writer.writerow({"mood": "joyful", "img_name": "a/b.jpg", "caption": "A smiling child."})

    step21.convert_csv_to_json("mood", str(csv_path), str(json_path))
    data = json.loads(json_path.read_text(encoding="utf-8"))
    assert data == {"mood": {"joyful": {"a-b.jpg": "A smiling child."}}}


def test_step3_refine_guards_none_and_empty_improved_content(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    step3 = _load_module("step3_test", "step3_criteria_refinement/Step3_RefiningCriterias.py")

    monkeypatch.setattr(step3, "get_completion", lambda *a, **kw: None)
    assert step3.refine("action", ["sitting"], ["sitting", "walking"], "cap", "gpt-4o-mini", 1) == [
        "sitting"
    ]

    monkeypatch.setattr(step3, "get_completion", lambda *a, **kw: '{"missing": []}')
    assert step3.refine("action", ["sitting"], ["sitting", "walking"], "cap", "gpt-4o-mini", 1) == [
        "sitting"
    ]

    responses = iter(['```json\n{"missing": ["dog_running"]}\n```', "{Yes}"])
    monkeypatch.setattr(step3, "get_completion", lambda *a, **kw: next(responses))
    updated = step3.refine("action", ["sitting"], ["sitting", "running"], "cap", "gpt-4o-mini", 1)
    assert "dog running" in updated


def test_step3_refine_prunes_redundant_attributes(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    step3 = _load_module("step3_redundant_test", "step3_criteria_refinement/Step3_RefiningCriterias.py")

    responses = iter(['{"redundant": ["sedentary"]}', "{Yes}"])
    monkeypatch.setattr(step3, "get_completion", lambda *a, **kw: next(responses))
    updated = step3.refine(
        "activity",
        ["sitting", "resting", "running"],
        ["sitting", "resting", "sitting"],
        "a dog resting on a sofa",
        "gpt-4o-mini",
        1,
    )
    assert "running" in updated
    assert "sedentary" in updated
    assert "sitting" not in updated
    assert "resting" not in updated


def test_step3_refine_majority_votes_when_num_suggestions_gt_one(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    step3 = _load_module("step3_vote_test", "step3_criteria_refinement/Step3_RefiningCriterias.py")

    responses = iter([
        '{"missing": ["jumping"]}',
        '{"missing": ["sleeping"]}',
        '{"missing": ["jumping"]}',
        "{Yes}",
    ])
    monkeypatch.setattr(step3, "get_completion", lambda *a, **kw: next(responses))
    updated = step3.refine(
        "activity",
        ["sitting", "running"],
        ["sitting", "running"],
        "a dog jumping over a fence",
        "gpt-4o-mini",
        3,
    )
    assert "jumping" in updated
    assert "sleeping" not in updated


def test_step4_identity_leaf_has_bounded_retries(monkeypatch, tmp_path):
    monkeypatch.chdir(REPO_ROOT)
    step4 = _load_module("step4_test", "step4_image_assignment/Step4_Assigning.py")
    monkeypatch.setattr(step4.time, "sleep", lambda _: None)
    monkeypatch.setattr(step4, "MAX_ASSIGN_RETRIES", 2)

    calls = {"count": 0}

    def fail_completion(*args, **kwargs):
        calls["count"] += 1
        return None

    monkeypatch.setattr(step4, "get_completion", fail_completion)
    assert step4.identity_leaf(("a dog sitting", ["sitting", "running"], "action", "gpt-4o-mini")) == "unknown"
    assert calls["count"] == 2

    monkeypatch.setattr(step4, "get_completion", lambda *a, **kw: "{sitting}")
    rec = {"n_label": "dog", "img_name": "img1", "caption": "a dog sitting", "attr": {}}
    out = step4.process_caption((rec, ["action"], [["sitting", "running"]], str(tmp_path), "dog", "gpt-4o-mini"))
    assert out["attr"] == {"action": "sitting"}
    assert (tmp_path / "dog" / "img1.txt").exists()


def test_infer_batch_no_deprecated_imp_and_chunking():
    src = (REPO_ROOT / "step1_image_caption/llava1.5/infer_batch.py").read_text(encoding="utf-8")
    tree = ast.parse(src)
    imported = {
        alias.name
        for node in ast.walk(tree)
        if isinstance(node, ast.Import)
        for alias in node.names
    }
    assert "imp" not in imported

    # Verify chunking logic without importing transformers/torch
    ns = {"math": __import__("math")}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and node.name == "get_df_chunk":
            exec(compile(ast.Module(body=[node], type_ignores=[]), "infer_batch.py", "exec"), ns)
    df = pd.DataFrame({"filename": [f"{i}.jpg" for i in range(5)]})
    chunk0, start0 = ns["get_df_chunk"](df, 2, 0)
    chunk1, start1 = ns["get_df_chunk"](df, 2, 1)
    assert start0 == 0 and len(chunk0) == 3
    assert start1 == 3 and len(chunk1) == 2
