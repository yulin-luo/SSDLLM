import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor
from utils import (
    extraction,
    get_captions,
    get_completion,
    load_prompt_from_file,
    load_yaml,
)

num_testing = 1
MAX_ASSIGN_RETRIES = 5


def default_argument_parser():
    parser = argparse.ArgumentParser(description="assign-subpopulations")
    parser.add_argument("--dataset-config", default="", help="dataset-config")
    parser.add_argument("--summary-config", default="", help="summary-config")
    parser.add_argument("--llm", default="gpt-3.5-turbo", type=str, help="llm")
    parser.add_argument("--mllm", default="llava1.5-7b", type=str, help="mllm")
    parser.add_argument("--output-root", default="", help="output root")
    return parser


def identity_leaf(args):
    caption, features, dimension, llm = args
    identity_leaf_prompt = load_prompt_from_file("step4_image_assignment/prompt/4_identity_leaf.txt")
    testing_prompt = identity_leaf_prompt.format(
        caption=caption, features=",".join(features), dimension=dimension
    )

    classification_results = []
    for _ in range(num_testing):
        result = None
        for attempt in range(MAX_ASSIGN_RETRIES):
            result = get_completion(testing_prompt, llm)
            if result is not None:
                break
            wait_s = min(2 ** attempt, 16)
            print(
                f"[identity_leaf] dimension={dimension} retry {attempt + 1}/{MAX_ASSIGN_RETRIES} in {wait_s}s"
            )
            time.sleep(wait_s)
        if result is None:
            classification_results.append("unknown")
        else:
            extracted = extraction(result)
            classification_results.append(extracted if extracted else "unknown")

    freqs = {x: classification_results.count(x) for x in set(classification_results)}
    return max(freqs, key=freqs.get)


def process_caption(args, executor=None):
    caption_obj, dimensions, features, out_path, main_subject, llm = args
    n_path = os.path.join(out_path, caption_obj["n_label"])
    cap_file = os.path.join(n_path, caption_obj["img_name"] + ".txt")

    if os.path.exists(cap_file):
        return caption_obj

    caption = caption_obj["caption"]
    n_dim = len(dimensions)
    tasks = list(zip([caption] * n_dim, features, dimensions, [llm] * n_dim))

    if executor is not None:
        assignments = list(executor.map(identity_leaf, tasks))
    else:
        with ThreadPoolExecutor(max_workers=max(1, n_dim)) as local_executor:
            assignments = list(local_executor.map(identity_leaf, tasks))

    for i in range(n_dim):
        caption_obj["attr"][dimensions[i]] = assignments[i]

    os.makedirs(n_path, exist_ok=True)
    with open(cap_file, "w", encoding="utf-8") as f:
        json.dump(caption_obj, f)
    print(caption_obj)
    return caption_obj


def main():
    args = default_argument_parser().parse_args()

    dataset_cfg = load_yaml(args.dataset_config)
    summary_cfg = load_yaml(args.summary_config)

    task_name = dataset_cfg["task_name"]
    dataset_name = dataset_cfg["dataset_name"]
    if task_name == "ictc":
        main_subject_list = [dataset_name]
    elif task_name in ["slice_discovery", "subpopulation_shift"]:
        main_subject_list = dataset_cfg["class_list"]
    else:
        raise ValueError(f"Unsupported task_name: {task_name!r}")

    for main_subject in main_subject_list:
        captions_root = os.path.dirname(
            dataset_cfg["caption_csv"].format(mllm_name=args.mllm, class_name=main_subject)
        )
        if task_name in ["slice_discovery", "subpopulation_shift"]:
            output_root = os.path.join(args.output_root, dataset_name)
        else:
            output_root = args.output_root
        captions = get_captions(main_subject, captions_root)
        print("Dataset is loaded. # of samples = %d" % len(captions))

        num_sample_rounds_1 = summary_cfg["num_sample_rounds_1"]
        num_samples_each_round_1 = summary_cfg["num_samples_each_round_1"]
        num_sample_rounds_2 = summary_cfg["num_sample_rounds_2"]
        num_samples_each_round_2 = summary_cfg["num_samples_each_round_2"]

        num_refining_rounds = summary_cfg["num_refining_rounds"]
        num_testing_cfg = summary_cfg["num_testing"]
        num_suggestions = summary_cfg["num_suggestions"]

        output_dir = os.path.join(
            output_root,
            main_subject,
            args.llm,
            args.mllm,
            f"dim-{num_sample_rounds_1}-{num_samples_each_round_1}_"
            f"attribute-{num_sample_rounds_2}-{num_samples_each_round_2}_"
            f"refine-{num_refining_rounds}-{num_testing_cfg}-{num_suggestions}",
        )

        with open(os.path.join(captions_root, main_subject + ".json"), "r", encoding="utf-8") as f:
            raw_captions = json.load(f)[main_subject]

        caption_records = []
        for n_label, label_captions in raw_captions.items():
            for img_name, caption in label_captions.items():
                caption_records.append(
                    {"n_label": n_label, "img_name": img_name, "caption": caption, "attr": {}}
                )

        criteria_path = os.path.join(output_dir, "%s_criteria.json" % main_subject)
        with open(criteria_path, "r", encoding="utf-8") as f:
            json_obj = json.load(f)
        dimensions = list(json_obj.keys())
        features = list(json_obj.values())

        n = len(caption_records)
        n_dim = len(dimensions)
        print("Found %d captions, selected %d captions, found %d dimension" % (n, n, n_dim))

        random.shuffle(caption_records)

        assign_dir = os.path.join(output_dir, "assign")
        results = []
        with ThreadPoolExecutor(max_workers=max(1, n_dim)) as executor:
            for i, caption_record in enumerate(caption_records):
                print(
                    f"Assigning [{main_subject}] | [{dataset_name}]... Round: {i + 1} / {n}. Getting Responses from LLM..."
                )
                result = process_caption(
                    (caption_record, dimensions, features, assign_dir, main_subject, args.llm),
                    executor=executor,
                )
                results.append(result)
                print("\n")

        print(f"Finished assigning {len(results)} captions.")


if __name__ == "__main__":
    main()
