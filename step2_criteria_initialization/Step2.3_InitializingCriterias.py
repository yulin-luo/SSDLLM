import argparse
import csv
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from flag_embedding import find_most_similar_indices
from utils import (
    extract_dimensions,
    extract_feature,
    extract_set,
    get_captions,
    get_completion,
    load_prompt_from_file,
    load_yaml,
    merge_dimensions,
)


def default_argument_parser():
    parser = argparse.ArgumentParser(description="initialize-criteria")
    parser.add_argument("--dataset-config", default="", help="dataset-config")
    parser.add_argument("--summary-config", default="", help="summary-config")
    parser.add_argument("--llm", default="gpt-3.5-turbo", type=str, help="llm")
    parser.add_argument("--mllm", default="llava1.5-7b", type=str, help="mllm")
    parser.add_argument("--output-root", default="", help="output root")
    return parser


def get_features(
    dimension, captions, main_subject, llm, num_samples_each_round, i, num_sample_rounds
):
    sample_size = min(num_samples_each_round, len(captions))
    caption_samples = "".join(f"[{s}]" for s in random.sample(captions, sample_size))

    get_features_prompt = load_prompt_from_file(
        "step2_criteria_initialization/prompt/2.3a_get_features.txt"
    )
    initialization_prompt = get_features_prompt.format(
        main_subject=main_subject, dimension=dimension, caption_samples=caption_samples
    )

    initialization_response = get_completion(initialization_prompt, llm)
    if initialization_response is None:
        print("Error in LLM response... Continue")
        return None
    suggestions = extract_set(initialization_response).lower()

    summarize_attributes_prompt = load_prompt_from_file(
        "step2_criteria_initialization/prompt/2.3b_summarize_attributes.txt"
    )
    summarize_prompt = summarize_attributes_prompt.format(
        dimension=dimension, Suggestions=suggestions
    )

    summarize_response = get_completion(summarize_prompt, llm)
    if summarize_response is None:
        print("Error in LLM response... Continue")
        return None
    summarized_attributes = extract_dimensions(summarize_response).lower()

    print(
        f"Finding the Attributes for Dimension [{dimension}]. Round: {i + 1} / {num_sample_rounds}."
    )
    print("Unsummarized: ", suggestions)
    print("Summarized: ", summarized_attributes)
    print("\n")

    return extract_feature(summarized_attributes)


def process_dimensions(args):
    dimension, captions, main_subject, num_class, llm, num_sample_rounds, num_samples_each_round = (
        args
    )
    features = []
    for i in range(num_sample_rounds):
        feature_tmp = get_features(
            dimension, captions, main_subject, llm, num_samples_each_round, i, num_sample_rounds
        )
        if feature_tmp is not None:
            features.extend(feature_tmp)

    features_str = ", ".join(features).strip()
    print(
        f"The Unsummarized Criteria Initialized for {dimension}:",
        features_str,
        "\nLength:",
        len(features),
        "\n",
    )

    summarize_attributes_prompt = load_prompt_from_file(
        "step2_criteria_initialization/prompt/2.3b_summarize_attributes.txt"
    )
    summarize_prompt = summarize_attributes_prompt.format(
        dimension=dimension, Suggestions=features_str
    )

    if num_class != 0:
        summarize_prompt += (
            f" I require that the number of final summarized attributes should be equal to {num_class} strictly!!"
        )

    summarize_response = get_completion(summarize_prompt, llm)
    if summarize_response is None:
        print(
            f"Warning: attribute summarization failed for [{dimension}]; falling back to deduplicated raw features."
        )
        final_features = list(dict.fromkeys(features))
    else:
        extracted = extract_dimensions(summarize_response).lower().strip()
        final_features = [f.strip() for f in extracted.split(",") if f.strip()] or list(
            dict.fromkeys(features)
        )

    print(main_subject)
    print(
        f"\nThe Summarized Criteria Initialized for {dimension}: ",
        ", ".join(final_features),
        "\nLength:",
        len(final_features),
        "\n",
    )

    return {"dimension": dimension, "features": final_features}


def main():
    args = default_argument_parser().parse_args()

    dataset_cfg = load_yaml(args.dataset_config)
    summary_cfg = load_yaml(args.summary_config)

    task_name = dataset_cfg["task_name"]
    if task_name == "ictc":
        main_subject_list = [dataset_cfg["dataset_name"]]
    elif task_name in ["slice_discovery", "subpopulation_shift"]:
        main_subject_list = dataset_cfg["class_list"]
    else:
        raise ValueError(f"Unsupported task_name: {task_name!r}")

    for main_subject in main_subject_list:
        captions_root = os.path.dirname(
            dataset_cfg["caption_csv"].format(mllm_name=args.mllm, class_name=main_subject)
        )
        output_root = args.output_root
        if task_name in ["slice_discovery", "subpopulation_shift"]:
            output_root = os.path.join(output_root, dataset_cfg["dataset_name"])
        captions, attributes_list = get_captions(main_subject, captions_root, True)
        print("Dataset is loaded. # of samples = %d" % len(captions))

        num_sample_rounds_1 = summary_cfg["num_sample_rounds_1"]
        num_samples_each_round_1 = summary_cfg["num_samples_each_round_1"]
        num_sample_rounds_2 = summary_cfg["num_sample_rounds_2"]
        num_samples_each_round_2 = summary_cfg["num_samples_each_round_2"]
        thresh = summary_cfg["ci_thresh_2"]

        num_refining_rounds = summary_cfg["num_refining_rounds"]
        num_testing = summary_cfg["num_testing"]
        num_suggestions = summary_cfg["num_suggestions"]
        num_class = dataset_cfg["num_class"]

        output_dir = os.path.join(
            output_root,
            main_subject,
            args.llm,
            args.mllm,
            f"dim-{num_sample_rounds_1}-{num_samples_each_round_1}_"
            f"attribute-{num_sample_rounds_2}-{num_samples_each_round_2}_"
            f"refine-{num_refining_rounds}-{num_testing}-{num_suggestions}",
        )

        dimensions_str = ""
        with open(
            os.path.join(output_dir, "%s_selected_summarized_final_dimensions.csv" % main_subject),
            "r",
            encoding="utf-8",
        ) as f:
            reader = csv.reader(f)
            for row in reader:
                dimensions_str = ",".join(row)
                print(dimensions_str)
        dimensions = [d.strip() for d in dimensions_str.split(",") if d.strip()]
        print("Initial Criteria:", dimensions)
        n_dim = len(dimensions)

        tasks = list(
            zip(
                dimensions,
                n_dim * [captions],
                n_dim * [main_subject],
                n_dim * [num_class],
                n_dim * [args.llm],
                n_dim * [num_sample_rounds_2],
                n_dim * [num_samples_each_round_2],
            )
        )
        with ThreadPoolExecutor(max_workers=max(1, n_dim)) as executor:
            records = list(executor.map(process_dimensions, tasks))

        result = {record["dimension"]: record["features"] for record in records}
        merged_results = merge_dimensions(result, thresh)
        print("Merged Results:", merged_results)

        out_json_path = os.path.join(output_dir, "%s_criteria_unrefined.json" % main_subject)
        with open(out_json_path, "w", encoding="utf-8") as f:
            json.dump(merged_results, f, indent=4)
        print("\nAll Results:", result)

        if task_name == "ictc" and merged_results:
            expected_list = [expected.replace("_", " ") for expected in attributes_list]
            for _, attr_list in merged_results.items():
                if not attr_list:
                    continue
                most_idx_list, _ = find_most_similar_indices(attr_list, expected_list)
                print(expected_list)
                for ours_topic, most_idx in zip(attr_list, most_idx_list):
                    print(f"{ours_topic} - {expected_list[most_idx]}")


if __name__ == "__main__":
    main()
