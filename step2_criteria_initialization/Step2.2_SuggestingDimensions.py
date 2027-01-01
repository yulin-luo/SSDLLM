import argparse
import csv
import os
import random
import numpy as np
from flag_embedding import find_most_similar_indices
from utils import (
    copy_file,
    extract_dimensions,
    get_captions,
    get_completion,
    get_elements_over_count,
    load_prompt_from_file,
    load_yaml,
)


def default_argument_parser():
    parser = argparse.ArgumentParser(description="suggest-dimensions")
    parser.add_argument("--dataset-config", default="", help="dataset-config")
    parser.add_argument("--summary-config", default="", help="summary-config")
    parser.add_argument("--llm", default="gpt-3.5-turbo", type=str, help="llm")
    parser.add_argument("--mllm", default="llava1.5-7b", type=str, help="mllm")
    parser.add_argument("--output-root", default="", help="output root")
    return parser


def main():
    args = default_argument_parser().parse_args()

    get_dimension_prompt = load_prompt_from_file(
        "step2_criteria_initialization/prompt/2.2a_get_dimension.txt"
    )
    summarize_dimension_prompt = load_prompt_from_file(
        "step2_criteria_initialization/prompt/2.2b_summarize_dimension.txt"
    )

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
        captions = get_captions(main_subject, captions_root)
        print("Dataset is loaded. # of samples = %d" % len(captions))

        num_sample_rounds_1 = summary_cfg["num_sample_rounds_1"]
        num_samples_each_round_1 = summary_cfg["num_samples_each_round_1"]
        thresh = summary_cfg["ci_thresh_1"]
        num_sample_rounds_2 = summary_cfg["num_sample_rounds_2"]
        num_samples_each_round_2 = summary_cfg["num_samples_each_round_2"]
        num_refining_rounds = summary_cfg["num_refining_rounds"]
        num_testing = summary_cfg["num_testing"]
        num_suggestions = summary_cfg["num_suggestions"]

        num_of_selection_threshold = int(num_sample_rounds_1 * thresh)

        output_dir = os.path.join(
            output_root,
            main_subject,
            args.llm,
            args.mllm,
            f"dim-{num_sample_rounds_1}-{num_samples_each_round_1}_"
            f"attribute-{num_sample_rounds_2}-{num_samples_each_round_2}_"
            f"refine-{num_refining_rounds}-{num_testing}-{num_suggestions}",
        )
        os.makedirs(output_dir, exist_ok=True)
        cfg_dir = os.path.join(output_dir, "cfg")
        os.makedirs(cfg_dir, exist_ok=True)

        copy_file(args.dataset_config, cfg_dir)
        copy_file(args.summary_config, cfg_dir)

        dimensions_raw = []
        sample_size = min(num_samples_each_round_1, len(captions))
        for i in range(num_sample_rounds_1):
            caption_samples_all = random.sample(captions, sample_size)
            caption_samples = "".join(f"[{sample}]" for sample in caption_samples_all)

            subject_arg = "dimensions" if task_name == "ictc" else main_subject
            prompt = get_dimension_prompt.format(
                batch_size=sample_size, main_subject=subject_arg, caption_samples=caption_samples
            )

            print(
                f"Finding the Dimensions. Round: {i + 1} / {num_sample_rounds_1}. Getting Responses from LLM..."
            )
            dimension_response = get_completion(prompt, args.llm)
            if dimension_response is None:
                print("Error in LLM response... Continue")
                continue

            suggestions = extract_dimensions(dimension_response).lower()
            print("Dimensions Suggested:", suggestions, "\n")
            dimensions_raw.extend(d.strip() for d in suggestions.split(",") if d.strip())

        dimensions_joined = ", ".join(dimensions_raw)
        print("The Dimensions Suggested:", dimensions_joined, "Length:", len(dimensions_raw))

        np.savetxt(
            os.path.join(output_dir, main_subject + "_suggested_dimensions.csv"),
            [dimensions_joined],
            fmt="%s",
        )

        selected_list = get_elements_over_count(dimensions_raw, num_of_selection_threshold)
        if not selected_list:
            selected_list = list(dict.fromkeys(dimensions_raw))
        dimensions_selected = ", ".join(selected_list)
        print("Here are the dimensions suggested after majority counting:", dimensions_selected)

        summarize_prompt = summarize_dimension_prompt.format(dimensions=dimensions_selected)
        summarized_response = get_completion(summarize_prompt, args.llm)
        if summarized_response is None:
            print("Warning: dimension summarization failed; falling back to majority-selected dimensions.")
            summarized_dimensions = dimensions_selected
        else:
            summarized_dimensions = extract_dimensions(summarized_response).lower()
            if not summarized_dimensions:
                summarized_dimensions = dimensions_selected

        print("Unsummarized:", dimensions_selected)
        print("Summarized:", summarized_dimensions)

        np.savetxt(
            os.path.join(output_dir, main_subject + "_selected_dimensions.csv"),
            [dimensions_selected],
            fmt="%s",
        )
        np.savetxt(
            os.path.join(output_dir, main_subject + "_selected_summarized_dimensions.csv"),
            [summarized_dimensions],
            fmt="%s",
        )

        if task_name == "ictc":
            summarized_list = [d.strip() for d in summarized_dimensions.split(",") if d.strip()]
            if main_subject in ["cifar10", "stl10", "cifar100"]:
                expected_list = ["object"]
            elif main_subject in ["ppmi"]:
                expected_list = ["musical instrument"]
            else:
                expected_list = [main_subject]

            most_idx_list, _ = find_most_similar_indices(expected_list, summarized_list)
            for topic, most_idx in zip(expected_list, most_idx_list):
                print(f"{topic}-{summarized_list[most_idx]}")
                final_topic = summarized_list[most_idx]
                np.savetxt(
                    os.path.join(
                        output_dir, main_subject + "_selected_summarized_final_dimensions.csv"
                    ),
                    [final_topic],
                    fmt="%s",
                )
        elif task_name in ["slice_discovery", "subpopulation_shift"]:
            np.savetxt(
                os.path.join(
                    output_dir, main_subject + "_selected_summarized_final_dimensions.csv"
                ),
                [summarized_dimensions],
                fmt="%s",
            )


if __name__ == "__main__":
    main()
