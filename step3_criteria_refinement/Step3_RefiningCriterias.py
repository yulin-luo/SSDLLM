import argparse
import json
import os
import random
from concurrent.futures import ThreadPoolExecutor
from utils import (
    extract_dimensions,
    extraction,
    get_captions,
    get_completion,
    load_prompt_from_file,
    load_yaml,
    parse_json_response,
)


def default_argument_parser():
    parser = argparse.ArgumentParser(description="refine-criteria")
    parser.add_argument("--dataset-config", default="", help="dataset-config")
    parser.add_argument("--summary-config", default="", help="summary-config")
    parser.add_argument("--llm", default="gpt-3.5-turbo", type=str, help="llm")
    parser.add_argument("--mllm", default="llava1.5-7b", type=str, help="mllm")
    parser.add_argument("--output-root", default="", help="output root")
    return parser


def validate_new_keywords(criterion, add_keywords, llm):
    validation_prompt = load_prompt_from_file("step3_criteria_refinement/prompt/3c_validation.txt")
    prompt = validation_prompt.format(criteria=criterion, new_attribute=add_keywords)

    response = get_completion(prompt, llm)
    if response is None:
        return "No"
    return extraction(response)


def refine(dimension, features, test_results, sample, llm, num_suggestions=1):
    criteria = dimension + ": " + ", ".join(features)
    test_results_str = ", ".join(test_results)

    refinement_prompt = load_prompt_from_file("step3_criteria_refinement/prompt/3b_refinement.txt")
    prompt = refinement_prompt.format(
        sample=sample, criteria=criteria, test_results=test_results_str
    )

    n_rounds = max(1, int(num_suggestions))
    votes = []
    for _ in range(n_rounds):
        raw_response = get_completion(prompt, llm)
        if raw_response is None:
            print(f"Warning: refinement LLM call returned None for dimension [{dimension}]; skipping.")
            continue

        print(f"Refinement_Result: {raw_response}")
        parsed = parse_json_response(raw_response)
        if not isinstance(parsed, dict):
            print(
                f"Warning: could not parse refinement JSON for dimension [{dimension}]; skipping."
            )
            continue

        for failure_pattern, improved_content in parsed.items():
            pattern = str(failure_pattern).lower()
            if isinstance(improved_content, str):
                improved_items = [improved_content.strip()] if improved_content.strip() else []
            elif isinstance(improved_content, list):
                improved_items = [str(item).strip() for item in improved_content if str(item).strip()]
            else:
                improved_items = []
            candidate = improved_items[0].replace("_", " ") if improved_items else ""
            votes.append((pattern, candidate))

    if not votes:
        return features

    if n_rounds > 1:
        counts = {}
        for vote in votes:
            counts[vote] = counts.get(vote, 0) + 1
        selected_actions = [max(counts, key=counts.get)]
    else:
        selected_actions = votes

    for pattern, add_keywords in selected_actions:
        if pattern in ("hallucination", "hard_case") and not add_keywords:
            print(f"failure_pattern: {pattern}")
        elif pattern in ("redundant", "missing"):
            if not add_keywords:
                print(
                    f"failure_pattern: {pattern} returned empty improved_content; skipping."
                )
                continue
            print(
                f"failure_pattern: {pattern}, test_results: {test_results_str}, candidate: {add_keywords}"
            )
            criteria_str = dimension + ": " + ", ".join(features)
            indi = validate_new_keywords(criteria_str, add_keywords, llm)
            if indi.lower() == "yes":
                if pattern == "redundant":
                    redundant_set = {
                        str(item).strip().lower()
                        for item in test_results
                        if str(item).strip()
                    }
                    pruned = [
                        feat
                        for feat in features
                        if feat.strip().lower() not in redundant_set
                    ]
                    if add_keywords.lower() not in {f.strip().lower() for f in pruned}:
                        pruned.append(add_keywords)
                    features = pruned
                    print(
                        f"Pruned redundant attributes {sorted(redundant_set)} and unified into '{add_keywords}'"
                    )
                else:
                    if add_keywords.lower() not in {f.strip().lower() for f in features}:
                        features.append(add_keywords)
                        print(add_keywords + " is added to the criteria")
            else:
                print(
                    f"After evaluation, new keyword {add_keywords} is not reasonable enough, so is not added to the criteria"
                )
        else:
            print(f"failure_pattern: {pattern} that cannot be handled")

    return features


def process_dimensions(args):
    sample_1, dimension, features, llm, num_suggestions, num_testing = args
    features = list(features)

    testing_prompt = load_prompt_from_file("step3_criteria_refinement/prompt/3a_testing.txt")
    prompt = testing_prompt.format(dimension=dimension, sample=sample_1, features=",".join(features))

    test_results = []
    for _ in range(num_testing):
        result = get_completion(prompt, llm)
        if result is None:
            continue
        extracted = extraction(result)
        if extracted:
            test_results.append(extracted)

    if not test_results:
        print(f"Warning: no valid testing responses for dimension [{dimension}]; keeping criteria.")
        return features

    print(f"dimension: {dimension}, test_result: {test_results}")
    if test_results.count(test_results[0]) == len(test_results):
        print("All classification results are consistent")
        if test_results[0] not in features:
            features.append(test_results[0])
    else:
        print("Classification results are inconsistent")
        features = refine(
            dimension=dimension,
            features=features,
            test_results=test_results,
            sample=sample_1,
            llm=llm,
            num_suggestions=num_suggestions,
        )

    return features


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
        if task_name in ["slice_discovery", "subpopulation_shift"]:
            output_root = os.path.join(args.output_root, dataset_cfg["dataset_name"])
        else:
            output_root = args.output_root
        captions = get_captions(main_subject, captions_root)
        print("Dataset is loaded. # of samples = %d" % len(captions))

        num_sample_rounds_1 = summary_cfg["num_sample_rounds_1"]
        num_samples_each_round_1 = summary_cfg["num_samples_each_round_1"]
        num_sample_rounds_2 = summary_cfg["num_sample_rounds_2"]
        num_samples_each_round_2 = summary_cfg["num_samples_each_round_2"]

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

        unrefined_path = os.path.join(output_dir, "%s_criteria_unrefined.json" % main_subject)
        with open(unrefined_path, "r", encoding="utf-8") as f:
            json_obj = json.load(f)

        dimensions = list(json_obj.keys())
        features_list = [list(feats) for feats in json_obj.values()]
        result_obj = dict(zip(dimensions, features_list))

        for iteration in range(num_refining_rounds):
            print("\nTesting and Refining Stage. Total Iteration: %d." % iteration)
            sample_1 = random.sample(captions, 1)[0]
            print(sample_1)

            n_dim = len(dimensions)
            tasks = list(
                zip(
                    n_dim * [sample_1],
                    dimensions,
                    features_list,
                    n_dim * [args.llm],
                    n_dim * [num_suggestions],
                    n_dim * [num_testing],
                )
            )
            with ThreadPoolExecutor(max_workers=max(1, n_dim)) as executor:
                features_list = list(executor.map(process_dimensions, tasks))

            result_obj = {dimensions[idx]: features_list[idx] for idx in range(n_dim)}

        summarize_attributes_prompt = load_prompt_from_file(
            "step2_criteria_initialization/prompt/2.3b_summarize_attributes.txt"
        )
        for dimension, features in list(result_obj.items()):
            features_str = ", ".join(features).strip()
            prompt = summarize_attributes_prompt.format(
                dimension=dimension, Suggestions=features_str
            )
            if num_class != 0:
                prompt += (
                    f" I require that the number of final summarized attributes should be equal to {num_class} strictly!!"
                )

            response = get_completion(prompt, args.llm)
            if response is None:
                print(
                    f"Warning: final summarization failed for [{dimension}]; keeping refined list."
                )
                continue
            extracted = extract_dimensions(response).lower().strip().replace(".", "")
            parsed_attrs = [a.strip() for a in extracted.split(",") if a.strip()]
            if parsed_attrs:
                result_obj[dimension] = parsed_attrs

        criteria_out_path = os.path.join(output_dir, "%s_criteria.json" % main_subject)
        with open(criteria_out_path, "w", encoding="utf-8") as f:
            json.dump(result_obj, f, indent=4)


if __name__ == "__main__":
    main()
