# pip install accelerate
import argparse
import json
import math
import os
import pandas as pd
import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoProcessor, LlavaForConditionalGeneration

SAVE_EVERY = 50


def get_df_chunk(df, n, k):
    """Split DataFrame into `n` balanced chunks and return chunk `k` with its start offset."""
    total_rows = len(df)
    chunk_size = math.ceil(total_rows / n)
    start_index = k * chunk_size
    end_index = min((k + 1) * chunk_size, total_rows)
    chunk_df = df.iloc[start_index:end_index].reset_index(drop=True)
    return chunk_df, start_index


def eval_model(args):
    model_path = args.model_path
    model_name = args.model_name
    model = LlavaForConditionalGeneration.from_pretrained(model_path)
    processor = AutoProcessor.from_pretrained(model_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)

    dataset_dir = os.path.join(args.dataset_root, args.dataset_name)
    ds_name = args.dataset_name
    label_index_mapping_json_path = os.path.join(dataset_dir, "dg_label_id_mapping.json")
    with open(label_index_mapping_json_path, "r", encoding="utf-8") as f:
        label_index_mapping = json.load(f)
    label_index = {v: k for k, v in label_index_mapping.items()}

    if ds_name == "nicopp":
        csv_path = os.path.join(dataset_dir, "metadata_0.1.csv")
        csv_save_path = os.path.join(
            dataset_dir, f"split/{model_name}/metadata_caption_{model_name}_0.1_{args.chunk_idx}.csv"
        )
    else:
        csv_path = os.path.join(dataset_dir, f"metadata_{ds_name}.csv")
        csv_save_path = os.path.join(
            dataset_dir,
            f"split/{model_name}/metadata_{ds_name}_caption_{model_name}_{args.chunk_idx}.csv",
        )

    os.makedirs(os.path.dirname(csv_save_path), exist_ok=True)
    df_origin = pd.read_csv(csv_path)
    print(args.num_chunks, args.chunk_idx)
    df, _ = get_df_chunk(df_origin, args.num_chunks, args.chunk_idx)
    new_col_list = [""] * len(df["filename"])

    for idx, filename in enumerate(tqdm(df["filename"])):
        class_name = label_index[int(df["y"][idx])]
        question = args.query.format(class_name=class_name)

        if ds_name == "waterbirds":
            img_path = os.path.join(dataset_dir, "waterbird_complete95_forest2water2", filename)
        else:
            img_path = filename

        with Image.open(img_path) as img:
            raw_image = img.convert("RGB")

        inputs = processor(images=raw_image, text=question, return_tensors="pt").to(device)
        output = model.generate(**inputs, max_new_tokens=512)
        generated_text = processor.batch_decode(
            output, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        generated_text = generated_text.replace("\n", " ").strip()
        print(generated_text)

        new_col_list[idx] = generated_text

        if (idx + 1) % SAVE_EVERY == 0:
            df["caption"] = new_col_list
            df.to_csv(csv_save_path, index=False)

    df["caption"] = new_col_list
    df.to_csv(csv_save_path, index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=str, default=None)
    parser.add_argument("--dataset-name", type=str, default=None)
    parser.add_argument("--model-name", type=str, default=None)
    parser.add_argument("--model-path", type=str, default="llava-hf/llava-1.5-7b-hf")
    parser.add_argument("--query", type=str, required=True)
    parser.add_argument("--chunk-idx", type=int, default=0)
    parser.add_argument("--num-chunks", type=int, default=1)

    args = parser.parse_args()
    eval_model(args)
