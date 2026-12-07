#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-python3}"

model_path="${MODEL_PATH:-llava-hf/llava-1.5-7b-hf}"
model_name="${MODEL_NAME:-llava1.5-7b}"

# Expected directory structure:
#   ${dataset_root}/${dataset_name}/dg_label_id_mapping.json
#   ${dataset_root}/${dataset_name}/metadata_${dataset_name}.csv
dataset_root="${DATASET_ROOT:-dataset}"
dataset_name="${DATASET_NAME:-imagenet}"
mkdir -p "${dataset_root}/${dataset_name}/split/${model_name}"

gpu_list="${CUDA_VISIBLE_DEVICES:-0}"
IFS=',' read -ra GPULIST <<< "${gpu_list}"

CHUNKS=${#GPULIST[@]}

for IDX in $(seq 0 $((CHUNKS - 1))); do
    CUDA_VISIBLE_DEVICES="${GPULIST[$IDX]}" "${PYTHON}" "${SCRIPT_DIR}/infer_batch.py" \
        --model-name "${model_name}" \
        --model-path "${model_path}" \
        --dataset-root "${dataset_root}" \
        --dataset-name "${dataset_name}" \
        --query "USER: <image>\nPlease describe the image in detail with the keyword {class_name} ASSISTANT:" \
        --num-chunks "${CHUNKS}" \
        --chunk-idx "${IDX}" &
done

wait
