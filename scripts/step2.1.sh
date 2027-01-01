#!/usr/bin/env bash
set -euo pipefail

PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${PYTHONPATH:+${PYTHONPATH}:}."

dataset_config="${1}"
mllm_name="${2}"

"${PYTHON}" step2_criteria_initialization/Step2.1_PreprocessData.py \
    --dataset-config "${dataset_config}" \
    --mllm-name "${mllm_name}"
