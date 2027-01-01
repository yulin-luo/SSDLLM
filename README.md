<h1 align="center">LLM as Dataset Analyst: Subpopulation Structure Discovery with Large Language Model</h1>

<p align="center">
  <a href="https://arxiv.org/abs/2405.02363"><img src="https://img.shields.io/badge/arXiv-2405.02363-b31b1b.svg?style=flat&logo=arxiv&logoColor=white" alt="arXiv"></a>
  <a href="https://link.springer.com/chapter/10.1007/978-3-031-73414-4_14"><img src="https://img.shields.io/badge/ECCV-2024-blue.svg?style=flat&logo=spring&logoColor=white" alt="ECCV 2024"></a>
  <a href="https://llm-as-dataset-analyst.github.io/"><img src="https://img.shields.io/badge/Project-Website-brightgreen.svg?style=flat&logo=githubpages&logoColor=white" alt="Project Website"></a>
  <a href="https://www.youtube.com/watch?v=pw-ZPzlXtQA"><img src="https://img.shields.io/badge/Video-Presentation-red.svg?style=flat&logo=youtube&logoColor=white" alt="Video Presentation"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MIT-green.svg?style=flat" alt="MIT License"></a>
</p>

---

## 🔗 Featured Resources

- 📄 **Paper (arXiv)**: [LLM as Dataset Analyst](https://arxiv.org/abs/2405.02363)
- 📘 **ECCV 2024 Proceedings**: [Springer Link](https://link.springer.com/chapter/10.1007/978-3-031-73414-4_14)
- 🌐 **Project Website**: [llm-as-dataset-analyst.github.io](https://llm-as-dataset-analyst.github.io/)
- 🎬 **Video Presentation**: [YouTube](https://www.youtube.com/watch?v=pw-ZPzlXtQA)

> 🧠 *Discover subpopulation structures using Large Language Models (LLMs) with linguistic interpretability and automation.*

---

## 🧩 Overview

<div align="center">
  <img src="fig/ssd_llm.png" alt="SSD-LLM Overview" width="760"/>
</div>

**SSD-LLM** is an automated framework for discovering four-layer **class → dimension → attribute → subpopulation** structures within image datasets using Large Language Models (LLMs). This repository releases the **core SSD-LLM subpopulation structure discovery pipeline (Steps 1–4)** together with pre-extracted LLaVA-1.5-7B captions across benchmark datasets. By leveraging MLLM captions together with LLMs' world knowledge and reasoning capabilities, SSD-LLM offers:

- ✨ **Linguistically Interpretable Subpopulation Discovery**: Characterize dataset subpopulation distributions in natural language.
- 🤖 **Automated Four-Step Workflow**: Caption extraction, criteria initialization, self-consistency criteria refinement, and subpopulation assignment.
- 🎯 **Unified Downstream Support**: Drives **Dataset Subpopulation Organization**, **Subpopulation Shift Mitigation**, and **Slice Discovery**.
- 🔌 **OpenAI-Compatible Models**: Works with `gpt-4o-mini`, `gpt-4o`, `gpt-4`, `gpt-3.5-turbo`, or any OpenAI-compatible endpoint via `OPENAI_BASE_URL`.

---

## ⚙️ Installation

1. **Clone the repository**:
   ```bash
   git clone https://github.com/yulin-luo/SSDLLM.git
   cd SSDLLM
   ```

2. **Install dependencies** (Python 3.8+):
   ```bash
   pip install -e .
   ```
   > **GPU note**: If you need a specific CUDA build of PyTorch (for Step 1 LLaVA captioning or BGE embeddings), install PyTorch first from [pytorch.org](https://pytorch.org/get-started/locally/), then run `pip install -e .`.

---

## 📁 Project Structure

```text
SSDLLM/
├── captions/                           # Pre-extracted LLaVA-1.5-7B captions for 10+ datasets
├── config/                             # YAML configs for datasets and pipeline hyperparameters
├── scripts/                            # Step 2.1 – Step 4 shell entrypoints
├── step1_image_caption/llava1.5/       # Multi-GPU LLaVA-1.5 batch captioning scripts
├── step2_criteria_initialization/      # Step 2.1–2.3: preprocessing, dimensions & initial criteria
├── step3_criteria_refinement/          # Step 3: self-consistency testing & criteria refinement
├── step4_image_assignment/             # Step 4: subpopulation attribute assignment
├── tests/                              # Offline CPU smoke & regression tests
├── run.sh                              # End-to-end pipeline launcher (Steps 2.1–4)
└── utils.py                            # OpenAI client, retry/JSON parsing, and YAML helpers
```

---

## 🛠️ Configuration & Quick Start

1. **Export your OpenAI API key** (and optional custom endpoint):
   ```bash
   export OPENAI_API_KEY="your-openai-api-key"
   # Optional: use any OpenAI-compatible proxy or local vLLM server
   # export OPENAI_BASE_URL="https://api.example.com/v1"
   ```

2. **Run the pipeline** on pre-extracted captions (e.g., Stanford 40 `mood` in `config/mood.yaml`):
   ```bash
   LLM_NAME=gpt-4o-mini bash run.sh
   ```
   You can also edit `class_name` in `run.sh` or override `MLLM_NAME`, `LLM_NAME`, `OUTPUT_DIR`, and `SUMMARY_CONFIG` via environment variables. Available configs in `config/`: `action`, `location`, `mood`, `place`, `ppmi`, `cifar10`, `stl10`, `imagenet`, `metashift`, `waterbirds`.

   > **Scope & captions note**: This repository covers the core SSD-LLM discovery pipeline (Steps 1–4) and provides pre-extracted LLaVA-1.5-7B captions for the 10 configs above (for `imagenet`, 5 superclasses `bird`, `boat`, `car`, `cat`, and `truck` are bundled). Downstream task-specific scripts (clustering evaluation matching, SDXL-turbo subpopulation shift synthesis/training, and CC3M slice-discovery retrieval) as well as NICO++ / ImageNet-`dog` captions are not bundled here; see Step 1 below to generate captions for any custom dataset.

3. **Extract Captions for a Custom Dataset (Optional, Step 1)**:
   Prepare `dg_label_id_mapping.json` (mapping class names to integer IDs) and `metadata_{dataset_name}.csv` (with `filename` and integer label column `y`) under `${DATASET_ROOT}/${DATASET_NAME}/`, then run:
   ```bash
   CUDA_VISIBLE_DEVICES=0,1 DATASET_ROOT=dataset DATASET_NAME=my_dataset \
     bash step1_image_caption/llava1.5/scripts_infer_batch.sh
   ```

4. **Run Offline Verification Tests**:
   ```bash
   pytest -v
   ```

---

## 🙏 Acknowledgements

This project builds upon and benefits from:
- [IC|TC](https://github.com/sehyunkwon/ICTC)
- [LLaVA](https://github.com/haotian-liu/LLaVA)

---

## 📚 Citation

If you find our work helpful, please cite us:

```bibtex
@inproceedings{luo2025llm,
  title={{LLM} as Dataset Analyst: Subpopulation Structure Discovery with Large Language Model},
  author={Luo, Yulin and An, Ruichuan and Zou, Bocheng and Tang, Yiming and Liu, Jiaming and Zhang, Shanghang},
  booktitle={European Conference on Computer Vision (ECCV)},
  pages={235--252},
  year={2025},
  organization={Springer},
  doi={10.1007/978-3-031-73414-4_14}
}
```
