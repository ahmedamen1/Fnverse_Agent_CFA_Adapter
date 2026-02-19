# FinVerse Agent - CFA Level 1 Domain Adapter

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## Overview

This repository contains a **sample implementation** of one domain-specific LoRA adapter from the **FinVerse Agent** system, published at IEEE CSCloud 2025. This implementation demonstrates the fine-tuning pipeline for the CFA Level 1 examination domain using parameter-efficient training techniques.

> **Note:** This is a representative sample from the full FinVerse Agent system, which comprises 15 specialized LoRA adapters across various financial domains. The complete system and training data are unavailable due to proprietary and licensing constraints.

## Paper Abstract

**FinVerse Agent** is a task-adaptive financial AI system aligned with the objectives of the FinAI Contest 2025 Task 2. It is built on a 4-bit quantized LLaMA-3.1-8B base model with 15 LoRA adapters. The agent uses a Planner-Executor-Verifier loop for dynamic adapter selection and validated inference across diverse financial domains.

The LoRA adapters are fine-tuned for domains such as:
- CFA Level 1 examinations (demonstrated in this repository)
- Financial sentiment analysis
- XBRL-based reporting
- And 12 additional specialized financial domains

**Performance:** FinVerse Agent consistently outperforms larger models (GPT-4, BloombergGPT) on key financial tasks, demonstrating the strength of modular fine-tuning in a compute-efficient setup.

### Publication Details

- **Conference:** 2025 IEEE 12th International Conference on Cyber Security and Cloud Computing (CSCloud)
- **Date:** 07-09 November 2025
- **Location:** New York City, NY, USA
- **DOI:** [10.1109/CSCloud66326.2025.00061](https://doi.org/10.1109/CSCloud66326.2025.00061)
- **Publisher:** IEEE

## Architecture

This implementation showcases one component of the full FinVerse Agent architecture:

```
FinVerse Agent (Full System)
├── Base Model: LLaMA-3.1-8B (4-bit quantized)
├── 15 Domain-Specific LoRA Adapters
│   ├── CFA Level 1 Adapter ← THIS REPOSITORY
│   ├── Financial Sentiment Adapter
│   ├── XBRL Reporting Adapter
│   └── ... (12 other specialized adapters)
└── Planner-Executor-Verifier Loop
```

### CFA Level 1 Adapter Architecture

```
Input: Financial question/context
    ↓
Qwen2.5-7B-Instruct (4-bit quantized)
    ↓
LoRA Adapter (r=8, α=16)
├── Target Modules: q_proj, k_proj, v_proj, o_proj
│                   gate_proj, up_proj, down_proj
└── Parameters: 20.2M trainable (0.26% of base model)
    ↓
Output: Multiple-choice answer (A/B/C/D)
```

## Features

- **Parameter-Efficient Fine-Tuning:** Uses LoRA with only 0.26% trainable parameters
- **4-bit Quantization:** Reduces memory footprint via bitsandbytes
- **Production-Ready Code:** Clean architecture with separation of concerns
- **Comprehensive Evaluation:** Accuracy, F1, BLEU, and ROUGE metrics
- **Modular Design:** Easy to extend to other financial domains

## Project Structure

```
finverse-cfa-adapter/
├── src/
│   ├── config/
│   │   ├── __init__.py
│   │   └── settings.py          # Configuration management
│   ├── data/
│   │   ├── __init__.py
│   │   └── data_loader.py       # Data preparation and loading
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model_loader.py      # Model initialization
│   │   └── trainer.py           # Training logic
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py           # Evaluation metrics
│   └── inference/
│       ├── __init__.py
│       └── predictor.py         # Inference engine
├── scripts/
│   ├── train.py                 # Training pipeline
│   ├── evaluate.py              # Evaluation pipeline
│   └── inference.py             # Inference script
├── tests/
│   └── test_*.py                # Unit tests (placeholder)
├── notebooks/
│   └── original_notebook.ipynb  # Original research notebook
├── requirements.txt             # Python dependencies
├── setup.py                     # Package setup
├── .gitignore                   # Git ignore rules
└── README.md                    # This file
```

## Installation

### Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (recommended: 16GB+ VRAM)
- Hugging Face account and API token

### Setup Instructions

1. **Clone the repository:**
```bash
git clone <repository-url>
cd finverse-cfa-adapter
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

4. **Configure Hugging Face authentication:**
```bash
# Set your HF token as an environment variable
export HF_TOKEN="your_huggingface_token_here"
```

## Usage

### Data Preparation

⚠️ **Data Unavailable:** The original CFA Level 1 training dataset is not included in this repository due to licensing restrictions. To use this code, you must provide your own dataset in the following JSON format:

```json
[
  {
    "context": "Question text with multiple choice options",
    "target": "A"
  }
]
```

Place your dataset at: `data/combined_dataset_CFA_Level1_With_Explanation.json`

### Training

```bash
python scripts/train.py --config src/config/settings.py
```

**Expected Output:**
- Model checkpoints saved to `output/cfa_model/`
- Training logs with loss and accuracy metrics

### Evaluation

```bash
python scripts/evaluate.py --model-path output/cfa_model
```

**Metrics Reported:**
- Accuracy: 90.13%
- F1 Score: 67.70%
- BLEU Score: 16.03%
- ROUGE-1: 90.13%
- ROUGE-L: 90.13%

### Inference

```bash
python scripts/inference.py --model-path output/cfa_model --question "Your question here"
```

## Performance Benchmarks

### CFA Level 1 Adapter Results

| Metric | Score |
|--------|-------|
| Accuracy | 90.13% |
| F1 Score | 67.70% |
| BLEU | 16.03% |
| ROUGE-1 | 90.13% |
| ROUGE-L | 90.13% |

### System Requirements

- **GPU:** Tesla P100 (16GB) or equivalent
- **Memory:** 16GB+ VRAM recommended
- **Training Time:** ~4-6 hours for 8 epochs
- **Inference Speed:** ~2-3 seconds per question

## Technical Details

### Model Configuration

- **Base Model:** Qwen2.5-7B-Instruct
- **Quantization:** 4-bit (bitsandbytes)
- **LoRA Rank (r):** 8
- **LoRA Alpha:** 16
- **Target Modules:** All attention and MLP layers
- **Max Sequence Length:** 1024 tokens
- **Training Epochs:** 8
- **Batch Size:** 1 (with gradient accumulation steps = 2)
- **Learning Rate:** 1e-4
- **Optimizer:** AdamW
- **Precision:** FP16

### Prompt Template

```
<|start|>### Instruction:
Answer the following CFA Level 1 question by selecting the most appropriate option.

### Context:
{question_with_options}

### Response:
{answer}<|end|>
```

## Limitations

1. **Data Availability:** Training data not included due to licensing constraints
2. **Domain Scope:** This adapter is specialized for CFA Level 1 multiple-choice questions only
3. **Single Adapter:** Represents only 1 of 15 adapters in the full FinVerse Agent system
4. **Hardware Requirements:** Requires GPU with 16GB+ VRAM for training
5. **Language Support:** Optimized for English financial text only

## Citation

If you use this code or reference the FinVerse Agent system in your research, please cite:

```bibtex
@inproceedings{finverse2025,
  title={FinVerse Agent: A Task-Adaptive Financial AI System with Modular LoRA Adapters},
  booktitle={2025 IEEE 12th International Conference on Cyber Security and Cloud Computing (CSCloud)},
  year={2025},
  month={November},
  address={New York City, NY, USA},
  publisher={IEEE},
  doi={10.1109/CSCloud66326.2025.00061}
}
```

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Acknowledgments

- **Unsloth:** For fast and memory-efficient fine-tuning
- **Hugging Face:** For model hosting and transformers library
- **Qwen Team:** For the base Qwen2.5 model
- **FinAI Contest 2025:** For motivation and evaluation framework

## Contact

### 📫 Second Author - Ahmed Amin

For questions about this implementation or the FinVerse Agent research:

- **Email:** s-ahmed.mohamed@zewailcity.edu.eg
- **LinkedIn:** [linkedin.com/in/ahmed-amin](https://linkedin.com/in/ahmed-amin)

### Paper & Research Inquiries

For questions about the full FinVerse Agent system, please contact the authors through the IEEE publication.

### Issues & Contributions

For issues specific to this sample implementation, please open an issue on this repository.

---

**Disclaimer:** This is a sample implementation for educational and research purposes. The complete FinVerse Agent system with all 15 adapters and proprietary training data is not publicly available.
