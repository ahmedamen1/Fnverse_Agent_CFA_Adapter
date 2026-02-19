# Quick Start Guide

Get started with FinVerse CFA Level 1 Adapter in 5 minutes.

## Prerequisites

- Python 3.8 or higher
- CUDA-compatible GPU (16GB+ VRAM recommended)
- Hugging Face account and API token

## Installation

### 1. Clone Repository
```bash
git clone <repository-url>
cd finverse-cfa-adapter
```

### 2. Create Virtual Environment
```bash
python -m venv venv

# On Linux/Mac:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Set Hugging Face Token
```bash
# On Linux/Mac:
export HF_TOKEN="your_huggingface_token_here"

# On Windows (PowerShell):
$env:HF_TOKEN="your_huggingface_token_here"

# On Windows (CMD):
set HF_TOKEN=your_huggingface_token_here
```

## Data Preparation

⚠️ **Important:** The training dataset is not included due to licensing constraints.

Create a file at `data/combined_dataset_CFA_Level1_With_Explanation.json` with this format:

```json
[
  {
    "context": "What is the primary objective of financial statement analysis?\nA) To predict future stock prices\nB) To assess a company's financial health\nC) To calculate taxes\nD) To manage employee compensation",
    "target": "B"
  }
]
```

## Training

Run the training pipeline:

```bash
python scripts/train.py
```

**Expected Output:**
```
FinVerse CFA Level 1 Adapter - Training Pipeline
Loading configuration
Model: Qwen/Qwen2.5-7B-Instruct
Preparing data
Training samples: 1904
Training model
...
Training completed successfully!
Model saved to: output/cfa_model
```

**Training Time:** ~4-6 hours on Tesla P100 (16GB)

## Evaluation

Evaluate the fine-tuned model:

```bash
python scripts/evaluate.py
```

**Expected Output:**
```
Evaluation Results (476 samples):
  Accuracy:    0.9013
  F1 Score:    0.6770
  BLEU Score:  0.1603
  ROUGE-1:     0.9013
  ROUGE-L:     0.9013
```

## Inference

### Single Question

```bash
python scripts/inference.py --question "What is the formula for ROE?"
```

### Interactive Mode

```bash
python scripts/inference.py --interactive
```

**Example Session:**
```
FinVerse CFA Level 1 Predictor - Interactive Mode
Enter CFA questions (or 'quit' to exit)

Question:
> What is the DuPont formula?

Predicted Answer: A
```

## Project Structure

```
finverse-cfa-adapter/
├── src/                 # Source code modules
├── scripts/             # Executable scripts
├── notebooks/           # Original research notebook
├── data/                # Training data (not included)
├── output/              # Model checkpoints (created during training)
├── requirements.txt     # Python dependencies
└── README.md           # Full documentation
```

## Common Issues

### Issue: "Dataset not found"
**Solution:** Ensure your dataset is at `data/combined_dataset_CFA_Level1_With_Explanation.json`

### Issue: "CUDA out of memory"
**Solutions:**
- Reduce batch size in `src/config/settings.py`
- Use gradient accumulation
- Use a GPU with more VRAM

### Issue: "HF_TOKEN not set"
**Solution:** Export your Hugging Face token:
```bash
export HF_TOKEN="your_token_here"
```

### Issue: "Module not found: unsloth"
**Solution:** Install unsloth:
```bash
pip install git+https://github.com/unslothai/unsloth.git
```

## Next Steps

1. **Customize Configuration:** Edit `src/config/settings.py`
2. **Adjust Hyperparameters:** Modify training epochs, learning rate, etc.
3. **Add New Metrics:** Extend `src/evaluation/metrics.py`
4. **Integrate with Your App:** Import as a Python package

## Configuration Examples

### Reduce Training Time
```python
# In src/config/settings.py
@dataclass
class TrainingConfig:
    num_train_epochs: int = 3  # Reduced from 8
    per_device_train_batch_size: int = 2  # Increased from 1
```

### Change Model Size
```python
# In src/config/settings.py
@dataclass
class ModelConfig:
    model_name: str = "Qwen/Qwen2.5-3B-Instruct"  # Smaller model
```

### Adjust Generation
```python
# In src/config/settings.py
@dataclass
class InferenceConfig:
    max_new_tokens: int = 50  # Longer responses
    temperature: float = 0.7  # More creative
    do_sample: bool = True    # Enable sampling
```

## Using as a Python Package

```python
from src import Config, ModelLoader, Predictor

# Initialize
config = Config()
model_loader = ModelLoader(config)
model, tokenizer = model_loader.load_for_inference("output/cfa_model")

# Create predictor
predictor = Predictor(model, tokenizer, config)

# Make prediction
answer = predictor.predict_single("What is NPV?")
print(f"Answer: {answer}")
```

## Getting Help

- **Documentation:** See [README.md](README.md) for full details
- **Architecture:** See [ARCHITECTURE.md](ARCHITECTURE.md) for design
- **Issues:** Open an issue on GitHub
- **Contributing:** See [CONTRIBUTING.md](CONTRIBUTING.md)

## Performance Tips

1. **Use FP16:** Already enabled by default
2. **Gradient Accumulation:** Simulates larger batch sizes
3. **Gradient Checkpointing:** Reduces memory usage
4. **Unsloth:** Provides 2x speedup automatically

## What's Next?

After completing this quick start:

1. Read the full [README.md](README.md) for comprehensive documentation
2. Explore [ARCHITECTURE.md](ARCHITECTURE.md) to understand the design
3. Check [notebooks/original_research_notebook.ipynb](notebooks/original_research_notebook.ipynb) for research context
4. Customize the configuration for your use case

## Troubleshooting

Enable verbose logging:
```bash
python scripts/train.py --verbose  # (Not implemented yet, but good practice)
```

Check log files:
```bash
cat training.log
cat evaluation.log
```

## License

MIT License - See [LICENSE](LICENSE) file for details.
