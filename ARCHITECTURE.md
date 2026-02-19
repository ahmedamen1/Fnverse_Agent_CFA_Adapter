# Architecture Documentation

## System Overview

The FinVerse CFA Level 1 Adapter is a modular, production-ready implementation of a domain-specific LoRA adapter for financial question answering. This document describes the architectural design and component interactions.

## Directory Structure

```
finverse-cfa-adapter/
├── src/                          # Source code
│   ├── config/                   # Configuration management
│   │   ├── __init__.py
│   │   └── settings.py          # Centralized config classes
│   ├── data/                     # Data processing
│   │   ├── __init__.py
│   │   └── data_loader.py       # Dataset loading and splitting
│   ├── models/                   # Model components
│   │   ├── __init__.py
│   │   ├── model_loader.py      # Model initialization
│   │   └── trainer.py           # Training orchestration
│   ├── evaluation/               # Metrics and evaluation
│   │   ├── __init__.py
│   │   └── metrics.py           # Metric calculations
│   └── inference/                # Prediction engine
│       ├── __init__.py
│       └── predictor.py         # Inference logic
├── scripts/                      # Executable scripts
│   ├── train.py                 # Training pipeline
│   ├── evaluate.py              # Evaluation pipeline
│   └── inference.py             # Inference CLI
└── notebooks/                    # Research notebooks
    └── original_research_notebook.ipynb
```

## Component Architecture

### 1. Configuration Layer (`src/config/`)

**Purpose:** Centralize all configuration parameters for reproducibility and maintainability.

**Key Classes:**
- `ModelConfig`: Model architecture and LoRA parameters
- `TrainingConfig`: Training hyperparameters
- `DataConfig`: Data paths and preprocessing settings
- `InferenceConfig`: Generation parameters and prompt templates
- `EvaluationConfig`: Metrics configuration
- `Config`: Main configuration orchestrator

**Design Principles:**
- Single source of truth for all settings
- Dataclass-based for type safety
- Validation methods to catch misconfigurations early
- Environment variable support for sensitive data (HF tokens)

### 2. Data Layer (`src/data/`)

**Purpose:** Handle all data loading, preprocessing, and formatting operations.

**Key Components:**
- `DataPreparator`: Orchestrates data pipeline
  - Loads raw JSON data
  - Splits into train/test sets (80/20)
  - Converts to JSONL format
  - Handles dataset validation

- `format_example()`: Formats data into training prompts
  - Applies instruction template
  - Structures context and response
  - Batched processing for efficiency

**Data Flow:**
```
Raw JSON → Validation → Split → JSONL → HF Dataset → Formatted Prompts
```

### 3. Model Layer (`src/models/`)

**Purpose:** Manage model lifecycle from loading to saving.

**Key Components:**

#### ModelLoader
- Loads base models with quantization
- Applies LoRA adapters
- Configures for training or inference
- Handles model saving/loading

**LoRA Configuration:**
- Rank (r): 8
- Alpha: 16
- Target modules: All attention and MLP layers
- Dropout: 0.0
- Trainable params: 0.26% of base model

#### FinVerseTrainer
- Wraps HuggingFace SFTTrainer
- Creates training arguments from config
- Monitors training progress
- Saves checkpoints

**Training Pipeline:**
```
Base Model → LoRA Adapters → Format Data → Train → Save Checkpoint
```

### 4. Evaluation Layer (`src/evaluation/`)

**Purpose:** Compute comprehensive metrics for model performance.

**Metrics Implemented:**

1. **Accuracy**: Exact match (case-insensitive)
   ```python
   accuracy = correct_predictions / total_predictions
   ```

2. **F1 Score**: Macro-averaged across classes
   ```python
   f1 = f1_score(y_true, y_pred, average='macro')
   ```

3. **BLEU**: Token overlap measure
   ```python
   bleu = sentence_bleu([reference], hypothesis)
   ```

4. **ROUGE**: Recall-oriented n-gram overlap
   - ROUGE-1: Unigram overlap
   - ROUGE-L: Longest common subsequence

**Design Features:**
- Graceful degradation (ROUGE optional)
- Batched computation for efficiency
- Structured results via `EvaluationResults` dataclass
- JSON serialization for logging

### 5. Inference Layer (`src/inference/`)

**Purpose:** Generate predictions from fine-tuned models.

**Key Components:**

#### Predictor
- Single question prediction
- Batch prediction
- Dataset prediction
- Interactive mode

**Inference Flow:**
```
Question → Format Prompt → Tokenize → Generate → Decode → Extract Answer
```

**Features:**
- Temperature and top-p sampling control
- Automatic answer extraction from templates
- Progress logging for batch inference
- Device management (CPU/GPU)

## Design Patterns

### 1. Dependency Injection
Configuration is passed to all components, allowing easy testing and modification:
```python
config = Config()
data_prep = DataPreparator(config.data)
model_loader = ModelLoader(config)
```

### 2. Separation of Concerns
Each module has a single, well-defined responsibility:
- Config: Settings management
- Data: Data pipeline
- Models: Training logic
- Evaluation: Metrics computation
- Inference: Prediction generation

### 3. Factory Pattern
`ModelLoader` acts as a factory with different loading modes:
- `load_for_training()`: Model with LoRA for training
- `load_for_inference()`: Optimized model for prediction

### 4. Strategy Pattern
Metrics can be enabled/disabled via configuration:
```python
config.evaluation.compute_rouge = True  # Enable ROUGE
config.evaluation.compute_bleu = False  # Disable BLEU
```

## Data Flow

### Training Pipeline
```
1. Load Config
2. Prepare Data (JSON → JSONL split)
3. Load Training Dataset
4. Initialize Model + LoRA
5. Train with SFTTrainer
6. Save Checkpoint
```

### Evaluation Pipeline
```
1. Load Config
2. Load Fine-tuned Model
3. Load Test Dataset
4. Generate Predictions (batched)
5. Compute Metrics
6. Save Results (JSONL + JSON)
```

### Inference Pipeline
```
1. Load Config
2. Load Fine-tuned Model
3. Format Input Question
4. Generate Prediction
5. Extract and Return Answer
```

## Key Technologies

| Component | Technology | Purpose |
|-----------|-----------|---------|
| Base Model | Qwen2.5-7B-Instruct | Language understanding |
| Quantization | bitsandbytes (4-bit) | Memory efficiency |
| LoRA | PEFT library | Parameter-efficient fine-tuning |
| Training | TRL SFTTrainer | Supervised fine-tuning |
| Acceleration | Unsloth | 2x faster training |
| Data | HuggingFace Datasets | Data pipeline |
| Metrics | NLTK, sklearn, rouge-score | Evaluation |

## Performance Considerations

### Memory Optimization
- 4-bit quantization reduces model size by ~75%
- Gradient checkpointing reduces activation memory
- LoRA adapters are small (20M params vs 7.6B base)

### Training Speed
- Unsloth provides 2x speedup
- Gradient accumulation for larger effective batch size
- FP16 training for faster computation

### Inference Optimization
- Model set to eval mode
- `torch.no_grad()` for memory savings
- Batched prediction where possible

## Extensibility

### Adding New Domains
To adapt this architecture for other financial domains:

1. Create new data formatter in `data_loader.py`
2. Update prompt template in `InferenceConfig`
3. Adjust evaluation metrics if needed
4. Train with domain-specific data

### Adding New Metrics
1. Add metric computation to `MetricsCalculator`
2. Update `EvaluationResults` dataclass
3. Add configuration flag to `EvaluationConfig`

### Custom Model Architectures
1. Update `ModelConfig` with new parameters
2. Modify `ModelLoader` to support new model types
3. Ensure tokenizer compatibility

## Error Handling

### Validation Layers
1. **Config Validation**: Checks parameters at initialization
2. **Data Validation**: Filters invalid entries during loading
3. **Path Validation**: Verifies files exist before operations
4. **Graceful Degradation**: Optional features (ROUGE) fail gracefully

### Logging Strategy
- INFO: Progress and results
- WARNING: Non-critical issues (missing ROUGE)
- ERROR: Critical failures with context
- File + Console logging for debugging

## Testing Strategy

### Unit Tests (Future Work)
- Config validation
- Data formatting
- Metric calculation
- Prompt templates

### Integration Tests
- Full training pipeline
- Evaluation pipeline
- Inference modes

## Security Considerations

1. **Token Management**: HF tokens via environment variables only
2. **Path Traversal**: All paths validated before use
3. **Input Validation**: Data entries checked before processing
4. **Dependency Pinning**: Requirements.txt specifies versions

## Future Enhancements

1. **Multi-GPU Training**: Distributed training support
2. **Hyperparameter Search**: Automated tuning
3. **Model Versioning**: MLflow or similar
4. **API Server**: REST API for inference
5. **Monitoring**: WandB integration for experiment tracking
6. **Testing**: Comprehensive unit and integration tests
7. **CI/CD**: Automated testing and deployment

