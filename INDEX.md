# 📖 FinVerse CFA Adapter - Documentation Index

**Quick Navigation Guide for All Project Documentation**

---

## 🚀 Quick Start (New Users)

**Start here if you're new to this project:**

1. **[QUICKSTART.md](QUICKSTART.md)** ⏱️ 5 minutes
   - Installation instructions
   - Basic usage examples
   - Common troubleshooting

2. **[README.md](README.md)** ⏱️ 15 minutes
   - Complete project overview
   - Paper context and publication details
   - Performance benchmarks
   - Installation and usage

---

## 👨‍💻 For Developers

**Read these if you want to understand or modify the code:**

3. **[ARCHITECTURE.md](ARCHITECTURE.md)** ⏱️ 20 minutes
   - System design and component architecture
   - Data flow diagrams
   - Design patterns used
   - Extensibility guide

---

## 📂 Source Code Documentation

### Core Modules

**Configuration (`src/config/`)**
- `settings.py` - All configuration classes with validation
  - `ModelConfig` - Model architecture & LoRA params
  - `TrainingConfig` - Training hyperparameters
  - `DataConfig` - Data paths & preprocessing
  - `InferenceConfig` - Generation settings
  - `EvaluationConfig` - Metrics configuration

**Data (`src/data/`)**
- `data_loader.py` - Dataset loading and preparation
  - `DataPreparator` class - Data pipeline orchestration
  - `format_example()` - Prompt formatting function

**Models (`src/models/`)**
- `model_loader.py` - Model initialization and LoRA
  - `ModelLoader` class - Load/save models
- `trainer.py` - Training orchestration
  - `FinVerseTrainer` class - Training pipeline

**Evaluation (`src/evaluation/`)**
- `metrics.py` - Metrics computation
  - `MetricsCalculator` class - Compute accuracy, F1, BLEU, ROUGE
  - `EvaluationResults` dataclass - Structured results

**Inference (`src/inference/`)**
- `predictor.py` - Prediction engine
  - `Predictor` class - Single/batch/interactive inference

### Executable Scripts

**Training & Evaluation (`scripts/`)**
- `train.py` - Training pipeline CLI
- `evaluate.py` - Evaluation pipeline CLI
- `inference.py` - Inference CLI with interactive mode

---

## 🎓 Research Context

**Paper Information:**
- **Title:** FinVerse Agent: A Task-Adaptive Financial AI System with Modular LoRA Adapters
- **Conference:** IEEE CSCloud 2025
- **Location:** New York City, NY, USA
- **Date:** November 7-9, 2025
- **DOI:** [10.1109/CSCloud66326.2025.00061](https://doi.org/10.1109/CSCloud66326.2025.00061)

**Key Metrics:**
- Accuracy: 90.13%
- F1 Score: 67.70%
- BLEU: 16.03%
- ROUGE-1: 90.13%

---

## 📁 File Organization

### By File Type

**Documentation (4 files)**
```
README.md                    - Main documentation
ARCHITECTURE.md              - System design
QUICKSTART.md                - Getting started
LICENSE                      - MIT License
```

**Python Source (17 files)**
```
src/
├── config/settings.py       - Configuration classes
├── data/data_loader.py      - Data pipeline
├── models/model_loader.py   - Model initialization
├── models/trainer.py        - Training logic
├── evaluation/metrics.py    - Metrics computation
├── inference/predictor.py   - Inference engine
└── [+ 11 __init__.py files]

scripts/
├── train.py                 - Training CLI
├── evaluate.py              - Evaluation CLI
└── inference.py             - Inference CLI
```

**Configuration (3 files)**
```
requirements.txt             - Python dependencies
setup.py                     - Package installation
.gitignore                   - Git exclusions
```

**Research (1 file)**
```
notebooks/original_research_notebook.ipynb
```

### By Purpose

**Getting Started**
- QUICKSTART.md
- README.md
- requirements.txt

**Understanding the Code**
- ARCHITECTURE.md
- Source code docstrings

**Using the System**
- scripts/train.py
- scripts/evaluate.py
- scripts/inference.py

**License & Setup**
- LICENSE
- setup.py

---

## 🔍 How to Find Information

### "How do I install this?"
→ [QUICKSTART.md](QUICKSTART.md) - Installation section

### "How do I train a model?"
→ [README.md](README.md) - Usage section
→ [QUICKSTART.md](QUICKSTART.md) - Training section

### "How does the architecture work?"
→ [ARCHITECTURE.md](ARCHITECTURE.md) - Complete system design

### "Where is the configuration?"
→ `src/config/settings.py` - All config classes

### "How do I add a new metric?"
→ [ARCHITECTURE.md](ARCHITECTURE.md) - Extensibility section
→ `src/evaluation/metrics.py` - Add to MetricsCalculator

### "What's the license?"
→ [LICENSE](LICENSE) - MIT License

### "What are the performance benchmarks?"
→ [README.md](README.md) - Performance section

### "How do I cite this work?"
→ [README.md](README.md) - Citation section

---

## 📊 Project Statistics

**Code:**
- 17 Python files
- ~1,400 lines of code
- 6 core modules
- 3 CLI scripts

**Documentation:**
- 4 documentation files
- ~1,000 lines of documentation
- 3 comprehensive guides

**Configuration:**
- 30+ configurable parameters
- Type-safe dataclasses
- Environment variable support

---

## 🎯 Reading Paths

### Path 1: Quick Start (15 minutes)
1. QUICKSTART.md (5 min)
2. Try `train.py` script
3. Try `inference.py` interactive mode

### Path 2: Full Understanding (50 minutes)
1. README.md (15 min)
2. ARCHITECTURE.md (20 min)
3. Browse source code (15 min)

### Path 3: Deep Dive (40 minutes)
1. README.md (15 min)
2. ARCHITECTURE.md (20 min)
3. Source code exploration (5 min)

### Path 4: Research Context (20 minutes)
1. README.md - Paper abstract (5 min)
2. Original notebook in `notebooks/` (15 min)

---

## 💡 Tips

### For First-Time Users
- Start with QUICKSTART.md
- Run the example commands
- Check troubleshooting section

### For Developers
- Read ARCHITECTURE.md first
- Study the source code structure
- Look at docstrings in each module

### For Researchers
- Read the paper (linked in README)
- Check performance benchmarks
- Review original notebook

### For Contributors
- Study the modular architecture
- Use `black` for formatting
- Add tests for new features
- Follow SOLID principles

---

## 🔗 External Resources

**GitHub:** [Repository Link]
**Paper:** [DOI: 10.1109/CSCloud66326.2025.00061](https://doi.org/10.1109/CSCloud66326.2025.00061)
**Qwen Model:** [HuggingFace](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct)
**Unsloth:** [GitHub](https://github.com/unslothai/unsloth)

---

## 📞 Getting Help

**Documentation Issues:**
- Check this INDEX for navigation
- Search within specific documentation files

**Installation Problems:**
- See QUICKSTART.md troubleshooting
- Check requirements.txt

**Code Questions:**
- Read docstrings in source files
- Check ARCHITECTURE.md

**Contributing:**
- Open GitHub issue for questions
- Submit pull requests for improvements

---

**Last Updated:** February 19, 2026
**Version:** 1.0.0
**Maintained by:** FinVerse Research Team
