"""
Configuration settings for FinVerse CFA Level 1 Adapter.

This module centralizes all configuration parameters for model training,
evaluation, and inference.
"""

import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional


@dataclass
class ModelConfig:
    """Model architecture and LoRA configuration."""

    # Base model
    model_name: str = "Qwen/Qwen2.5-7B-Instruct"
    max_seq_length: int = 1024
    dtype: str = "float16"
    load_in_4bit: bool = True

    # LoRA parameters
    lora_r: int = 8
    lora_alpha: int = 16
    lora_dropout: float = 0.0
    target_modules: List[str] = None
    bias: str = "none"
    use_gradient_checkpointing: str = "unsloth"

    def __post_init__(self):
        """Initialize default target modules if not provided."""
        if self.target_modules is None:
            self.target_modules = [
                "q_proj", "k_proj", "v_proj", "o_proj",
                "gate_proj", "up_proj", "down_proj"
            ]


@dataclass
class TrainingConfig:
    """Training hyperparameters and settings."""

    # Training parameters
    num_train_epochs: int = 8
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 2
    learning_rate: float = 1e-4

    # Optimization
    fp16: bool = True
    warmup_steps: int = 0
    weight_decay: float = 0.01
    max_grad_norm: float = 1.0

    # Logging and checkpointing
    logging_steps: int = 10
    save_strategy: str = "epoch"
    save_total_limit: int = 3
    report_to: str = "none"

    # Paths
    output_dir: str = "output"

    def get_effective_batch_size(self) -> int:
        """Calculate the effective batch size."""
        return self.per_device_train_batch_size * self.gradient_accumulation_steps


@dataclass
class DataConfig:
    """Data loading and preprocessing configuration."""

    # Data paths (NOTE: Dataset not included in repo)
    dataset_path: str = "data/combined_dataset_CFA_Level1_With_Explanation.json"
    train_split: float = 0.8
    random_seed: int = 42

    # Data directories
    data_dir: str = "data"
    train_dir: str = "data/train"
    test_dir: str = "data/test"

    # File names
    train_file: str = "cfa-level1_train.jsonl"
    test_file: str = "cfa-level1_test.jsonl"

    def get_train_path(self) -> str:
        """Get full path to training data."""
        return os.path.join(self.train_dir, self.train_file)

    def get_test_path(self) -> str:
        """Get full path to test data."""
        return os.path.join(self.test_dir, self.test_file)


@dataclass
class InferenceConfig:
    """Inference and generation settings."""

    max_new_tokens: int = 10
    temperature: float = 0.1
    top_p: float = 0.9
    do_sample: bool = False

    # Prompt template
    instruction: str = (
        "Answer the following CFA Level 1 question by selecting "
        "the most appropriate option."
    )

    def format_prompt(self, context: str) -> str:
        """
        Format input context into the model's prompt template.

        Args:
            context: The question and options text

        Returns:
            Formatted prompt string
        """
        return (
            f"<|start|>### Instruction:\n{self.instruction}\n\n"
            f"### Context:\n{context}\n\n### Response:\n"
        )

    @staticmethod
    def extract_answer(generated_text: str) -> str:
        """
        Extract the answer from generated text.

        Args:
            generated_text: Full model output

        Returns:
            Extracted answer string
        """
        if "### Response:" in generated_text:
            response = generated_text.split("### Response:")[-1]
            response = response.split("<|end|>")[0].strip()
        else:
            response = generated_text.strip()
        return response


@dataclass
class EvaluationConfig:
    """Evaluation metrics and settings."""

    # Metrics to compute
    compute_accuracy: bool = True
    compute_f1: bool = True
    compute_bleu: bool = True
    compute_rouge: bool = True

    # F1 score settings
    f1_average: str = "macro"

    # Output paths
    predictions_file: str = "test_predictions.jsonl"
    metrics_file: str = "evaluation_metrics.json"


class Config:
    """Main configuration class that combines all config components."""

    def __init__(self, base_dir: Optional[str] = None):
        """
        Initialize configuration.

        Args:
            base_dir: Base directory for the project. Defaults to current directory.
        """
        self.base_dir = Path(base_dir) if base_dir else Path.cwd()

        # Initialize all config components
        self.model = ModelConfig()
        self.training = TrainingConfig()
        self.data = DataConfig()
        self.inference = InferenceConfig()
        self.evaluation = EvaluationConfig()

        # Environment
        self.hf_token = os.getenv("HF_TOKEN")
        if not self.hf_token:
            raise ValueError(
                "HF_TOKEN environment variable not set. "
                "Please set your Hugging Face token."
            )

    def get_output_dir(self) -> Path:
        """Get the output directory path."""
        output_dir = self.base_dir / self.training.output_dir
        output_dir.mkdir(parents=True, exist_ok=True)
        return output_dir

    def get_model_save_path(self, model_name: str = "cfa_model") -> Path:
        """Get the path to save/load the fine-tuned model."""
        return self.get_output_dir() / model_name

    def validate(self) -> bool:
        """
        Validate configuration settings.

        Returns:
            True if configuration is valid

        Raises:
            ValueError: If configuration is invalid
        """
        # Check HF token
        if not self.hf_token:
            raise ValueError("Hugging Face token is required")

        # Check data split
        if not 0 < self.data.train_split < 1:
            raise ValueError("train_split must be between 0 and 1")

        # Check LoRA parameters
        if self.model.lora_r <= 0:
            raise ValueError("lora_r must be positive")

        if self.model.lora_alpha <= 0:
            raise ValueError("lora_alpha must be positive")

        return True


# Default configuration instance
default_config = Config()
