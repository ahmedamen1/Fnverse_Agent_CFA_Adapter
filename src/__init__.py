"""
FinVerse CFA Level 1 Adapter

A domain-specific LoRA adapter for CFA Level 1 examination questions,
part of the FinVerse Agent system published at IEEE CSCloud 2025.
"""

__version__ = "1.0.0"
__author__ = "FinVerse Research Team"

from .config import Config
from .data import DataPreparator
from .models import ModelLoader, FinVerseTrainer
from .inference import Predictor
from .evaluation import MetricsCalculator, EvaluationResults

__all__ = [
    'Config',
    'DataPreparator',
    'ModelLoader',
    'FinVerseTrainer',
    'Predictor',
    'MetricsCalculator',
    'EvaluationResults',
]
