"""
Evaluation metrics for CFA Level 1 adapter.

This module computes:
- Accuracy (exact match)
- F1 Score (macro average)
- BLEU Score
- ROUGE Scores (ROUGE-1, ROUGE-L)
"""

import json
import logging
from dataclasses import dataclass, asdict
from typing import List, Dict, Optional

from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from sklearn.metrics import f1_score

logger = logging.getLogger(__name__)


@dataclass
class EvaluationResults:
    """Container for evaluation results."""

    accuracy: float
    f1_score: float
    bleu_score: float
    rouge1_score: Optional[float] = None
    rougeL_score: Optional[float] = None
    num_samples: int = 0

    def to_dict(self) -> Dict:
        """Convert to dictionary."""
        return asdict(self)

    def to_json(self) -> str:
        """Convert to JSON string."""
        return json.dumps(self.to_dict(), indent=2)

    def __str__(self) -> str:
        """String representation."""
        lines = [
            f"Evaluation Results ({self.num_samples} samples):",
            f"  Accuracy:    {self.accuracy:.4f}",
            f"  F1 Score:    {self.f1_score:.4f}",
            f"  BLEU Score:  {self.bleu_score:.4f}",
        ]

        if self.rouge1_score is not None:
            lines.append(f"  ROUGE-1:     {self.rouge1_score:.4f}")

        if self.rougeL_score is not None:
            lines.append(f"  ROUGE-L:     {self.rougeL_score:.4f}")

        return "\n".join(lines)


class MetricsCalculator:
    """Calculates evaluation metrics for predictions."""

    def __init__(self, config):
        """
        Initialize metrics calculator.

        Args:
            config: EvaluationConfig instance
        """
        self.config = config
        self._check_rouge_availability()

    def _check_rouge_availability(self):
        """Check if ROUGE is available."""
        self.rouge_available = False
        self.rouge_scorer = None

        if self.config.compute_rouge:
            try:
                from rouge_score import rouge_scorer
                self.rouge_scorer = rouge_scorer.RougeScorer(
                    ['rouge1', 'rougeL'],
                    use_stemmer=True
                )
                self.rouge_available = True
                logger.info("ROUGE scorer initialized")
            except ImportError:
                logger.warning(
                    "rouge-score not available. ROUGE metrics will be skipped. "
                    "Install with: pip install rouge-score"
                )

    def compute_accuracy(
        self,
        predictions: List[str],
        ground_truths: List[str]
    ) -> float:
        """
        Compute exact match accuracy.

        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers

        Returns:
            Accuracy score between 0 and 1
        """
        if not predictions or len(predictions) != len(ground_truths):
            raise ValueError("Predictions and ground truths must have same length")

        matches = sum(
            pred.lower().strip() == gt.lower().strip()
            for pred, gt in zip(predictions, ground_truths)
        )

        accuracy = matches / len(predictions)
        return accuracy

    def compute_f1(
        self,
        predictions: List[str],
        ground_truths: List[str]
    ) -> float:
        """
        Compute F1 score.

        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers

        Returns:
            F1 score
        """
        # Convert to lowercase for fair comparison
        preds_lower = [p.lower().strip() for p in predictions]
        gts_lower = [g.lower().strip() for g in ground_truths]

        f1 = f1_score(
            gts_lower,
            preds_lower,
            average=self.config.f1_average,
            zero_division=0
        )

        return f1

    def compute_bleu(
        self,
        predictions: List[str],
        ground_truths: List[str]
    ) -> float:
        """
        Compute average BLEU score.

        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers

        Returns:
            Average BLEU score
        """
        smoothing = SmoothingFunction()
        bleu_scores = []

        for pred, gt in zip(predictions, ground_truths):
            # Tokenize
            pred_tokens = pred.split()
            gt_tokens = gt.split()

            # Compute BLEU
            bleu = sentence_bleu(
                [gt_tokens],
                pred_tokens,
                smoothing_function=smoothing.method1
            )
            bleu_scores.append(bleu)

        avg_bleu = sum(bleu_scores) / len(bleu_scores) if bleu_scores else 0.0
        return avg_bleu

    def compute_rouge(
        self,
        predictions: List[str],
        ground_truths: List[str]
    ) -> Dict[str, float]:
        """
        Compute ROUGE scores.

        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers

        Returns:
            Dictionary with 'rouge1' and 'rougeL' scores
        """
        if not self.rouge_available:
            logger.warning("ROUGE not available, returning None")
            return {'rouge1': None, 'rougeL': None}

        rouge1_scores = []
        rougeL_scores = []

        for pred, gt in zip(predictions, ground_truths):
            scores = self.rouge_scorer.score(gt, pred)
            rouge1_scores.append(scores['rouge1'].fmeasure)
            rougeL_scores.append(scores['rougeL'].fmeasure)

        return {
            'rouge1': sum(rouge1_scores) / len(rouge1_scores) if rouge1_scores else 0.0,
            'rougeL': sum(rougeL_scores) / len(rougeL_scores) if rougeL_scores else 0.0
        }

    def compute_all_metrics(
        self,
        predictions: List[str],
        ground_truths: List[str]
    ) -> EvaluationResults:
        """
        Compute all configured metrics.

        Args:
            predictions: List of predicted answers
            ground_truths: List of ground truth answers

        Returns:
            EvaluationResults instance with all metrics
        """
        logger.info(f"Computing metrics for {len(predictions)} predictions")

        results = EvaluationResults(
            accuracy=0.0,
            f1_score=0.0,
            bleu_score=0.0,
            num_samples=len(predictions)
        )

        # Compute each metric
        if self.config.compute_accuracy:
            results.accuracy = self.compute_accuracy(predictions, ground_truths)
            logger.info(f"Accuracy: {results.accuracy:.4f}")

        if self.config.compute_f1:
            results.f1_score = self.compute_f1(predictions, ground_truths)
            logger.info(f"F1 Score: {results.f1_score:.4f}")

        if self.config.compute_bleu:
            results.bleu_score = self.compute_bleu(predictions, ground_truths)
            logger.info(f"BLEU Score: {results.bleu_score:.4f}")

        if self.config.compute_rouge:
            rouge_scores = self.compute_rouge(predictions, ground_truths)
            results.rouge1_score = rouge_scores['rouge1']
            results.rougeL_score = rouge_scores['rougeL']

            if results.rouge1_score is not None:
                logger.info(f"ROUGE-1: {results.rouge1_score:.4f}")
                logger.info(f"ROUGE-L: {results.rougeL_score:.4f}")

        return results
