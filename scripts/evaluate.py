#!/usr/bin/env python3
"""
Evaluation script for FinVerse CFA Level 1 Adapter.

This script:
1. Loads the fine-tuned model
2. Runs inference on test set
3. Computes evaluation metrics
4. Saves predictions and results
"""

import sys
import json
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.data import DataPreparator
from src.models import ModelLoader
from src.inference import Predictor
from src.evaluation import MetricsCalculator


def setup_logging():
    """Configure logging for evaluation."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('evaluation.log')
        ]
    )


def save_predictions(predictions, ground_truths, output_file):
    """Save predictions to JSONL file."""
    with open(output_file, 'w', encoding='utf-8') as f:
        for pred, gt in zip(predictions, ground_truths):
            entry = {
                'ground_truth': gt,
                'prediction': pred
            }
            f.write(json.dumps(entry) + '\n')


def main():
    """Main evaluation pipeline."""
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("FinVerse CFA Level 1 Adapter - Evaluation Pipeline")
    logger.info("="*60)

    try:
        # 1. Load configuration
        logger.info("Step 1: Loading configuration")
        config = Config()

        # 2. Check if model exists
        model_path = config.get_model_save_path("cfa_model")
        if not model_path.exists():
            raise FileNotFoundError(
                f"Fine-tuned model not found at {model_path}. "
                "Please run training first."
            )

        # 3. Load test data
        logger.info("\nStep 2: Loading test dataset")
        data_prep = DataPreparator(config.data)
        test_dataset = data_prep.load_test_dataset()
        logger.info(f"Test samples: {len(test_dataset)}")

        # 4. Load model
        logger.info("\nStep 3: Loading fine-tuned model")
        model_loader = ModelLoader(config)
        model, tokenizer = model_loader.load_for_inference(str(model_path))

        # 5. Create predictor
        logger.info("\nStep 4: Initializing predictor")
        predictor = Predictor(model, tokenizer, config)

        # 6. Generate predictions
        logger.info("\nStep 5: Generating predictions")
        results = predictor.predict_from_dataset(test_dataset)

        predictions = [r['prediction'] for r in results]
        ground_truths = [r['ground_truth'] for r in results]

        # 7. Compute metrics
        logger.info("\nStep 6: Computing metrics")
        metrics_calc = MetricsCalculator(config.evaluation)
        eval_results = metrics_calc.compute_all_metrics(predictions, ground_truths)

        # 8. Save results
        logger.info("\nStep 7: Saving results")
        output_dir = config.get_output_dir()

        # Save predictions
        pred_file = output_dir / config.evaluation.predictions_file
        save_predictions(predictions, ground_truths, pred_file)
        logger.info(f"Predictions saved to: {pred_file}")

        # Save metrics
        metrics_file = output_dir / config.evaluation.metrics_file
        with open(metrics_file, 'w', encoding='utf-8') as f:
            f.write(eval_results.to_json())
        logger.info(f"Metrics saved to: {metrics_file}")

        # 9. Display results
        logger.info("\n" + "="*60)
        logger.info("EVALUATION RESULTS")
        logger.info("="*60)
        print(eval_results)
        logger.info("="*60)

    except FileNotFoundError as e:
        logger.error(f"\nFile not found: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"\nUnexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
