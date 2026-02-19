#!/usr/bin/env python3
"""
Training script for FinVerse CFA Level 1 Adapter.

This script:
1. Prepares the training data
2. Loads the base model with LoRA
3. Trains the adapter
4. Saves the fine-tuned model
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.data import DataPreparator
from src.models import ModelLoader, FinVerseTrainer


def setup_logging():
    """Configure logging for training."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[
            logging.StreamHandler(sys.stdout),
            logging.FileHandler('training.log')
        ]
    )


def main():
    """Main training pipeline."""
    setup_logging()
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("FinVerse CFA Level 1 Adapter - Training Pipeline")
    logger.info("="*60)

    try:
        # 1. Load configuration
        logger.info("Step 1: Loading configuration")
        config = Config()
        config.validate()
        logger.info(f"Model: {config.model.model_name}")
        logger.info(f"Epochs: {config.training.num_train_epochs}")
        logger.info(f"Output: {config.get_output_dir()}")

        # 2. Prepare data
        logger.info("\nStep 2: Preparing data")
        data_prep = DataPreparator(config.data)
        train_path, test_path = data_prep.prepare()

        # 3. Load dataset
        logger.info("\nStep 3: Loading training dataset")
        train_dataset = data_prep.load_train_dataset()
        logger.info(f"Training samples: {len(train_dataset)}")

        # 4. Load model
        logger.info("\nStep 4: Loading model with LoRA")
        model_loader = ModelLoader(config)
        model, tokenizer = model_loader.load_for_training()

        # 5. Train
        logger.info("\nStep 5: Training model")
        trainer = FinVerseTrainer(config)
        model = trainer.train(model, tokenizer, train_dataset)

        # 6. Save
        logger.info("\nStep 6: Saving fine-tuned model")
        trainer.save_checkpoint(model, tokenizer, checkpoint_name="cfa_model")

        logger.info("\n" + "="*60)
        logger.info("Training completed successfully!")
        logger.info(f"Model saved to: {config.get_model_save_path('cfa_model')}")
        logger.info("="*60)

    except FileNotFoundError as e:
        logger.error(f"\nData file not found: {e}")
        logger.error(
            "Please ensure the CFA dataset is available. "
            "See README.md for data format requirements."
        )
        sys.exit(1)

    except ValueError as e:
        logger.error(f"\nConfiguration error: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"\nUnexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
