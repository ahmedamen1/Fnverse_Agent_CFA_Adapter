#!/usr/bin/env python3
"""
Inference script for FinVerse CFA Level 1 Adapter.

This script can be used for:
1. Single question inference
2. Interactive mode
3. Batch inference from file
"""

import sys
import argparse
import logging
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config import Config
from src.models import ModelLoader
from src.inference import Predictor


def setup_logging(verbose: bool = False):
    """Configure logging for inference."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
        handlers=[logging.StreamHandler(sys.stdout)]
    )


def single_inference(predictor, question: str):
    """Run inference on a single question."""
    logger = logging.getLogger(__name__)

    logger.info("Running inference...")
    prediction = predictor.predict_single(question)

    print("\n" + "="*60)
    print("QUESTION:")
    print(question)
    print("\n" + "-"*60)
    print("PREDICTED ANSWER:")
    print(prediction)
    print("="*60 + "\n")


def interactive_mode(predictor):
    """Run in interactive mode."""
    predictor.interactive_predict()


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(
        description="FinVerse CFA Level 1 Adapter - Inference"
    )

    parser.add_argument(
        '--model-path',
        type=str,
        default=None,
        help='Path to fine-tuned model (default: output/cfa_model)'
    )

    parser.add_argument(
        '--question',
        type=str,
        help='CFA question to answer'
    )

    parser.add_argument(
        '--interactive',
        action='store_true',
        help='Run in interactive mode'
    )

    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Enable verbose logging'
    )

    return parser.parse_args()


def main():
    """Main inference pipeline."""
    args = parse_args()
    setup_logging(verbose=args.verbose)
    logger = logging.getLogger(__name__)

    logger.info("="*60)
    logger.info("FinVerse CFA Level 1 Adapter - Inference")
    logger.info("="*60)

    try:
        # 1. Load configuration
        logger.info("Loading configuration")
        config = Config()

        # 2. Determine model path
        if args.model_path:
            model_path = args.model_path
        else:
            model_path = str(config.get_model_save_path("cfa_model"))

        if not Path(model_path).exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. "
                "Please run training first or specify --model-path."
            )

        # 3. Load model
        logger.info(f"Loading model from {model_path}")
        model_loader = ModelLoader(config)
        model, tokenizer = model_loader.load_for_inference(model_path)

        # 4. Create predictor
        predictor = Predictor(model, tokenizer, config)

        # 5. Run inference
        if args.interactive:
            interactive_mode(predictor)
        elif args.question:
            single_inference(predictor, args.question)
        else:
            logger.error(
                "Please specify either --question or --interactive mode"
            )
            sys.exit(1)

    except FileNotFoundError as e:
        logger.error(f"\nFile not found: {e}")
        sys.exit(1)

    except Exception as e:
        logger.error(f"\nUnexpected error: {e}", exc_info=True)
        sys.exit(1)


if __name__ == "__main__":
    main()
