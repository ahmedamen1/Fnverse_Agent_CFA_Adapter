"""
Inference engine for making predictions.

This module handles:
- Loading fine-tuned models
- Generating predictions
- Batch inference
"""

import logging
from typing import List, Optional, Dict

import torch

logger = logging.getLogger(__name__)


class Predictor:
    """Handles model inference for CFA questions."""

    def __init__(self, model, tokenizer, config):
        """
        Initialize predictor.

        Args:
            model: Fine-tuned model for inference
            tokenizer: Tokenizer
            config: Config instance with inference settings
        """
        self.model = model
        self.tokenizer = tokenizer
        self.config = config
        self.inference_config = config.inference

        # Set model to evaluation mode
        self.model.eval()

        # Get device
        self.device = next(model.parameters()).device
        logger.info(f"Predictor initialized on device: {self.device}")

    def predict_single(
        self,
        question: str,
        return_full_output: bool = False
    ) -> str:
        """
        Generate prediction for a single question.

        Args:
            question: The CFA question with options
            return_full_output: If True, return full model output

        Returns:
            Predicted answer
        """
        # Format prompt
        prompt = self.inference_config.format_prompt(question)

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.model.max_seq_length
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=self.inference_config.max_new_tokens,
                temperature=self.inference_config.temperature,
                top_p=self.inference_config.top_p,
                do_sample=self.inference_config.do_sample,
                pad_token_id=self.tokenizer.eos_token_id
            )

        # Decode
        full_output = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True
        )

        if return_full_output:
            return full_output

        # Extract answer
        answer = self.inference_config.extract_answer(full_output)
        return answer

    def predict_batch(
        self,
        questions: List[str],
        show_progress: bool = True
    ) -> List[str]:
        """
        Generate predictions for multiple questions.

        Args:
            questions: List of CFA questions
            show_progress: If True, log progress

        Returns:
            List of predicted answers
        """
        predictions = []

        total = len(questions)
        for i, question in enumerate(questions):
            if show_progress and (i + 1) % 10 == 0:
                logger.info(f"Processing {i + 1}/{total}")

            prediction = self.predict_single(question)
            predictions.append(prediction)

        logger.info(f"Generated {len(predictions)} predictions")
        return predictions

    def predict_from_dataset(self, dataset) -> List[Dict[str, str]]:
        """
        Generate predictions for a Hugging Face dataset.

        Args:
            dataset: Dataset with 'context' field

        Returns:
            List of dictionaries with 'question', 'prediction', and 'ground_truth'
        """
        results = []

        for i, example in enumerate(dataset):
            question = example['context']
            ground_truth = example.get('target', '')

            # Generate prediction
            prediction = self.predict_single(question)

            results.append({
                'question': question,
                'prediction': prediction,
                'ground_truth': ground_truth
            })

            if (i + 1) % 10 == 0:
                logger.info(f"Processed {i + 1}/{len(dataset)} examples")

        return results

    def interactive_predict(self):
        """
        Run interactive prediction loop.

        Useful for testing and demonstration.
        """
        print("\n" + "="*60)
        print("FinVerse CFA Level 1 Predictor - Interactive Mode")
        print("="*60)
        print("Enter CFA questions (or 'quit' to exit)\n")

        while True:
            try:
                print("\nQuestion:")
                question = input("> ")

                if question.lower() in ['quit', 'exit', 'q']:
                    print("Exiting...")
                    break

                if not question.strip():
                    continue

                # Generate prediction
                prediction = self.predict_single(question)

                print(f"\nPredicted Answer: {prediction}")

            except KeyboardInterrupt:
                print("\n\nExiting...")
                break
            except Exception as e:
                logger.error(f"Error during prediction: {e}")
                print(f"Error: {e}")
