#!/usr/bin/env python
# Copyright (c) Xiaomi, Inc. All rights reserved.
"""Example: Convert model outputs to VQA evaluation format and evaluate.

This script shows how to:
1. Load model predictions and ground truth answers
2. Convert them to the standard VQA evaluation format
3. Run evaluation and save results
"""

import json
import os
from typing import List, Dict, Any


def convert_to_vqa_format(
    predictions: List[str],
    questions: List[str],
    ground_truth: List[str],
    num_questions_per_sample: int = 3
) -> List[List[Dict[str, Any]]]:
    """Convert model outputs to VQA evaluation format.
    
    Args:
        predictions: List of model predictions (flattened, all samples).
        questions: List of questions (flattened, all samples).
        ground_truth: List of ground truth answers (flattened, all samples).
        num_questions_per_sample: Number of questions per sample.
        
    Returns:
        VQA results in evaluation format.
    """
    assert len(predictions) == len(questions) == len(ground_truth), \
        "Predictions, questions, and ground truth must have the same length"
    
    total_samples = len(predictions) // num_questions_per_sample
    vqa_results = []
    
    for sample_idx in range(total_samples):
        sample_start = sample_idx * num_questions_per_sample
        sample_end = sample_start + num_questions_per_sample
        
        sample_questions = []
        for q_idx in range(sample_start, sample_end):
            question_dict = {
                'Q': questions[q_idx],
                'A': [predictions[q_idx]],  # Wrap in list as shown in the format
                'gt': ground_truth[q_idx]
            }
            sample_questions.append(question_dict)
        
        vqa_results.append(sample_questions)
    
    return vqa_results


def load_model_outputs(prediction_path: str) -> Dict[str, Any]:
    """Load model outputs from JSON file.
    
    Expected format:
    {
        "predictions": [...],
        "questions": [...],
        "ground_truth": [...]
    }
    
    Args:
        prediction_path: Path to model outputs JSON file.
        
    Returns:
        Dictionary containing predictions, questions, and ground truth.
    """
    with open(prediction_path, 'r', encoding='utf-8') as f:
        data = json.load(f)
    
    return {
        'predictions': data.get('predictions', []),
        'questions': data.get('questions', []),
        'ground_truth': data.get('ground_truth', [])
    }


def main():
    # Example usage
    print("="*60)
    print("VQA Format Conversion and Evaluation Example")
    print("="*60)
    
    # Example data (replace with actual file loading)
    example_predictions = [
        "The scene shows a nighttime urban street with streetlights.",
        "There is a car 24 meters ahead in the same lane.",
        "I should maintain lane and follow the traffic.",
        # ... more predictions for sample 2, etc.
    ]
    
    example_questions = [
        "What can you observe from the provided images regarding the driving conditions?",
        "Where are the critical objects in the scene and what impact do they have on the ego vehicle?",
        "Please describe your driving behavior and explain the reasons.",
        # ... more questions for sample 2, etc.
    ]
    
    example_ground_truth = [
        "The scene depicts a nighttime urban street, wet from recent rain, reflecting the glow of streetlights.",
        "Car at <2.78, 24.39> is 24.39 meters ahead and may impact following distance.",
        "You should keep lane follow. The decision to maintain speed and follow the lane is appropriate.",
        # ... more ground truth for sample 2, etc.
    ]
    
    # Convert to evaluation format
    vqa_results = convert_to_vqa_format(
        predictions=example_predictions,
        questions=example_questions,
        ground_truth=example_ground_truth,
        num_questions_per_sample=3
    )
    
    print(f"\nConverted {len(vqa_results)} samples to evaluation format")
    
    # Save intermediate results (optional)
    intermediate_path = "vqa_results_intermediate.json"
    with open(intermediate_path, 'w', encoding='utf-8') as f:
        json.dump(vqa_results, f, indent=2, ensure_ascii=False)
    print(f"Intermediate results saved to: {intermediate_path}")
    
    # Now evaluate
    from orion.eval.vqa_evaluator import evaluate_vqa_results
    
    eval_results = evaluate_vqa_results(vqa_results, verbose=True)
    
    print(f"\nFinal Combined Score: {eval_results['overall']['combined']:.4f}")


if __name__ == "__main__":
    main()
