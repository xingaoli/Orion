#!/usr/bin/env python
# Copyright (c) Xiaomi, Inc. All rights reserved.
"""VQA Evaluation Script.

This script loads VQA results from a JSON file and evaluates them
using text similarity metrics.

Usage:
    python evaluate_vqa.py --results_path path/to/vqa_results.json
    python evaluate_vqa.py --results_path path/to/vqa_results.json --save_path eval_results.json
"""

import argparse
import json
import os
import sys

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from orion.eval.vqa_evaluator import (
    evaluate_vqa_results,
    save_evaluation_results,
)


def load_vqa_results(results_path: str) -> list:
    """Load VQA results from JSON file.
    
    Args:
        results_path: Path to the VQA results JSON file.
        
    Returns:
        Loaded VQA results.
    """
    with open(results_path, 'r', encoding='utf-8') as f:
        results = json.load(f)
    
    print(f"Loaded VQA results from: {results_path}")
    print(f"Number of samples: {len(results)}")
    
    # Inspect first sample to verify format
    if len(results) > 0:
        first_sample = results[0]
        print(f"Questions per sample: {len(first_sample)}")
        if len(first_sample) > 0:
            first_question = first_sample[0]
            if isinstance(first_question, dict):
                print(f"Question format keys: {list(first_question.keys())}")
    
    return results


def main():
    parser = argparse.ArgumentParser(description='Evaluate VQA results using text similarity metrics.')
    parser.add_argument(
        '--results_path',
        type=str,
        required=True,
        help='Path to the VQA results JSON file'
    )
    parser.add_argument(
        '--save_path',
        type=str,
        default=None,
        help='Path to save evaluation results (optional)'
    )
    parser.add_argument(
        '--verbose',
        action='store_true',
        help='Print detailed evaluation results'
    )
    
    args = parser.parse_args()
    
    # Load results
    vqa_results = load_vqa_results(args.results_path)
    
    # Evaluate
    print("\n" + "="*60)
    print("Starting VQA Evaluation")
    print("="*60 + "\n")
    
    eval_results = evaluate_vqa_results(vqa_results, verbose=args.verbose)
    
    # Print summary
    print("\n" + "="*60)
    print("Evaluation Summary")
    print("="*60)
    print(f"Total Samples: {eval_results.get('total_samples', 'N/A')}")
    print(f"Total Questions: {eval_results.get('total_questions', 'N/A')}")
    
    if 'overall' in eval_results:
        print("\nOverall Scores:")
        for metric, value in eval_results['overall'].items():
            if isinstance(value, float):
                print(f"  {metric}: {value:.4f}")
    
    if 'by_question_type' in eval_results:
        print("\nScores by Question Type:")
        for q_type, metrics in eval_results['by_question_type'].items():
            print(f"  {q_type}:")
            print(f"    Count: {metrics.get('count', 'N/A')}")
            if 'combined_score' in metrics:
                print(f"    Combined Score: {metrics['combined_score']:.4f}")
    
    # Save results if requested
    if args.save_path:
        save_evaluation_results(eval_results, args.save_path)
        print(f"\nEvaluation results saved to: {args.save_path}")
    
    return eval_results


if __name__ == "__main__":
    main()
