# Copyright (c) Xiaomi, Inc. All rights reserved.
"""VQA Evaluator using text similarity metrics.

This module provides various text similarity metrics for evaluating
VQA (Visual Question Answering) model outputs without requiring
a large language model for scoring.
"""

import re
import string
from collections import Counter
from typing import List, Dict, Any, Tuple, Optional
import numpy as np


def normalize_text(text: str) -> str:
    """Normalize text for comparison.
    
    Args:
        text: Input text string.
        
    Returns:
        Normalized text (lowercase, stripped punctuation, etc.)
    """
    if not isinstance(text, str):
        return ""
    
    # Lowercase
    text = text.lower()
    
    # Remove punctuation
    text = text.translate(str.maketrans("", "", string.punctuation))
    
    # Remove extra whitespace
    text = " ".join(text.split())
    
    return text


def get_ngrams(text: str, n: int = 1) -> List[str]:
    """Extract n-grams from text.
    
    Args:
        text: Input text string.
        n: Number of grams.
        
    Returns:
        List of n-grams.
    """
    words = text.split()
    if len(words) < n:
        return words
    return [" ".join(words[i:i+n]) for i in range(len(words) - n + 1)]


def compute_bleu(prediction: str, reference: str, max_n: int = 4) -> float:
    """Compute BLEU score between prediction and reference.
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        max_n: Maximum n-gram order.
        
    Returns:
        BLEU score (0-1).
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)
    
    if not pred_norm or not ref_norm:
        return 0.0
    
    pred_ngrams = []
    ref_ngrams = []
    
    for n in range(1, max_n + 1):
        pred_ngrams.append(Counter(get_ngrams(pred_norm, n)))
        ref_ngrams.append(Counter(get_ngrams(ref_norm, n)))
    
    # Compute n-gram precisions
    precisions = []
    for n in range(max_n):
        pred_counts = pred_ngrams[n]
        ref_counts = ref_ngrams[n]
        
        if len(pred_counts) == 0:
            precisions.append(0.0)
            continue
        
        # Clipped counts
        clipped_counts = {
            ngram: min(count, ref_counts[ngram]) 
            for ngram, count in pred_counts.items()
        }
        
        total = sum(pred_counts.values())
        clipped_total = sum(clipped_counts.values())
        
        if total == 0:
            precisions.append(0.0)
        else:
            precisions.append(clipped_total / total)
    
    # Geometric mean of precisions
    if any(p == 0 for p in precisions):
        return 0.0
    
    log_precisions = [np.log(p) if p > 0 else -float('inf') for p in precisions]
    bleu = np.exp(np.mean(log_precisions))
    
    # Brevity penalty
    pred_len = len(pred_norm.split())
    ref_len = len(ref_norm.split())
    
    if pred_len < ref_len:
        brevity_penalty = np.exp(1 - ref_len / pred_len) if pred_len > 0 else 0
    else:
        brevity_penalty = 1.0
    
    return brevity_penalty * bleu


def compute_rouge_l(prediction: str, reference: str) -> float:
    """Compute ROUGE-L score (based on longest common subsequence).
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        
    Returns:
        ROUGE-L F1 score (0-1).
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)
    
    if not pred_norm or not ref_norm:
        return 0.0
    
    pred_words = pred_norm.split()
    ref_words = ref_norm.split()
    
    # Compute LCS length
    m, n = len(pred_words), len(ref_words)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_words[i-1] == ref_words[j-1]:
                dp[i][j] = dp[i-1][j-1] + 1
            else:
                dp[i][j] = max(dp[i-1][j], dp[i][j-1])
    
    lcs_len = dp[m][n]
    
    # Compute precision and recall
    if m == 0 or n == 0:
        return 0.0
    
    precision = lcs_len / m
    recall = lcs_len / n
    
    # F1 score
    if precision + recall == 0:
        return 0.0
    
    f1 = 2 * precision * recall / (precision + recall)
    return f1


def compute_edit_distance_similarity(prediction: str, reference: str) -> float:
    """Compute similarity based on Levenshtein edit distance.
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        
    Returns:
        Similarity score (0-1), where 1 means identical.
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)
    
    if not pred_norm and not ref_norm:
        return 1.0
    if not pred_norm or not ref_norm:
        return 0.0
    
    # Compute edit distance
    m, n = len(pred_norm), len(ref_norm)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    
    for i in range(m + 1):
        dp[i][0] = i
    for j in range(n + 1):
        dp[0][j] = j
    
    for i in range(1, m + 1):
        for j in range(1, n + 1):
            if pred_norm[i-1] == ref_norm[j-1]:
                dp[i][j] = dp[i-1][j-1]
            else:
                dp[i][j] = 1 + min(dp[i-1][j], dp[i][j-1], dp[i-1][j-1])
    
    edit_distance = dp[m][n]
    max_len = max(m, n)
    
    return 1 - edit_distance / max_len if max_len > 0 else 1.0


def compute_exact_match(prediction: str, reference: str) -> float:
    """Compute exact match score.
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        
    Returns:
        1.0 if exact match, 0.0 otherwise.
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)
    return 1.0 if pred_norm == ref_norm else 0.0


def compute_containment_score(prediction: str, reference: str) -> float:
    """Compute how much of the reference is contained in the prediction.
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        
    Returns:
        Containment score (0-1).
    """
    pred_norm = normalize_text(prediction)
    ref_norm = normalize_text(reference)
    
    if not ref_norm:
        return 1.0
    if not pred_norm:
        return 0.0
    
    pred_words = set(pred_norm.split())
    ref_words = set(ref_norm.split())
    
    if len(ref_words) == 0:
        return 1.0
    
    return len(pred_words & ref_words) / len(ref_words)


def compute_vqa_score(
    prediction: str, 
    reference: str,
    weights: Optional[Dict[str, float]] = None
) -> Dict[str, float]:
    """Compute comprehensive VQA similarity score.
    
    Args:
        prediction: Predicted text.
        reference: Reference (ground truth) text.
        weights: Weights for each metric. Default weights are balanced.
        
    Returns:
        Dictionary containing individual scores and combined score.
    """
    if weights is None:
        weights = {
            'bleu': 0.25,
            'rouge_l': 0.25,
            'edit_distance': 0.20,
            'containment': 0.15,
            'exact_match': 0.15,
        }
    
    scores = {
        'bleu': compute_bleu(prediction, reference),
        'rouge_l': compute_rouge_l(prediction, reference),
        'edit_distance': compute_edit_distance_similarity(prediction, reference),
        'containment': compute_containment_score(prediction, reference),
        'exact_match': compute_exact_match(prediction, reference),
    }
    
    # Compute weighted average
    combined = sum(scores[k] * weights[k] for k in weights.keys())
    scores['combined'] = combined
    
    return scores


def evaluate_vqa_results(
    vqa_results: List[List[Dict[str, Any]]],
    verbose: bool = False
) -> Dict[str, Any]:
    """Evaluate VQA results.
    
    Args:
        vqa_results: List of samples, each sample is a list of question dicts.
                     Each question dict should have 'Q', 'A', and 'gt' keys.
        verbose: Whether to print detailed results.
        
    Returns:
        Evaluation results dictionary.
    """
    all_scores = []
    question_type_scores = {}
    
    for sample_idx, sample in enumerate(vqa_results):
        sample_scores = []
        
        for q_idx, question in enumerate(sample):
            # Handle both list and dict formats
            if isinstance(question, list):
                # Old format: [{'Q': ...}, {'A': ...}, {'gt': ...}]
                q_dict = {}
                for item in question:
                    q_dict.update(item)
            else:
                # New format: {'Q': ..., 'A': ..., 'gt': ...}
                q_dict = question
            
            prediction = q_dict.get('A', '')
            reference = q_dict.get('gt', '')
            question_text = q_dict.get('Q', '')
            
            # Handle list predictions/references
            if isinstance(prediction, list):
                prediction = prediction[0] if prediction else ""
            if isinstance(reference, list):
                reference = reference[0] if reference else ""
            
            scores = compute_vqa_score(prediction, reference)
            scores['question'] = question_text[:50] + "..." if len(question_text) > 50 else question_text
            scores['prediction'] = prediction[:100] + "..." if len(prediction) > 100 else prediction
            scores['reference'] = reference[:100] + "..." if len(reference) > 100 else reference
            
            sample_scores.append(scores)
            all_scores.append(scores)
            
            # Categorize by question type
            q_type = categorize_question(question_text)
            if q_type not in question_type_scores:
                question_type_scores[q_type] = []
            question_type_scores[q_type].append(scores)
        
        if verbose:
            print(f"Sample {sample_idx}: avg combined score = {np.mean([s['combined'] for s in sample_scores]):.4f}")
    
    # Aggregate results
    if not all_scores:
        return {"error": "No results to evaluate"}
    
    results = {
        'total_samples': len(vqa_results),
        'total_questions': len(all_scores),
        'overall': {
            metric: np.mean([s[metric] for s in all_scores])
            for metric in ['bleu', 'rouge_l', 'edit_distance', 'containment', 'exact_match', 'combined']
        },
        'by_question_type': {},
    }
    
    for q_type, scores in question_type_scores.items():
        results['by_question_type'][q_type] = {
            'count': len(scores),
            'combined_score': np.mean([s['combined'] for s in scores]),
            'bleu': np.mean([s['bleu'] for s in scores]),
            'rouge_l': np.mean([s['rouge_l'] for s in scores]),
        }
    
    if verbose:
        print("\n" + "="*60)
        print("VQA Evaluation Results")
        print("="*60)
        print(f"Total samples: {results['total_samples']}")
        print(f"Total questions: {results['total_questions']}")
        print("\nOverall Scores:")
        for metric, value in results['overall'].items():
            print(f"  {metric}: {value:.4f}")
        print("\nBy Question Type:")
        for q_type, metrics in results['by_question_type'].items():
            print(f"  {q_type} ({metrics['count']} questions):")
            print(f"    Combined: {metrics['combined_score']:.4f}")
            print(f"    BLEU: {metrics['bleu']:.4f}, ROUGE-L: {metrics['rouge_l']:.4f}")
    
    return results


def categorize_question(question: str) -> str:
    """Categorize question into types.
    
    Args:
        question: Question text.
        
    Returns:
        Question type category.
    """
    question_lower = question.lower()
    
    if any(word in question_lower for word in ['describe', 'summary', 'overview', 'conditions']):
        return 'scene_description'
    elif any(word in question_lower for word in ['critical', 'object', 'impact', 'influence']):
        return 'critical_objects'
    elif any(word in question_lower for word in ['behavior', 'reason', 'why', 'decision']):
        return 'reasoning'
    elif any(word in question_lower for word in ['planning', 'trajectory', 'plan']):
        return 'planning'
    else:
        return 'other'


def save_evaluation_results(results: Dict[str, Any], output_path: str) -> None:
    """Save evaluation results to a JSON file.
    
    Args:
        results: Evaluation results dictionary.
        output_path: Path to save results.
    """
    import json
    
    # Convert numpy types to Python types
    def convert_numpy(obj):
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        elif isinstance(obj, (np.float32, np.float64)):
            return float(obj)
        elif isinstance(obj, (np.int32, np.int64)):
            return int(obj)
        elif isinstance(obj, dict):
            return {k: convert_numpy(v) for k, v in obj.items()}
        elif isinstance(obj, list):
            return [convert_numpy(v) for v in obj]
        return obj
    
    results_clean = convert_numpy(results)
    
    with open(output_path, 'w') as f:
        json.dump(results_clean, f, indent=2)
    
    print(f"Evaluation results saved to: {output_path}")


if __name__ == "__main__":
    # Example usage
    example_results = [
        [
            {
                'Q': 'What can you observe from the provided images regarding the driving conditions?',
                'A': ['The scene depicts a nighttime urban street illuminated by streetlights.'],
                'gt': 'The scene depicts a nighttime urban street, wet from recent rain, reflecting the glow of streetlights and vehicle headlights.'
            },
            {
                'Q': 'Where are the critical objects in the scene and what impact do they have on the ego vehicle?',
                'A': ['Car at 24.39 meters ahead.'],
                'gt': 'Car at <2.78, 24.39> is 24.39 meters ahead and may impact following distance.'
            },
            {
                'Q': 'Please describe your driving behavior and explain the reasons.',
                'A': ['You should keep and lane follow.'],
                'gt': 'You should keep lane follow. The decision to maintain speed and follow the lane is appropriate.'
            }
        ]
    ]
    
    results = evaluate_vqa_results(example_results, verbose=True)
    print(f"\nCombined Score: {results['overall']['combined']:.4f}")
