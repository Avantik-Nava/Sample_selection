import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .base import BaseSelectionTechnique
from .uncertainty import UncertaintySelection
from .diversity import DiversitySelection
from .density import DensitySelection
from .stratified import StratifiedSelection
import logging

logger = logging.getLogger(__name__)


class HybridSelection(BaseSelectionTechnique):
    """
    Hybrid Sample Selection (Combined Multi-Technique)
    
    This technique COMBINES multiple selection techniques using weighted scoring.
    It leverages the strengths of each individual technique while mitigating weaknesses.
    
    How it works:
    1. Run each technique independently
    2. Each technique assigns a score to every sample
    3. Combine scores using weighted average
    4. Select top-K samples based on combined score
    
    Weight Configuration:
    - Uncertainty: 35% (focus on hard examples)
    - Diversity: 30% (ensure coverage)
    - Density: 20% (representative samples)
    - Stratified: 15% (class balance)
    
    Example:
        Sample #1234:
        - Uncertainty score: 0.8 (hard example) × 0.35 = 0.28
        - Diversity score: 0.6 (moderately diverse) × 0.30 = 0.18
        - Density score: 0.4 (not near centroid) × 0.20 = 0.08
        - Stratified score: 0.9 (from minority class) × 0.15 = 0.135
        
        Combined score: 0.28 + 0.18 + 0.08 + 0.135 = 0.675
        
        This sample is SELECTED because it's hard, diverse, AND from minority class!
    
    Why Hybrid works better:
    - Uncertainty alone might select outliers
    - Diversity alone might miss hard examples
    - Density alone might be biased
    - Hybrid balances ALL objectives
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Hybrid Selection",
            description="Combine multiple techniques using weighted scoring"
        )
        
        # Initialize sub-techniques
        self.uncertainty = UncertaintySelection(config)
        self.diversity = DiversitySelection(config)
        self.density = DensitySelection(config)
        self.stratified = StratifiedSelection(config)
        
    def select(
        self,
        embeddings: np.ndarray,
        img_ids: np.ndarray,
        scores_df: pd.DataFrame,
        target_samples: int,
        class_labels: np.ndarray = None,
        multi_labels: np.ndarray = None,
        class_allocation: dict = None,
        **kwargs
    ) -> Dict:
        """
        Select samples using hybrid approach
        
        Args:
            embeddings: Array of shape (n_samples, 512)
            img_ids: Array of image IDs
            scores_df: DataFrame with confidence scores
            target_samples: Total samples to select
            
        Returns:
            Dict with selection results
        """
        self._log_start()
        self.validate_inputs(embeddings, img_ids, scores_df, target_samples)
        
        # Get weights from config
        weights = {
            'uncertainty': self.config.hybrid.uncertainty_weight,
            'diversity': self.config.hybrid.diversity_weight,
            'density': self.config.hybrid.density_weight,
            'stratified': self.config.hybrid.stratified_weight
        }
        
        logger.info(f"Hybrid weights: {weights}")
        
        # Run each technique
        logger.info("Running Uncertainty selection...")
        uncertainty_result = self.uncertainty.select(
            embeddings, img_ids, scores_df, target_samples
        )
        
        logger.info("Running Diversity selection...")
        diversity_result = self.diversity.select(
            embeddings, img_ids, scores_df, target_samples
        )
        
        logger.info("Running Density selection...")
        density_result = self.density.select(
            embeddings, img_ids, scores_df, target_samples
        )
        
        logger.info("Running Stratified selection...")
        stratified_result = self.stratified.select(
            embeddings, img_ids, scores_df, target_samples,
            class_labels=class_labels, multi_labels=multi_labels,
            class_allocation=class_allocation
        )
        
        # Normalize scores from each technique to [0, 1]
        # Expand to full-length arrays (unselected = 0)
        n_total = len(embeddings)
        
        uncertainty_full = np.zeros(n_total)
        uncertainty_full[uncertainty_result['selected_indices']] = uncertainty_result['scores']
        
        diversity_full = np.zeros(n_total)
        diversity_full[diversity_result['selected_indices']] = diversity_result['scores']
        
        density_full = np.zeros(n_total)
        density_full[density_result['selected_indices']] = density_result['scores']
        
        stratified_full = np.zeros(n_total)
        stratified_full[stratified_result['selected_indices']] = stratified_result['scores']
        
        uncertainty_scores = self._normalize_scores(uncertainty_full)
        diversity_scores = self._normalize_scores(diversity_full)
        density_scores = self._normalize_scores(density_full)
        stratified_scores = self._normalize_scores(stratified_full)
        
        # Compute weighted combination
        combined_scores = (
            weights['uncertainty'] * uncertainty_scores +
            weights['diversity'] * diversity_scores +
            weights['density'] * density_scores +
            weights['stratified'] * stratified_scores
        )
        
        logger.info(f"Combined scores: min={combined_scores.min():.4f}, "
                    f"max={combined_scores.max():.4f}, mean={combined_scores.mean():.4f}")
        
        # Select top-K samples
        n_select = min(target_samples, len(embeddings))
        top_k_indices = np.argsort(combined_scores)[::-1][:n_select]
        
        # Get scores and IDs
        selected_scores = combined_scores[top_k_indices]
        selected_img_ids = img_ids[top_k_indices]
        
        # Compute technique agreement
        agreement_metrics = self._compute_agreement(
            uncertainty_result['selected_indices'],
            diversity_result['selected_indices'],
            density_result['selected_indices'],
            stratified_result['selected_indices'],
            top_k_indices
        )
        
        # Create metadata
        metadata = {
            'weights': weights,
            'technique_results': {
                'uncertainty': {
                    'n_selected': uncertainty_result['n_selected'],
                    'mean_score': float(np.mean(uncertainty_result['scores']))
                },
                'diversity': {
                    'n_selected': diversity_result['n_selected'],
                    'mean_score': float(np.mean(diversity_result['scores']))
                },
                'density': {
                    'n_selected': density_result['n_selected'],
                    'mean_score': float(np.mean(density_result['scores']))
                },
                'stratified': {
                    'n_selected': stratified_result['n_selected'],
                    'mean_score': float(np.mean(stratified_result['scores']))
                }
            },
            'combined_stats': {
                'min': float(combined_scores.min()),
                'max': float(combined_scores.max()),
                'mean': float(combined_scores.mean()),
                'std': float(combined_scores.std())
            },
            'agreement_metrics': agreement_metrics
        }
        
        self._log_end(n_select)
        
        return self.format_results(
            selected_indices=top_k_indices,
            selected_ids=selected_img_ids,
            scores=selected_scores,
            metadata=metadata
        )
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """
        Normalize scores to [0, 1] range
        
        Formula: normalized = (score - min) / (max - min)
        
        Example:
            scores = [2, 4, 6, 8, 10]
            normalized = [0, 0.25, 0.5, 0.75, 1.0]
        """
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score - min_score < 1e-10:
            return np.ones_like(scores) * 0.5
        
        return (scores - min_score) / (max_score - min_score)
    
    def _compute_agreement(
        self,
        uncertainty_indices: np.ndarray,
        diversity_indices: np.ndarray,
        density_indices: np.ndarray,
        stratified_indices: np.ndarray,
        final_indices: np.ndarray
    ) -> Dict:
        """
        Compute how much techniques agree on selected samples
        
        High agreement = techniques select similar samples
        Low agreement = techniques select different samples (good for diversity)
        """
        # Convert to sets for intersection
        uncertainty_set = set(uncertainty_indices)
        diversity_set = set(diversity_indices)
        density_set = set(density_indices)
        stratified_set = set(stratified_indices)
        final_set = set(final_indices)
        
        # Compute overlap with final selection
        overlap = {
            'uncertainty_overlap': len(uncertainty_set & final_set) / len(final_set),
            'diversity_overlap': len(diversity_set & final_set) / len(final_set),
            'density_overlap': len(density_set & final_set) / len(final_set),
            'stratified_overlap': len(stratified_set & final_set) / len(final_set)
        }
        
        # Compute pairwise agreement
        all_sets = [uncertainty_set, diversity_set, density_set, stratified_set]
        pairwise_agreements = []
        
        for i in range(len(all_sets)):
            for j in range(i + 1, len(all_sets)):
                intersection = len(all_sets[i] & all_sets[j])
                union = len(all_sets[i] | all_sets[j])
                iou = intersection / union if union > 0 else 0
                pairwise_agreements.append(iou)
        
        return {
            'overlap_with_final': overlap,
            'mean_pairwise_iou': float(np.mean(pairwise_agreements)),
            'technique_diversity': 1.0 - float(np.mean(pairwise_agreements))
        }
    
    def get_technique_info(self) -> Dict:
        """Get detailed technique information"""
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Hybrid',
            'parameters': {
                'uncertainty_weight': self.config.hybrid.uncertainty_weight,
                'diversity_weight': self.config.hybrid.diversity_weight,
                'density_weight': self.config.hybrid.density_weight,
                'stratified_weight': self.config.hybrid.stratified_weight,
                'combination_method': self.config.hybrid.combination_method
            },
            'algorithm': [
                '1. Run Uncertainty selection → get scores',
                '2. Run Diversity selection → get scores',
                '3. Run Density selection → get scores',
                '4. Run Stratified selection → get scores',
                '5. Normalize all scores to [0, 1]',
                '6. Compute weighted average: w1*S1 + w2*S2 + w3*S3 + w4*S4',
                '7. Select top-K samples by combined score'
            ],
            'weights_justification': {
                'uncertainty': '0.35 - Hard examples improve model most',
                'diversity': '0.30 - Coverage ensures no blind spots',
                'density': '0.20 - Representative samples for stability',
                'stratified': '0.15 - Balance prevents class bias'
            },
            'strengths': [
                'Balances multiple objectives',
                'More robust than single technique',
                'Reduces individual technique bias',
                'Customizable weights'
            ],
            'weaknesses': [
                'More complex to implement',
                'Requires tuning weights',
                'Computationally expensive'
            ],
            'best_for': [
                'When no single technique is optimal',
                'Complex datasets with multiple challenges',
                'Production systems requiring robustness'
            ]
        }
