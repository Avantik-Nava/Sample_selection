import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .base import BaseSelectionTechnique
import logging

logger = logging.getLogger(__name__)


class UncertaintySelection(BaseSelectionTechnique):
    """
    Uncertainty-Based Sample Selection
    
    This technique selects samples where the model is MOST UNCERTAIN/CONFUSED.
    The idea is that training on hard/uncertain examples improves model robustness.
    
    Three uncertainty measures:
    
    1. ENTROPY: Measures overall uncertainty in prediction
       - High entropy = model is very uncertain (all classes equally likely)
       - Low entropy = model is confident (one class dominates)
       
       Formula: H(p) = -sum(p_i * log(p_i))
       
       Example:
         Prediction: [0.25, 0.25, 0.25, 0.25] → H = 1.386 (HIGH entropy - uncertain)
         Prediction: [0.90, 0.05, 0.03, 0.02] → H = 0.325 (LOW entropy - confident)
    
    2. LEAST CONFIDENCE: Selects samples with lowest max probability
       - Measures gap between top prediction and 100% confidence
       
       Formula: 1 - max(p_i)
       
       Example:
         Prediction: [0.40, 0.35, 0.15, 0.10] → LC = 1 - 0.40 = 0.60 (UNCERTAIN)
         Prediction: [0.95, 0.03, 0.01, 0.01] → LC = 1 - 0.95 = 0.05 (CONFIDENT)
    
    3. MARGIN SAMPLING: Measures gap between top-2 predictions
       - Small margin = model confused between 2 classes
       
       Formula: p_1 - p_2 (difference between top-2 probabilities)
       
       Example:
         Prediction: [0.45, 0.43, 0.07, 0.05] → Margin = 0.02 (CONFUSED)
         Prediction: [0.90, 0.05, 0.03, 0.02] → Margin = 0.85 (CERTAIN)
    
    Why these work:
    - Models learn most from examples they get WRONG or are UNCERTAIN about
    - Easy examples (high confidence) don't teach the model much
    - Hard examples (low confidence) force the model to learn better features
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Uncertainty-Based Selection",
            description="Select samples where model is most uncertain (entropy/least_confidence/margin)"
        )
        
    def select(
        self,
        embeddings: np.ndarray,
        img_ids: np.ndarray,
        scores_df: pd.DataFrame,
        target_samples: int,
        class_labels: np.ndarray = None,
        class_allocation: dict = None,
        **kwargs
    ) -> Dict:
        """
        Select samples using uncertainty-based approach
        
        Args:
            embeddings: Array of shape (n_samples, 512)
            img_ids: Array of image IDs
            scores_df: DataFrame with columns: img_id, max_conf, mean_conf, num_dets
            target_samples: Total samples to select
            
        Returns:
            Dict with selection results
            
        Example:
            # Using scores_df which has max_conf (model confidence)
            # We INVERT confidence to get uncertainty
            # Low confidence = High uncertainty = Selected
        """
        self._log_start()
        self.validate_inputs(embeddings, img_ids, scores_df, target_samples)
        
        # Get parameters
        methods = self.config.uncertainty.methods
        top_k_ratio = self.config.uncertainty.top_k_ratio
        
        logger.info(f"Uncertainty methods: {methods}")
        logger.info(f"Top-K ratio: {top_k_ratio}")
        
        # Compute uncertainty scores using all methods
        uncertainty_scores = {}
        
        for method in methods:
            if method == "entropy":
                scores = self._compute_entropy_uncertainty(scores_df)
            elif method == "least_confidence":
                scores = self._compute_least_confidence_uncertainty(scores_df)
            elif method == "margin":
                scores = self._compute_margin_uncertainty(scores_df)
            else:
                logger.warning(f"Unknown method: {method}, skipping")
                continue
            
            uncertainty_scores[method] = scores
            logger.info(f"{method}: min={scores.min():.4f}, max={scores.max():.4f}, "
                       f"mean={scores.mean():.4f}")
        
        # Combine uncertainty scores (average across methods)
        combined_uncertainty = np.mean(list(uncertainty_scores.values()), axis=0)
        logger.info(f"Combined uncertainty: min={combined_uncertainty.min():.4f}, "
                   f"max={combined_uncertainty.max():.4f}")
        
        # Select top K most uncertain samples
        n_select = min(target_samples, len(embeddings))
        most_uncertain_indices = np.argsort(combined_uncertainty)[::-1][:n_select]
        
        # Get scores and IDs
        selected_scores = combined_uncertainty[most_uncertain_indices]
        selected_img_ids = img_ids[most_uncertain_indices]
        
        # Create metadata
        metadata = {
            'methods_used': methods,
            'uncertainty_scores': {k: v.tolist() for k, v in uncertainty_scores.items()},
            'combined_stats': {
                'min': float(combined_uncertainty.min()),
                'max': float(combined_uncertainty.max()),
                'mean': float(combined_uncertainty.mean()),
                'std': float(combined_uncertainty.std())
            },
            'top_k_ratio': top_k_ratio,
            'n_selected': n_select
        }
        
        self._log_end(n_select)
        
        return self.format_results(
            selected_indices=most_uncertain_indices,
            selected_ids=selected_img_ids,
            scores=selected_scores,
            metadata=metadata
        )
    
    def _compute_entropy_uncertainty(self, scores_df: pd.DataFrame) -> np.ndarray:
        """
        Compute entropy-based uncertainty using pseudo-probability estimation.
        
        Since we only have max_conf and mean_conf (not full class probabilities),
        we estimate entropy from the concentration of the distribution.
        
        High entropy = HIGH uncertainty (model confused, probabilities spread)
        Low entropy = LOW uncertainty (model confident, probabilities concentrated)
        
        Uses: H ≈ max_conf * log(max_conf) penalty + spread estimation from mean/max ratio
        """
        max_conf = scores_df['max_conf'].values
        mean_conf = scores_df['mean_conf'].values
        n_dets = scores_df['num_dets'].values
        
        # Estimate entropy from concentration
        # If max_conf is close to 1.0, entropy is low
        # If max_conf is low and mean is similar, probabilities are spread
        n_classes = np.maximum(n_dets, 2)
        
        # Concentration ratio: how much of total mass is in the top prediction
        concentration = max_conf / np.maximum(mean_conf * n_classes, 1e-10)
        concentration = np.clip(concentration, 0, 1)
        
        # Entropy is inverse of concentration, scaled by max_conf uncertainty
        entropy_uncertainty = (1.0 - concentration) * (1.0 - max_conf * 0.5)
        
        return entropy_uncertainty
    
    def _compute_least_confidence_uncertainty(self, scores_df: pd.DataFrame) -> np.ndarray:
        """
        Compute least confidence uncertainty
        
        LC = 1 - max(p_i)
        
        If model's best prediction is 0.6, uncertainty = 0.4
        If model's best prediction is 0.95, uncertainty = 0.05
        """
        max_conf = scores_df['max_conf'].values
        
        # Least confidence = 1 - max probability
        uncertainty = 1.0 - max_conf
        
        return uncertainty
    
    def _compute_margin_uncertainty(self, scores_df: pd.DataFrame) -> np.ndarray:
        """
        Compute margin-based uncertainty
        
        Margin = p_1 - p_2 (gap between top-2 predictions)
        
        Small margin = model confused between 2 classes
        Large margin = model clearly prefers one class
        
        We approximate using max_conf and mean_conf:
        If max=0.5, mean=0.25, then approximate p_2 ≈ (mean * n - max) / (n-1)
        """
        max_conf = scores_df['max_conf'].values
        mean_conf = scores_df['mean_conf'].values
        n_dets = scores_df['num_dets'].values
        
        # Estimate second-highest probability
        # mean = (p_1 + p_2 + ... + p_n) / n
        # p_2 ≈ (mean * n - p_1) / (n - 1)
        n_classes = np.maximum(n_dets, 2)  # At least 2 classes
        estimated_p2 = (mean_conf * n_classes - max_conf) / (n_classes - 1)
        estimated_p2 = np.clip(estimated_p2, 0, 1)
        
        # Margin = p_1 - p_2
        margin = max_conf - estimated_p2
        
        # Uncertainty is INVERSE of margin (small margin = high uncertainty)
        uncertainty = 1.0 - margin
        
        return uncertainty
    
    def get_uncertainty_distribution(
        self,
        scores_df: pd.DataFrame,
        n_bins: int = 50
    ) -> Dict:
        """
        Get distribution of uncertainty scores
        
        Returns:
            Dict with histogram data
        """
        max_conf = scores_df['max_conf'].values
        uncertainty = 1.0 - max_conf
        
        hist, bin_edges = np.histogram(uncertainty, bins=n_bins)
        
        return {
            'histogram': hist.tolist(),
            'bin_edges': bin_edges.tolist(),
            'mean_uncertainty': float(uncertainty.mean()),
            'std_uncertainty': float(uncertainty.std())
        }
    
    def get_technique_info(self) -> Dict:
        """Get detailed technique information"""
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Uncertainty-Based',
            'parameters': {
                'methods': self.config.uncertainty.methods,
                'temperature': self.config.uncertainty.temperature,
                'top_k_ratio': self.config.uncertainty.top_k_ratio
            },
            'algorithm': [
                '1. Load confidence scores for all images',
                '2. Compute uncertainty using entropy: H = -sum(p * log(p))',
                '3. Compute uncertainty using least confidence: LC = 1 - max(p)',
                '4. Compute uncertainty using margin: M = p_1 - p_2',
                '5. Average all uncertainty scores',
                '6. Select top K% most uncertain samples'
            ],
            'uncertainty_measures': {
                'entropy': 'H(p) = -sum(p_i * log(p_i))',
                'least_confidence': 'LC = 1 - max(p_i)',
                'margin': 'M = p_1 - p_2'
            },
            'strengths': [
                'Focuses on hard examples',
                'Improves model on weak spots',
                'No need for ground truth labels',
                'Computationally efficient'
            ],
            'weaknesses': [
                'May select outliers/noisy samples',
                'Requires model confidence scores',
                'Can be biased by model calibration'
            ],
            'best_for': [
                'Active learning scenarios',
                'Improving model on difficult cases',
                'When model has clear confidence scores'
            ]
        }
