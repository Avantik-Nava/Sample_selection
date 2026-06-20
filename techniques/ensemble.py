import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Tuple
from .base import BaseSelectionTechnique
from .uncertainty import UncertaintySelection
from .diversity import DiversitySelection
from .density import DensitySelection
from .stratified import StratifiedSelection
from .hybrid import HybridSelection
import logging

logger = logging.getLogger(__name__)


class EnsembleSelection(BaseSelectionTechnique):
    """
    Ensemble Sample Selection ⭐ (MAIN FOCUS)
    
    This technique uses VOTING from multiple selection methods to make
    the final selection decision. It's the most robust approach because:
    
    1. Multiple techniques vote independently
    2. Each technique has different strengths/weaknesses
    3. Voting reduces individual bias
    4. Weighted voting gives more influence to better techniques
    
    Three Voting Methods:
    
    1. HARD VOTING:
       - Each technique votes YES or NO for each sample
       - Sample selected if votes >= threshold
       
       Example (threshold=3):
         Sample #1234:
         - Uncertainty: YES (1)
         - Diversity: YES (1)
         - Density: NO (0)
         - Stratified: YES (1)
         - Hybrid: YES (1)
         
         Total votes: 4 >= 3 → SELECTED ✓
    
    2. SOFT VOTING:
       - Each technique gives probability score [0, 1]
       - Average probabilities, select if above threshold
       
       Example (threshold=0.5):
         Sample #1234:
         - Uncertainty: 0.8
         - Diversity: 0.6
         - Density: 0.4
         - Stratified: 0.9
         - Hybrid: 0.7
         
         Average: (0.8 + 0.6 + 0.4 + 0.9 + 0.7) / 5 = 0.68 >= 0.5 → SELECTED ✓
    
    3. WEIGHTED VOTING (RECOMMENDED):
       - Each technique has a weight based on performance
       - Weighted sum determines selection
       
       Weights:
       - Uncertainty: 0.30 (hard examples are important)
       - Diversity: 0.25 (coverage matters)
       - Density: 0.20 (representative samples help)
       - Stratified: 0.15 (balance is good)
       - Hybrid: 0.10 (already combines others)
       
       Example:
         Sample #1234:
         - Uncertainty score: 0.8 × 0.30 = 0.24
         - Diversity score: 0.6 × 0.25 = 0.15
         - Density score: 0.4 × 0.20 = 0.08
         - Stratified score: 0.9 × 0.15 = 0.135
         - Hybrid score: 0.7 × 0.10 = 0.07
         
         Weighted sum: 0.24 + 0.15 + 0.08 + 0.135 + 0.07 = 0.675 >= 0.5 → SELECTED ✓
    
    Why Ensemble is BEST:
    - Reduces overfitting to any single technique's bias
    - More stable across different datasets
    - Captures hard examples (uncertainty)
    - Ensures coverage (diversity)
    - Maintains representativeness (density)
    - Keeps class balance (stratified)
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Ensemble Selection",
            description="Voting-based selection combining all techniques ⭐"
        )
        
        # Initialize all sub-techniques
        self.techniques = {
            'uncertainty': UncertaintySelection(config),
            'diversity': DiversitySelection(config),
            'density': DensitySelection(config),
            'stratified': StratifiedSelection(config),
            'hybrid': HybridSelection(config)
        }
        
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
        Select samples using ensemble voting approach
        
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
        
        # Get parameters
        voting_method = self.config.ensemble.voting_method
        technique_weights = self.config.ensemble.technique_weights
        min_votes = self.config.ensemble.min_votes_threshold
        
        logger.info(f"Voting method: {voting_method}")
        logger.info(f"Technique weights: {technique_weights}")
        logger.info(f"Min votes threshold: {min_votes}")
        
        # Step 1: Run all techniques
        technique_results = {}
        
        for name, technique in self.techniques.items():
            logger.info(f"Running {name}...")
            result = technique.select(
                embeddings, img_ids, scores_df, target_samples,
                class_labels=class_labels, multi_labels=multi_labels,
                class_allocation=class_allocation
            )
            technique_results[name] = result
            logger.info(f"{name}: Selected {result['n_selected']} samples")
        
        # Step 2: Normalize scores from all techniques
        # Expand to full-length arrays (unselected = 0)
        n_total = len(embeddings)
        normalized_scores = {}
        for name, result in technique_results.items():
            full_scores = np.zeros(n_total)
            full_scores[result['selected_indices']] = result['scores']
            normalized_scores[name] = self._normalize_scores(full_scores)
        
        # Step 3: Apply voting method
        n_total = len(embeddings)
        if voting_method == "hard":
            voting_scores, vote_counts = self._hard_voting(
                technique_results, normalized_scores, n_total
            )
        elif voting_method == "soft":
            voting_scores, vote_counts = self._soft_voting(
                normalized_scores, n_total
            )
        elif voting_method == "weighted":
            voting_scores, vote_counts = self._weighted_voting(
                normalized_scores, technique_weights, n_total
            )
        else:
            raise ValueError(f"Unknown voting method: {voting_method}")
        
        # Step 4: Rank fusion for better selection
        rrf_scores = self._rank_fusion(
            normalized_scores, technique_weights
        )
        
        # Combine voting scores with rank fusion (50/50 blend)
        voting_norm = self._normalize_scores(voting_scores)
        rrf_norm = self._normalize_scores(rrf_scores)
        final_scores = 0.5 * voting_norm + 0.5 * rrf_norm
        
        # Step 5: Select top-K samples
        n_select = min(target_samples, len(embeddings))
        top_k_indices = np.argsort(final_scores)[::-1][:n_select]
        
        # Get scores and IDs
        selected_scores = final_scores[top_k_indices]
        selected_img_ids = img_ids[top_k_indices]
        
        # Compute ensemble metrics
        ensemble_metrics = self._compute_ensemble_metrics(
            technique_results, top_k_indices, technique_weights
        )
        
        # Create metadata
        metadata = {
            'voting_method': voting_method,
            'technique_weights': technique_weights,
            'min_votes_threshold': min_votes,
            'technique_summaries': {
                name: {
                    'n_selected': result['n_selected'],
                    'mean_score': float(np.mean(result['scores'])),
                    'execution_time': result['execution_time']
                }
                for name, result in technique_results.items()
            },
            'vote_statistics': {
                'mean_votes': float(np.mean(vote_counts)),
                'std_votes': float(np.std(vote_counts)),
                'min_votes': int(np.min(vote_counts)),
                'max_votes': int(np.max(vote_counts))
            },
            'ensemble_metrics': ensemble_metrics,
            'final_scores_stats': {
                'min': float(final_scores.min()),
                'max': float(final_scores.max()),
                'mean': float(final_scores.mean()),
                'std': float(final_scores.std())
            }
        }
        
        self._log_end(n_select)
        
        return self.format_results(
            selected_indices=top_k_indices,
            selected_ids=selected_img_ids,
            scores=selected_scores,
            metadata=metadata
        )
    
    def _normalize_scores(self, scores: np.ndarray) -> np.ndarray:
        """Normalize scores to [0, 1]"""
        min_score = scores.min()
        max_score = scores.max()
        
        if max_score - min_score < 1e-10:
            return np.ones_like(scores) * 0.5
        
        return (scores - min_score) / (max_score - min_score)
    
    def _hard_voting(
        self,
        technique_results: Dict,
        normalized_scores: Dict[str, np.ndarray],
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Hard Voting: Each technique votes YES/NO
        """
        n_total = n_samples
        vote_counts = np.zeros(n_total)
        
        for name, scores in normalized_scores.items():
            vote_counts += (scores > 0.0).astype(float)
        
        # Convert to binary (threshold-based)
        threshold = self.config.ensemble.min_votes_threshold
        final_scores = (vote_counts >= threshold).astype(float)
        
        return final_scores, vote_counts
    
    def _soft_voting(
        self,
        normalized_scores: Dict[str, np.ndarray],
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Soft Voting: Average probability scores
        
        Each technique gives a probability [0, 1].
        Average all probabilities, select if above threshold.
        
        Example:
            Sample 0: [0.8, 0.6, 0.4, 0.9, 0.7] → avg = 0.68
            Sample 1: [0.1, 0.2, 0.1, 0.3, 0.2] → avg = 0.18
            Sample 2: [0.9, 0.9, 0.8, 0.9, 0.9] → avg = 0.88 (high confidence!)
        """
        all_scores = np.array(list(normalized_scores.values()))
        final_scores = np.mean(all_scores, axis=0)
        
        # Vote count = number of techniques with score > 0.5
        vote_counts = np.sum(all_scores > 0.5, axis=0)
        
        return final_scores, vote_counts
    
    def _weighted_voting(
        self,
        normalized_scores: Dict[str, np.ndarray],
        weights: Dict[str, float],
        n_samples: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Weighted Voting: Weighted average of scores
        
        Each technique has a weight based on its importance.
        Final score = sum(weight_i * score_i)
        
        Weights:
        - Uncertainty: 0.30 (hard examples improve model most)
        - Diversity: 0.25 (coverage prevents blind spots)
        - Density: 0.20 (representative samples add stability)
        - Stratified: 0.15 (balance prevents class bias)
        - Hybrid: 0.10 (already combines others)
        
        Example:
            Sample 0:
            - Uncertainty: 0.8 × 0.30 = 0.24
            - Diversity: 0.6 × 0.25 = 0.15
            - Density: 0.4 × 0.20 = 0.08
            - Stratified: 0.9 × 0.15 = 0.135
            - Hybrid: 0.7 × 0.10 = 0.07
            
            Final: 0.24 + 0.15 + 0.08 + 0.135 + 0.07 = 0.675
        """
        weighted_sum = np.zeros(n_samples)
        total_weight = 0
        
        for name, scores in normalized_scores.items():
            if name in weights:
                weighted_sum += weights[name] * scores
                total_weight += weights[name]
        
        # Normalize by total weight
        if total_weight > 0:
            final_scores = weighted_sum / total_weight
        else:
            final_scores = weighted_sum
        
        # Vote count = sum of weights for techniques with score > 0.5
        vote_counts = np.zeros(n_samples)
        for name, scores in normalized_scores.items():
            if name in weights:
                vote_counts += weights[name] * (scores > 0.5).astype(float)
        
        return final_scores, vote_counts
    
    def _rank_fusion(
        self,
        normalized_scores: Dict[str, np.ndarray],
        weights: Dict[str, float]
    ) -> np.ndarray:
        """
        Rank Fusion: Combine rankings from different techniques
        
        Uses Reciprocal Rank Fusion (RRF):
        RRF_score = sum(weight_i / (k + rank_i))
        
        Where k is a constant (usually 60) to prevent over-weighting
        top-ranked items.
        
        Example:
            Sample 0 ranks:
            - Uncertainty: rank 5 → 0.30 / (60 + 5) = 0.00462
            - Diversity: rank 10 → 0.25 / (60 + 10) = 0.00357
            - Density: rank 20 → 0.20 / (60 + 20) = 0.00250
            - Stratified: rank 3 → 0.15 / (60 + 3) = 0.00238
            - Hybrid: rank 8 → 0.10 / (60 + 8) = 0.00147
            
            RRF score = 0.00462 + 0.00357 + 0.00250 + 0.00238 + 0.00147 = 0.01454
        """
        k = 60  # RRF constant
        
        rrf_scores = np.zeros(len(list(normalized_scores.values())[0]))
        
        for name, scores in normalized_scores.items():
            if name in weights:
                # Get ranks (1-indexed, higher score = lower rank number)
                ranks = np.argsort(np.argsort(-scores)) + 1
                rrf_scores += weights[name] / (k + ranks)
        
        return rrf_scores
    
    def _compute_ensemble_metrics(
        self,
        technique_results: Dict,
        final_indices: np.ndarray,
        weights: Dict[str, float]
    ) -> Dict:
        """
        Compute metrics for ensemble selection
        """
        # Compute technique agreement
        technique_sets = {
            name: set(result['selected_indices'])
            for name, result in technique_results.items()
        }
        
        final_set = set(final_indices)
        
        # Agreement with final selection
        agreements = {}
        for name, tech_set in technique_sets.items():
            overlap = len(tech_set & final_set) / len(final_set)
            agreements[name] = overlap
        
        # Pairwise technique agreement
        technique_names = list(technique_sets.keys())
        pairwise_iou = []
        
        for i in range(len(technique_names)):
            for j in range(i + 1, len(technique_names)):
                set_i = technique_sets[technique_names[i]]
                set_j = technique_sets[technique_names[j]]
                intersection = len(set_i & set_j)
                union = len(set_i | set_j)
                iou = intersection / union if union > 0 else 0
                pairwise_iou.append(iou)
        
        return {
            'agreement_with_final': agreements,
            'mean_pairwise_iou': float(np.mean(pairwise_iou)),
            'technique_diversity': 1.0 - float(np.mean(pairwise_iou)),
            'consensus_score': float(np.mean(list(agreements.values())))
        }
    
    def get_technique_info(self) -> Dict:
        """Get detailed technique information"""
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Ensemble ⭐',
            'parameters': {
                'voting_method': self.config.ensemble.voting_method,
                'technique_weights': self.config.ensemble.technique_weights,
                'min_votes_threshold': self.config.ensemble.min_votes_threshold,
                'rank_fusion_method': self.config.ensemble.rank_fusion_method,
                'n_rounds': self.config.ensemble.n_rounds
            },
            'voting_methods': {
                'hard': 'Binary YES/NO votes, threshold-based selection',
                'soft': 'Average probability scores',
                'weighted': 'Weighted average based on technique importance'
            },
            'algorithm': [
                '1. Run all 5 techniques independently',
                '2. Each technique outputs selection scores',
                '3. Normalize scores to [0, 1]',
                '4. Apply voting method (weighted recommended)',
                '5. Apply rank fusion for final ranking',
                '6. Select top-K samples by combined score',
                '7. Output final selection with metadata'
            ],
            'weight_justification': {
                'uncertainty': '0.30 - Hard examples drive model improvement',
                'diversity': '0.25 - Coverage prevents blind spots',
                'density': '0.20 - Representative samples add stability',
                'stratified': '0.15 - Balance prevents class bias',
                'hybrid': '0.10 - Already combines other techniques'
            },
            'strengths': [
                'Most robust selection method',
                'Reduces individual technique bias',
                'Captures multiple selection objectives',
                'Stable across different datasets',
                'Customizable weights'
            ],
            'weaknesses': [
                'Most computationally expensive',
                'Requires running all techniques',
                'Weight tuning needed',
                'Complex to interpret'
            ],
            'best_for': [
                'Production systems requiring reliability',
                'Complex datasets with multiple challenges',
                'When highest mAP is critical',
                'When robustness matters more than speed'
            ]
        }
