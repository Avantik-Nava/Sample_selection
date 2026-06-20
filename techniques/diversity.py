import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .base import BaseSelectionTechnique
from sklearn.cluster import KMeans
from sklearn.metrics import pairwise_distances
import logging

logger = logging.getLogger(__name__)


class DiversitySelection(BaseSelectionTechnique):
    """
    Diversity-Based Sample Selection (Coreset Selection)
    
    This technique selects the MOST DIVERSE samples from the embedding space.
    The goal is to maximize coverage of the feature space so that selected
    samples represent the widest possible range of patterns.
    
    Three diversity methods:
    
    1. K-CENTER (K-Center Greedy):
       - Iteratively selects samples FARTHEST from already selected set
       - Guarantees minimum maximum distance between selected points
       
       Algorithm:
         selected = {random_point}
         while |selected| < K:
             for each candidate:
                 compute distance to nearest selected point
             select candidate with MAX minimum distance
         
       Example:
         Points: A(1,1), B(2,2), C(3,3), D(10,10), E(11,11)
         
         Round 1: Select A (random start)
         Round 2: D is farthest from A → Select D
         Round 3: E is farthest from {A,D} → Select E
         Round 4: C is farthest from {A,D,E} → Select C
         Round 5: B is farthest from {A,D,E,C} → Select B
         
         Result: {A, D, E, C, B} - covers entire space
    
    2. MAX-MARGIN:
       - Selects pairs of samples that are maximally separated
       - Ensures selected set spans the embedding space
       
       Example:
         Select (A, D) first (farthest pair)
         Then select C (farthest from both A and D)
         Then select B (farthest from A, C, D)
    
    3. FACILITATED:
       - Combines diversity with representativeness
       - Balances coverage with density
       
       Example:
         - Select some from dense regions (representative)
         - Select some from sparse regions (diverse)
         - Balance ensures both coverage and quality
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Diversity-Based Selection",
            description="Select most diverse samples to maximize feature space coverage"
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
        Select samples using diversity-based approach
        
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
        methods = self.config.diversity.methods
        k_centers = self.config.diversity.k_centers
        
        logger.info(f"Diversity methods: {methods}")
        logger.info(f"K-Centers: {k_centers}")
        
        # Run each diversity method
        all_selected_indices = {}
        
        for method in methods:
            if method == "k_center":
                indices = self._k_center_selection(embeddings, target_samples)
            elif method == "max_margin":
                indices = self._max_margin_selection(embeddings, target_samples)
            elif method == "facilitated":
                indices = self._facilitated_selection(embeddings, target_samples)
            else:
                logger.warning(f"Unknown method: {method}, skipping")
                continue
            
            all_selected_indices[method] = indices
            logger.info(f"{method}: Selected {len(indices)} samples")
        
        # Combine all methods (union of selections)
        combined_indices = np.unique(np.concatenate(list(all_selected_indices.values())))
        
        # If combined is more than target, take first target_samples
        if len(combined_indices) > target_samples:
            # Use k-center to select from combined subset, then map back
            relative_indices = self._k_center_selection(
                embeddings[combined_indices], target_samples
            )
            combined_indices = combined_indices[relative_indices]
        
        # Get scores (diversity score = distance from nearest selected)
        diversity_scores = self._compute_diversity_scores(embeddings, combined_indices)
        selected_scores = diversity_scores[combined_indices]
        
        # Get image IDs
        selected_img_ids = img_ids[combined_indices]
        
        # Create metadata
        metadata = {
            'methods_used': methods,
            'method_results': {k: v.tolist() for k, v in all_selected_indices.items()},
            'combined_indices': combined_indices.tolist(),
            'coverage_metrics': self._compute_coverage_metrics(embeddings, combined_indices),
            'diversity_stats': {
                'min_diversity': float(diversity_scores.min()),
                'max_diversity': float(diversity_scores.max()),
                'mean_diversity': float(diversity_scores.mean())
            }
        }
        
        self._log_end(len(combined_indices))
        
        return self.format_results(
            selected_indices=combined_indices,
            selected_ids=selected_img_ids,
            scores=selected_scores,
            metadata=metadata
        )
    
    def _k_center_selection(
        self,
        embeddings: np.ndarray,
        n_select: int
    ) -> np.ndarray:
        """
        K-Center Greedy Selection
        
        Iteratively selects samples that are FARTHEST from already selected set.
        This guarantees good coverage of the embedding space.
        
        Algorithm:
            1. Start with random point
            2. Find point farthest from all selected points
            3. Add to selected set
            4. Repeat until n_select points selected
        
        Example:
            embeddings = [[1,1], [2,2], [3,3], [10,10], [11,11]]
            n_select = 3
            
            Step 1: Select index 0 (point [1,1])
            Step 2: Farthest from [1,1] is index 4 (point [11,11])
            Step 3: Farthest from {[1,1], [11,11]} is index 2 (point [3,3])
            
            Result: [0, 4, 2]
        """
        n_samples = len(embeddings)
        n_select = min(n_select, n_samples)
        
        if n_select == 0:
            return np.array([], dtype=int)
        
        # Start with random point
        selected = [np.random.randint(n_samples)]
        
        # Compute distances from first point
        min_distances = np.linalg.norm(embeddings - embeddings[selected[0]], axis=1)
        
        for _ in range(1, n_select):
            # Find farthest point from current selection
            farthest_idx = np.argmax(min_distances)
            selected.append(farthest_idx)
            
            # Update minimum distances
            new_distances = np.linalg.norm(embeddings - embeddings[farthest_idx], axis=1)
            min_distances = np.minimum(min_distances, new_distances)
        
        return np.array(selected)
    
    def _max_margin_selection(
        self,
        embeddings: np.ndarray,
        n_select: int
    ) -> np.ndarray:
        """
        Max-Margin Selection (Memory-efficient)
        
        Uses incremental distance computation instead of full pairwise matrix.
        Selects points that maximize minimum distance to selected set.
        """
        n_samples = len(embeddings)
        n_select = min(n_select, n_samples)
        
        if n_select == 0:
            return np.array([], dtype=int)
        if n_select == 1:
            return np.array([np.random.randint(n_samples)])
        
        # Pick two farthest points incrementally
        first = np.random.randint(n_samples)
        dists_first = np.linalg.norm(embeddings - embeddings[first], axis=1)
        second = np.argmax(dists_first)
        
        selected = [first, second]
        
        # Track min distance from each point to nearest selected point
        min_distances = np.minimum(
            np.linalg.norm(embeddings - embeddings[first], axis=1),
            np.linalg.norm(embeddings - embeddings[second], axis=1)
        )
        
        while len(selected) < n_select:
            farthest_idx = np.argmax(min_distances)
            selected.append(farthest_idx)
            new_distances = np.linalg.norm(embeddings - embeddings[farthest_idx], axis=1)
            min_distances = np.minimum(min_distances, new_distances)
        
        return np.array(selected)
    
    def _facilitated_selection(
        self,
        embeddings: np.ndarray,
        n_select: int
    ) -> np.ndarray:
        """
        Facilitated Selection (Balanced Diversity)
        
        Combines diversity with representativeness:
        - 60% from diversity (K-Center)
        - 40% from density (closest to centroid)
        
        This ensures both coverage AND quality of selected samples.
        
        Example:
            embeddings = 1000 samples
            n_select = 200
            
            Step 1: Select 120 most diverse (K-Center)
            Step 2: Select 80 most representative (closest to centroid)
            Step 3: Combine and deduplicate
            
            Result: 200 samples covering both diverse and representative cases
        """
        n_samples = len(embeddings)
        n_select = min(n_select, n_samples)
        
        # Split selection between diversity and density
        n_diverse = int(n_select * 0.6)
        n_representative = n_select - n_diverse
        
        # Get diverse samples (K-Center)
        diverse_indices = self._k_center_selection(embeddings, n_diverse)
        
        # Get representative samples (closest to centroid)
        centroid = np.mean(embeddings, axis=0)
        distances_to_centroid = np.linalg.norm(embeddings - centroid, axis=1)
        representative_indices = np.argsort(distances_to_centroid)[:n_representative]
        
        # Combine and deduplicate
        combined = np.unique(np.concatenate([diverse_indices, representative_indices]))
        
        # If we have more than needed, take first n_select
        if len(combined) > n_select:
            combined = combined[:n_select]
        
        return combined
    
    def _compute_diversity_scores(
        self,
        embeddings: np.ndarray,
        selected_indices: np.ndarray
    ) -> np.ndarray:
        """
        Compute diversity score for each sample
        
        Diversity score = distance to nearest selected sample
        Higher score = more diverse (farther from selected set)
        """
        if len(selected_indices) == 0:
            return np.zeros(len(embeddings))
        
        selected_embeddings = embeddings[selected_indices]
        distances = pairwise_distances(embeddings, selected_embeddings)
        min_distances = np.min(distances, axis=1)
        
        return min_distances
    
    def _compute_coverage_metrics(
        self,
        embeddings: np.ndarray,
        selected_indices: np.ndarray
    ) -> Dict:
        """
        Compute how well the selection covers the embedding space
        """
        from sklearn.decomposition import PCA
        
        # Reduce to 2D for visualization
        pca = PCA(n_components=2, random_state=42)
        embeddings_2d = pca.fit_transform(embeddings)
        selected_2d = embeddings_2d[selected_indices]
        
        # Compute bounding box coverage
        all_min = embeddings_2d.min(axis=0)
        all_max = embeddings_2d.max(axis=0)
        sel_min = selected_2d.min(axis=0)
        sel_max = selected_2d.max(axis=0)
        
        coverage = (sel_max - sel_min) / (all_max - all_min + 1e-10)
        
        return {
            'bounding_box_coverage': float(np.mean(coverage)),
            'coverage_x': float(coverage[0]),
            'coverage_y': float(coverage[1])
        }
    
    def get_technique_info(self) -> Dict:
        """Get detailed technique information"""
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Diversity-Based',
            'parameters': {
                'methods': self.config.diversity.methods,
                'k_centers': self.config.diversity.k_centers,
                'n_init': self.config.diversity.n_init,
                'max_iter': self.config.diversity.max_iter
            },
            'algorithm': {
                'k_center': [
                    '1. Start with random point',
                    '2. Find farthest point from selected set',
                    '3. Add to selected set',
                    '4. Repeat until K points selected'
                ],
                'max_margin': [
                    '1. Find two farthest points',
                    '2. Add both to selected set',
                    '3. Find farthest point from all selected',
                    '4. Repeat until K points selected'
                ],
                'facilitated': [
                    '1. Select 60% diverse (K-Center)',
                    '2. Select 40% representative (closest to centroid)',
                    '3. Combine and deduplicate'
                ]
            },
            'strengths': [
                'Maximizes feature space coverage',
                'Ensures diverse representation',
                'Reduces redundancy',
                'Good for rare event detection'
            ],
            'weaknesses': [
                'Computationally expensive (O(n^2))',
                'May select outliers',
                'Does not consider class balance'
            ],
            'best_for': [
                'Datasets with complex distributions',
                'When coverage is important',
                'Active learning with exploration'
            ]
        }
