import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from .base import BaseSelectionTechnique
from sklearn.neighbors import KernelDensity
import logging

logger = logging.getLogger(__name__)


class DensitySelection(BaseSelectionTechnique):
    """
    Density-Based Sample Selection
    
    This technique selects samples based on their distance from the centroid
    of the embedding space. It divides samples into three groups:
    
    1. CLOSE (High Density Region): Most representative/common samples
       - These are near the center of the data distribution
       - They represent the "core" patterns the model sees frequently
       
    2. MEDIUM (Medium Density Region): Moderately representative samples
       - These are at medium distance from center
       - They provide some diversity while still being representative
       
    3. FAR (Low Density Region): Hard/edge case samples
       - These are far from center (outliers or rare cases)
       - They challenge the model with unusual patterns
    
    YOUR CURRENT APPROACH falls under this category.
    
    Algorithm:
    1. Compute centroid (mean) of all embeddings
    2. Calculate distance of each sample from centroid
    3. Sort by distance
    4. Select top N% closest (close)
    5. Select next M% medium-distance (medium)
    6. Select last K% farthest (far)
    
    Example:
        Consider 10 images in 2D space:
        
        Image positions (x, y):
        img1: (2, 3)   ← CLOSEST to centroid (2.5, 2.5)
        img2: (2.5, 2) ← CLOSE
        img3: (3, 2)   ← CLOSE
        img4: (1, 4)   ← MEDIUM
        img5: (4, 1)   ← MEDIUM
        img6: (0, 5)   ← FAR
        img7: (5, 0)   ← FAR
        img8: (2, 2)   ← CLOSE
        img9: (3, 3)   ← CLOSE
        img10: (0, 0)  ← FAR
        
        Centroid = (2.5, 2.5)
        
        Distances from centroid:
        img1: 0.71  → CLOSE (15%)
        img2: 0.50  → CLOSE
        img3: 0.71  → CLOSE
        img8: 0.71  → CLOSE
        img9: 0.71  → CLOSE
        img4: 2.12  → MEDIUM (15%)
        img5: 2.12  → MEDIUM
        img6: 3.54  → FAR (25%)
        img7: 3.54  → FAR
        img10: 3.54 → FAR
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Density-Based Selection",
            description="Select samples based on distance from centroid (close/medium/far)"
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
        Select samples using density-based approach
        
        Args:
            embeddings: Array of shape (n_samples, 512)
            img_ids: Array of image IDs
            scores_df: DataFrame with confidence scores
            target_samples: Total samples to select (e.g., 11256)
            
        Returns:
            Dict with selection results
            
        Example:
            # With 51784 samples, selecting 11256
            # Close: 15% = 1688 samples (closest to centroid)
            # Medium: 15% = 1688 samples
            # Far: 25% = 2814 samples
            # Total: 6190 samples from this technique
        """
        self._log_start()
        self.validate_inputs(embeddings, img_ids, scores_df, target_samples)
        
        # Get parameters from config
        close_percent = self.config.density.close_percent
        medium_percent = self.config.density.medium_percent
        far_percent = self.config.density.far_percent
        bandwidth = self.config.density.bandwidth
        
        logger.info(f"Parameters: close={close_percent}, medium={medium_percent}, far={far_percent}")
        
        # Step 1: Compute centroid
        centroid = np.mean(embeddings, axis=0)
        logger.info(f"Computed centroid: shape={centroid.shape}")
        
        # Step 2: Compute distances from centroid
        distances = self._compute_distances(embeddings, centroid)
        logger.info(f"Distance stats: min={distances.min():.4f}, max={distances.max():.4f}, "
                    f"mean={distances.mean():.4f}, std={distances.std():.4f}")
        
        # Step 3: Compute density scores using KDE
        density_scores = self._compute_density_scores(embeddings, bandwidth)
        logger.info(f"Density stats: min={density_scores.min():.4f}, max={density_scores.max():.4f}")
        
        # Step 4: Split into groups
        n_total = len(embeddings)
        n_close = int(n_total * close_percent)
        n_medium = int(n_total * medium_percent)
        n_far = int(n_total * far_percent)
        
        logger.info(f"Group sizes: close={n_close}, medium={n_medium}, far={n_far}")
        
        # Step 5: Sort by distance
        sorted_indices = np.argsort(distances)
        
        # Step 6: Select samples from each group
        close_indices = sorted_indices[:n_close]
        medium_indices = sorted_indices[n_close:n_close + n_medium]
        far_indices = sorted_indices[n_close + n_medium:n_close + n_medium + n_far]
        
        # Combine all selected indices
        all_selected_indices = np.concatenate([close_indices, medium_indices, far_indices])
        
        # Get corresponding scores
        all_scores = distances[all_selected_indices]
        
        # Get image IDs for selected samples
        selected_img_ids = img_ids[all_selected_indices]
        
        # Create metadata
        metadata = {
            'centroid_shape': centroid.shape,
            'distance_stats': {
                'min': float(distances.min()),
                'max': float(distances.max()),
                'mean': float(distances.mean()),
                'std': float(distances.std())
            },
            'group_sizes': {
                'close': n_close,
                'medium': n_medium,
                'far': n_far
            },
            'group_indices': {
                'close': close_indices.tolist(),
                'medium': medium_indices.tolist(),
                'far': far_indices.tolist()
            },
            'density_stats': {
                'min': float(density_scores.min()),
                'max': float(density_scores.max()),
                'mean': float(density_scores.mean())
            }
        }
        
        self._log_end(len(all_selected_indices))
        
        return self.format_results(
            selected_indices=all_selected_indices,
            selected_ids=selected_img_ids,
            scores=all_scores,
            metadata=metadata
        )
    
    def _compute_distances(self, embeddings: np.ndarray, centroid: np.ndarray) -> np.ndarray:
        """
        Compute Euclidean distance from each embedding to centroid
        
        Formula: distance = sqrt(sum((embedding[i] - centroid[i])^2))
        
        Example:
            embedding = [1, 2, 3]
            centroid = [4, 5, 6]
            distance = sqrt((1-4)^2 + (2-5)^2 + (3-6)^2) = sqrt(27) = 5.196
        """
        diff = embeddings - centroid
        distances = np.sqrt(np.sum(diff ** 2, axis=1))
        return distances
    
    def _compute_density_scores(
        self,
        embeddings: np.ndarray,
        bandwidth: float
    ) -> np.ndarray:
        """
        Compute density scores using Kernel Density Estimation (KDE)
        
        KDE places a Gaussian kernel at each data point and sums them up.
        Points in dense regions get high scores, points in sparse regions get low scores.
        
        Formula: density(x) = (1/n) * sum(K_h(x - x_i))
        Where K_h is the Gaussian kernel with bandwidth h
        
        Example:
            If many points are close together → HIGH density score
            If a point is isolated/far from others → LOW density score
        """
        kde = KernelDensity(
            bandwidth=bandwidth,
            kernel='gaussian',
            algorithm='ball_tree'
        )
        
        kde.fit(embeddings)
        
        # score_samples returns log-density, so we exponentiate
        log_densities = kde.score_samples(embeddings)
        densities = np.exp(log_densities)
        
        # Normalize to [0, 1]
        if densities.max() > densities.min():
            densities = (densities - densities.min()) / (densities.max() - densities.min())
        
        return densities
    
    def get_technique_info(self) -> Dict:
        """
        Get detailed information about this technique
        
        Returns:
            Dict with technique information
        """
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Density-Based',
            'parameters': {
                'close_percent': self.config.density.close_percent,
                'medium_percent': self.config.density.medium_percent,
                'far_percent': self.config.density.far_percent,
                'bandwidth': self.config.density.bandwidth,
                'kernel': self.config.density.kernel
            },
            'algorithm': [
                '1. Compute centroid (mean) of all embeddings',
                '2. Calculate Euclidean distance from each sample to centroid',
                '3. Compute density scores using Kernel Density Estimation',
                '4. Sort samples by distance',
                '5. Select top 15% closest (high density region)',
                '6. Select next 15% medium-distance',
                '7. Select last 25% farthest (low density region)'
            ],
            'strengths': [
                'Simple and intuitive',
                'Captures representative samples',
                'Identifies outliers/hard examples',
                'Computationally efficient'
            ],
            'weaknesses': [
                'Assumes spherical clusters',
                'Sensitive to outliers in centroid computation',
                'May not capture complex manifold structures'
            ],
            'best_for': [
                'Datasets with clear central distribution',
                'When you want mix of easy and hard examples',
                'Baseline comparison'
            ]
        }
