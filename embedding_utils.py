import numpy as np
from typing import Tuple, Optional
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import logging

logger = logging.getLogger(__name__)


class EmbeddingProcessor:
    """
    Utility class for preprocessing and transforming embeddings.
    
    Operations:
    - Normalization (Standard, MinMax, Robust)
    - Dimensionality Reduction (PCA, t-SNE)
    - Distance computations
    - Centroid calculations
    """
    
    def __init__(self, config):
        self.config = config
        self.scaler = None
        self.pca = None
        self.original_dim = config.data.embedding_dim
        
    def normalize(
        self,
        embeddings: np.ndarray,
        method: str = "standard",
        fit: bool = True
    ) -> np.ndarray:
        """
        Normalize embeddings using specified method
        
        Args:
            embeddings: Input array of shape (n_samples, n_features)
            method: "standard", "minmax", or "robust"
            fit: Whether to fit the scaler (True for training data)
            
        Returns:
            np.ndarray: Normalized embeddings
            
        Example:
            # Standard normalization (zero mean, unit variance)
            # Original: [100, 200, 300] → Normalized: [-1.22, 0, 1.22]
            normalized = processor.normalize(embeddings, method="standard")
            
            # MinMax normalization (range [0, 1])
            # Original: [100, 200, 300] → Normalized: [0, 0.5, 1]
            normalized = processor.normalize(embeddings, method="minmax")
        """
        scalers = {
            "standard": StandardScaler,
            "minmax": MinMaxScaler,
            "robust": RobustScaler
        }
        
        if method not in scalers:
            raise ValueError(f"Unknown method: {method}. Choose from {list(scalers.keys())}")
        
        if fit or self.scaler is None:
            self.scaler = scalers[method]()
            normalized = self.scaler.fit_transform(embeddings)
            logger.info(f"Fitted {method} scaler on {embeddings.shape[0]} samples")
        else:
            normalized = self.scaler.transform(embeddings)
        
        return normalized.astype(np.float32)
    
    def reduce_dimensions(
        self,
        embeddings: np.ndarray,
        method: str = "pca",
        n_components: int = 50,
        fit: bool = True
    ) -> np.ndarray:
        """
        Reduce dimensionality of embeddings
        
        Args:
            embeddings: Input array of shape (n_samples, n_features)
            method: "pca" or "tsne"
            n_components: Target number of dimensions
            fit: Whether to fit the reducer
            
        Returns:
            np.ndarray: Reduced embeddings
            
        Example:
            # Reduce from 512 dimensions to 50
            # This preserves ~95% of variance while reducing computation
            reduced = processor.reduce_dimensions(embeddings, method="pca", n_components=50)
            # reduced.shape = (51784, 50)
        """
        if method == "pca":
            if fit or self.pca is None:
                self.pca = PCA(n_components=n_components, random_state=self.config.random_seed)
                reduced = self.pca.fit_transform(embeddings)
                explained_var = np.sum(self.pca.explained_variance_ratio_)
                logger.info(
                    f"PCA: {embeddings.shape[1]}D → {n_components}D, "
                    f"explained variance: {explained_var:.3f}"
                )
            else:
                reduced = self.pca.transform(embeddings)
                
        elif method == "tsne":
            perplexity = min(30, embeddings.shape[0] - 1)
            tsne = TSNE(
                n_components=n_components,
                perplexity=perplexity,
                random_state=self.config.random_seed,
                n_iter=1000
            )
            reduced = tsne.fit_transform(embeddings)
            logger.info(f"t-SNE: {embeddings.shape[1]}D → {n_components}D")
        else:
            raise ValueError(f"Unknown method: {method}. Choose 'pca' or 'tsne'")
        
        return reduced.astype(np.float32)
    
    def compute_centroid(self, embeddings: np.ndarray) -> np.ndarray:
        """
        Compute centroid (mean) of embedding space
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            
        Returns:
            np.ndarray: Centroid vector of shape (n_features,)
            
        Example:
            # Centroid is the "average" point in embedding space
            # All other points are measured by distance from this
            centroid = processor.compute_centroid(embeddings)
            # centroid.shape = (512,)
        """
        return np.mean(embeddings, axis=0)
    
    def compute_distances(
        self,
        embeddings: np.ndarray,
        reference: np.ndarray,
        metric: str = "euclidean"
    ) -> np.ndarray:
        """
        Compute distances from each embedding to reference point(s)
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            reference: Reference point(s), either (n_features,) or (n_refs, n_features)
            metric: "euclidean", "cosine", or "manhattan"
            
        Returns:
            np.ndarray: Distances of shape (n_samples,) or (n_samples, n_refs)
            
        Example:
            # Compute distance of each image from centroid
            distances = processor.compute_distances(embeddings, centroid)
            # distances.shape = (51784,)
            # distances[0] = 12.5 (image 0 is 12.5 units from centroid)
            # distances[1] = 5.2  (image 1 is closer to centroid)
        """
        from sklearn.metrics import pairwise_distances
        
        if reference.ndim == 1:
            reference = reference.reshape(1, -1)
        
        distances = pairwise_distances(embeddings, reference, metric=metric)
        
        # If single reference, return 1D array
        if reference.shape[0] == 1:
            distances = distances.flatten()
        
        return distances
    
    def compute_pairwise_distances(
        self,
        embeddings: np.ndarray,
        metric: str = "euclidean"
    ) -> np.ndarray:
        """
        Compute pairwise distances between all embeddings
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            metric: Distance metric
            
        Returns:
            np.ndarray: Distance matrix of shape (n_samples, n_samples)
            
        Example:
            # Full distance matrix (symmetric, diagonal = 0)
            dist_matrix = processor.compute_pairwise_distances(embeddings[:100])
            # dist_matrix.shape = (100, 100)
            # dist_matrix[i][j] = distance between image i and image j
        """
        from sklearn.metrics import pairwise_distances
        
        return pairwise_distances(embeddings, metric=metric)
    
    def rank_by_distance(
        self,
        embeddings: np.ndarray,
        reference: np.ndarray,
        descending: bool = False
    ) -> np.ndarray:
        """
        Rank embeddings by distance from reference
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            reference: Reference point
            descending: If True, farthest first; if False, closest first
            
        Returns:
            np.ndarray: Indices sorted by distance
            
        Example:
            # Get indices of images sorted by distance from centroid
            # Closest first (most representative)
            ranks = processor.rank_by_distance(embeddings, centroid, descending=False)
            # ranks[0] = index of closest image to centroid
            # ranks[-1] = index of farthest image from centroid
        """
        distances = self.compute_distances(embeddings, reference)
        return np.argsort(distances)[::-1] if descending else np.argsort(distances)
    
    def compute_density_scores(
        self,
        embeddings: np.ndarray,
        bandwidth: float = 0.5
    ) -> np.ndarray:
        """
        Compute density score for each embedding using Kernel Density Estimation
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            bandwidth: KDE bandwidth parameter
            
        Returns:
            np.ndarray: Density scores (higher = denser region)
            
        Example:
            # Images in dense clusters get HIGH scores
            # Images in sparse regions (outliers) get LOW scores
            densities = processor.compute_density_scores(embeddings)
            # densities[0] = 0.85 (dense region)
            # densities[1] = 0.12 (sparse region/outlier)
        """
        from sklearn.neighbors import KernelDensity
        
        kde = KernelDensity(bandwidth=bandwidth, kernel='gaussian')
        kde.fit(embeddings)
        
        log_densities = kde.score_samples(embeddings)
        densities = np.exp(log_densities)
        
        # Normalize to [0, 1]
        if densities.max() > densities.min():
            densities = (densities - densities.min()) / (densities.max() - densities.min())
        
        return densities
    
    def split_by_distance(
        self,
        embeddings: np.ndarray,
        reference: np.ndarray,
        close_percent: float = 0.15,
        medium_percent: float = 0.15,
        far_percent: float = 0.25
    ) -> dict:
        """
        Split embeddings into close, medium, and far groups from reference
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            reference: Reference point (usually centroid)
            close_percent: Percentage of closest samples
            medium_percent: Percentage of medium-distance samples
            far_percent: Percentage of farthest samples
            
        Returns:
            Dict with keys 'close', 'medium', 'far', 'indices'
            
        Example:
            # Split 51784 images into distance-based groups
            groups = processor.split_by_distance(embeddings, centroid)
            # groups['close'] = embeddings of 7768 closest images (15%)
            # groups['medium'] = embeddings of 7768 medium images (15%)
            # groups['far'] = embeddings of 12946 farthest images (25%)
            # groups['indices'] = dict mapping group to indices
        """
        distances = self.compute_distances(embeddings, reference)
        
        n_total = len(embeddings)
        n_close = int(n_total * close_percent)
        n_medium = int(n_total * medium_percent)
        n_far = int(n_total * far_percent)
        
        sorted_indices = np.argsort(distances)
        
        close_indices = sorted_indices[:n_close]
        medium_indices = sorted_indices[n_close:n_close + n_medium]
        far_indices = sorted_indices[n_close + n_medium:n_close + n_medium + n_far]
        
        return {
            'close': embeddings[close_indices],
            'medium': embeddings[medium_indices],
            'far': embeddings[far_indices],
            'indices': {
                'close': close_indices,
                'medium': medium_indices,
                'far': far_indices
            },
            'distances': distances
        }
    
    def remove_outliers(
        self,
        embeddings: np.ndarray,
        contamination: float = 0.05
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Remove outliers using Local Outlier Factor
        
        Args:
            embeddings: Array of shape (n_samples, n_features)
            contamination: Expected proportion of outliers
            
        Returns:
            Tuple of (clean_embeddings, outlier_mask)
            
        Example:
            # Remove 5% most extreme outliers
            clean, mask = processor.remove_outliers(embeddings, contamination=0.05)
            # clean.shape = (49195, 512)  # 5% removed
            # mask = [True, True, False, True, ...]  # False = outlier
        """
        from sklearn.neighbors import LocalOutlierFactor
        
        lof = LocalOutlierFactor(n_neighbors=20, contamination=contamination)
        predictions = lof.fit_predict(embeddings)
        
        mask = predictions == 1
        clean_embeddings = embeddings[mask]
        
        n_outliers = np.sum(~mask)
        logger.info(f"Removed {n_outliers} outliers ({n_outliers/len(embeddings)*100:.1f}%)")
        
        return clean_embeddings, mask
