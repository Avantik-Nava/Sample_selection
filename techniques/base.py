import numpy as np
import pandas as pd
from abc import ABC, abstractmethod
from typing import Dict, List, Optional, Tuple
import logging
import time

logger = logging.getLogger(__name__)


class BaseSelectionTechnique(ABC):
    """
    Abstract base class for all sample selection techniques.
    
    All selection techniques must implement:
    - select(): Core selection logic
    - get_name(): Return technique name
    - get_description(): Return technique description
    
    This base class provides:
    - Common logging
    - Timing utilities
    - Result formatting
    - Validation helpers
    """
    
    def __init__(self, config, name: str, description: str):
        """
        Initialize base selection technique
        
        Args:
            config: SampleSelectionConfig object
            name: Name of the technique
            description: Description of the technique
        """
        self.config = config
        self.name = name
        self.description = description
        self.selected_indices = None
        self.selected_scores = None
        self.execution_time = None
        self.metadata = {}
        
    @abstractmethod
    def select(
        self,
        embeddings: np.ndarray,
        img_ids: np.ndarray,
        scores_df: pd.DataFrame,
        target_samples: int,
        class_labels: Optional[np.ndarray] = None,
        class_allocation: Optional[Dict[int, int]] = None,
        **kwargs
    ) -> Dict:
        """
        Core selection method - must be implemented by subclasses
        
        Args:
            embeddings: Array of shape (n_samples, embedding_dim)
            img_ids: Array of image IDs
            scores_df: DataFrame with confidence scores
            target_samples: Number of samples to select
            **kwargs: Additional parameters
            
        Returns:
            Dict with keys:
                - 'selected_ids': np.ndarray of selected image IDs
                - 'selected_indices': np.ndarray of selected indices
                - 'scores': np.ndarray of selection scores
                - 'metadata': Dict with technique-specific information
        """
        pass
    
    def get_name(self) -> str:
        """Return technique name"""
        return self.name
    
    def get_description(self) -> str:
        """Return technique description"""
        return self.description
    
    def validate_inputs(
        self,
        embeddings: np.ndarray,
        img_ids: np.ndarray,
        scores_df: pd.DataFrame,
        target_samples: int
    ) -> bool:
        """
        Validate input data before selection
        
        Args:
            embeddings: Feature array
            img_ids: Image ID array
            scores_df: Scores DataFrame
            target_samples: Number of samples to select
            
        Returns:
            bool: True if inputs are valid
            
        Raises:
            ValueError: If inputs are invalid
        """
        if embeddings is None or len(embeddings) == 0:
            raise ValueError("Embeddings cannot be empty")
        
        if img_ids is None or len(img_ids) == 0:
            raise ValueError("Image IDs cannot be empty")
        
        if scores_df is None or len(scores_df) == 0:
            raise ValueError("Scores DataFrame cannot be empty")
        
        if target_samples <= 0:
            raise ValueError(f"Target samples must be positive, got {target_samples}")
        
        if target_samples > len(embeddings):
            raise ValueError(
                f"Target samples ({target_samples}) > "
                f"available samples ({len(embeddings)})"
            )
        
        if len(embeddings) != len(img_ids):
            raise ValueError(
                f"Embeddings ({len(embeddings)}) and "
                f"img_ids ({len(img_ids)}) length mismatch"
            )
        
        return True
    
    def _log_start(self):
        """Log technique execution start"""
        logger.info(f"{'='*60}")
        logger.info(f"Starting: {self.name}")
        logger.info(f"Description: {self.description}")
        logger.info(f"{'='*60}")
        self._start_time = time.time()
    
    def _log_end(self, n_selected: int):
        """Log technique execution end"""
        self.execution_time = time.time() - self._start_time
        logger.info(f"Completed: {self.name}")
        logger.info(f"Selected: {n_selected} samples")
        logger.info(f"Time: {self.execution_time:.2f} seconds")
        logger.info(f"{'='*60}")
    
    def format_results(
        self,
        selected_indices: np.ndarray,
        selected_ids: np.ndarray,
        scores: np.ndarray,
        metadata: Optional[Dict] = None
    ) -> Dict:
        """
        Format selection results into standard structure
        
        Args:
            selected_indices: Array of selected indices
            selected_ids: Array of selected image IDs
            scores: Array of selection scores
            metadata: Additional metadata
            
        Returns:
            Dict with standardized result format
        """
        self.selected_indices = selected_indices
        self.selected_scores = scores
        self.metadata = metadata or {}
        
        return {
            'technique': self.name,
            'selected_ids': selected_ids,
            'selected_indices': selected_indices,
            'scores': scores,
            'n_selected': len(selected_indices),
            'execution_time': self.execution_time,
            'metadata': self.metadata
        }
    
    def get_selection_summary(self) -> pd.DataFrame:
        """
        Get summary statistics of selection
        
        Returns:
            pd.DataFrame with summary statistics
        """
        if self.selected_indices is None:
            return pd.DataFrame()
        
        summary = {
            'technique': [self.name],
            'n_selected': [len(self.selected_indices)],
            'mean_score': [np.mean(self.selected_scores) if self.selected_scores is not None else None],
            'std_score': [np.std(self.selected_scores) if self.selected_scores is not None else None],
            'min_score': [np.min(self.selected_scores) if self.selected_scores is not None else None],
            'max_score': [np.max(self.selected_scores) if self.selected_scores is not None else None],
            'execution_time': [self.execution_time]
        }
        
        return pd.DataFrame(summary)
    
    def compute_selection_coverage(
        self,
        selected_indices: np.ndarray,
        embeddings: np.ndarray,
        n_bins: int = 10
    ) -> Dict:
        """
        Compute how well the selection covers the embedding space
        
        Args:
            selected_indices: Selected sample indices
            embeddings: All embeddings
            n_bins: Number of bins for coverage calculation
            
        Returns:
            Dict with coverage metrics
        """
        from sklearn.decomposition import PCA
        
        # Reduce to 2D for coverage computation
        pca = PCA(n_components=2, random_state=42)
        embeddings_2d = pca.fit_transform(embeddings)
        selected_2d = embeddings_2d[selected_indices]
        
        # Compute coverage in each dimension
        coverage_x = len(np.unique(np.digitize(
            selected_2d[:, 0],
            bins=np.linspace(embeddings_2d[:, 0].min(), embeddings_2d[:, 0].max(), n_bins)
        ))) / n_bins
        
        coverage_y = len(np.unique(np.digitize(
            selected_2d[:, 1],
            bins=np.linspace(embeddings_2d[:, 1].min(), embeddings_2d[:, 1].max(), n_bins)
        ))) / n_bins
        
        return {
            'spatial_coverage_x': coverage_x,
            'spatial_coverage_y': coverage_y,
            'overall_coverage': (coverage_x + coverage_y) / 2
        }
