import numpy as np
import pandas as pd
from typing import Dict, List, Optional
from sklearn.metrics import pairwise_distances
from sklearn.decomposition import PCA
import logging

logger = logging.getLogger(__name__)


class SelectionEvaluator:
    """
    Evaluator for comparing different sample selection techniques.
    
    Metrics computed:
    1. Coverage: How well selection covers the embedding space
    2. Diversity: How diverse the selected samples are
    3. Representativeness: How representative of the full dataset
    4. Class Balance: Distribution across classes
    5. Redundancy: Overlap between techniques
    6. Efficiency: Samples selected vs. total
    """
    
    def __init__(self, config):
        self.config = config
        self.results = {}
        
    def evaluate(
        self,
        embeddings: np.ndarray,
        selected_indices: np.ndarray,
        technique_name: str,
        class_labels: Optional[np.ndarray] = None
    ) -> Dict:
        """
        Comprehensive evaluation of a selection technique
        
        Args:
            embeddings: All embeddings (n_samples, n_features)
            selected_indices: Indices of selected samples
            technique_name: Name of the technique
            class_labels: Optional class labels for balance computation
            
        Returns:
            Dict with all evaluation metrics
        """
        logger.info(f"Evaluating: {technique_name}")
        
        selected_embeddings = embeddings[selected_indices]
        
        metrics = {
            'technique': technique_name,
            'n_selected': len(selected_indices),
            'n_total': len(embeddings),
            'selection_ratio': len(selected_indices) / len(embeddings)
        }
        
        # 1. Coverage Metrics
        metrics['coverage'] = self._compute_coverage(embeddings, selected_embeddings)
        
        # 2. Diversity Metrics
        metrics['diversity'] = self._compute_diversity(selected_embeddings)
        
        # 3. Representativeness Metrics
        metrics['representativeness'] = self._compute_representativeness(
            embeddings, selected_embeddings
        )
        
        # 4. Class Balance (if labels provided)
        if class_labels is not None:
            metrics['class_balance'] = self._compute_class_balance(
                class_labels, selected_indices
            )
        
        # Store results
        self.results[technique_name] = metrics
        
        return metrics
    
    def _compute_coverage(
        self,
        all_embeddings: np.ndarray,
        selected_embeddings: np.ndarray
    ) -> Dict:
        """
        Compute how well selection covers the embedding space
        
        Metrics:
        - Bounding box coverage: % of space covered
        - Convex hull volume: Volume of selected space
        - Centroid distance: How close to global centroid
        """
        # Reduce to 2D for coverage computation
        pca = PCA(n_components=2, random_state=42)
        all_2d = pca.fit_transform(all_embeddings)
        selected_2d = pca.transform(selected_embeddings)
        
        # Bounding box coverage
        all_min = all_2d.min(axis=0)
        all_max = all_2d.max(axis=0)
        sel_min = selected_2d.min(axis=0)
        sel_max = selected_2d.max(axis=0)
        
        coverage = (sel_max - sel_min) / (all_max - all_min + 1e-10)
        
        # Centroid distance
        global_centroid = np.mean(all_2d, axis=0)
        selected_centroid = np.mean(selected_2d, axis=0)
        centroid_distance = np.linalg.norm(global_centroid - selected_centroid)
        
        return {
            'bounding_box_coverage_x': float(coverage[0]),
            'bounding_box_coverage_y': float(coverage[1]),
            'overall_coverage': float(np.mean(coverage)),
            'centroid_distance': float(centroid_distance)
        }
    
    def _compute_diversity(self, selected_embeddings: np.ndarray) -> Dict:
        """
        Compute diversity of selected samples
        
        Metrics:
        - Mean pairwise distance: Average distance between all pairs
        - Min pairwise distance: Minimum distance (redundancy indicator)
        -_std pairwise distance: Spread of distances
        """
        if len(selected_embeddings) < 2:
            return {
                'mean_pairwise_distance': 0.0,
                'min_pairwise_distance': 0.0,
                'std_pairwise_distance': 0.0,
                'diversity_score': 0.0
            }
        
        # Compute pairwise distances
        distances = pairwise_distances(selected_embeddings)
        
        # Get upper triangle (excluding diagonal)
        n = len(selected_embeddings)
        upper_tri_indices = np.triu_indices(n, k=1)
        pairwise_dist = distances[upper_tri_indices]
        
        return {
            'mean_pairwise_distance': float(np.mean(pairwise_dist)),
            'min_pairwise_distance': float(np.min(pairwise_dist)),
            'std_pairwise_distance': float(np.std(pairwise_dist)),
            'diversity_score': float(np.mean(pairwise_dist))
        }
    
    def _compute_representativeness(
        self,
        all_embeddings: np.ndarray,
        selected_embeddings: np.ndarray
    ) -> Dict:
        """
        Compute how representative selected samples are of full dataset
        
        Metrics:
        - Mean distance to global centroid
        - Distribution similarity (KS test)
        - Reconstruction error (PCA)
        """
        # Global statistics
        global_mean = np.mean(all_embeddings, axis=0)
        global_std = np.std(all_embeddings, axis=0)
        
        # Selected statistics
        selected_mean = np.mean(selected_embeddings, axis=0)
        
        # Mean distance to centroid
        distances_to_centroid = np.linalg.norm(
            selected_embeddings - global_mean, axis=1
        )
        
        # Distribution similarity using KS test
        from scipy import stats
        ks_stats = []
        for dim in range(min(10, all_embeddings.shape[1])):
            ks_stat, _ = stats.ks_2samp(
                all_embeddings[:, dim],
                selected_embeddings[:, dim]
            )
            ks_stats.append(ks_stat)
        
        # PCA reconstruction error
        pca = PCA(n_components=min(50, all_embeddings.shape[1]), random_state=42)
        pca.fit(all_embeddings)
        
        all_reconstructed = pca.inverse_transform(pca.transform(all_embeddings))
        selected_reconstructed = pca.inverse_transform(pca.transform(selected_embeddings))
        
        all_recon_error = np.mean((all_embeddings - all_reconstructed) ** 2)
        selected_recon_error = np.mean((selected_embeddings - selected_reconstructed) ** 2)
        
        return {
            'mean_distance_to_centroid': float(np.mean(distances_to_centroid)),
            'ks_similarity': float(1.0 - np.mean(ks_stats)),
            'reconstruction_error_ratio': float(selected_recon_error / (all_recon_error + 1e-10)),
            'representativeness_score': float(1.0 - np.mean(ks_stats))
        }
    
    def _compute_class_balance(
        self,
        class_labels: np.ndarray,
        selected_indices: np.ndarray
    ) -> Dict:
        """
        Compute class balance of selection
        
        Metrics:
        - KL divergence from uniform
        - Entropy of distribution
        - Max/min class ratio
        """
        unique_classes = np.unique(class_labels)
        n_classes = len(unique_classes)
        
        # Original distribution
        original_dist = np.bincount(class_labels, minlength=n_classes)
        original_prop = original_dist / original_dist.sum()
        
        # Selected distribution
        selected_labels = class_labels[selected_indices]
        selected_dist = np.bincount(selected_labels, minlength=n_classes)
        selected_prop = selected_dist / selected_dist.sum()
        
        # KL Divergence
        kl_div = np.sum(
            original_prop * np.log((original_prop + 1e-10) / (selected_prop + 1e-10))
        )
        
        # Entropy
        entropy = -np.sum(selected_prop * np.log(selected_prop + 1e-10))
        max_entropy = np.log(n_classes)
        normalized_entropy = entropy / max_entropy
        
        # Max/min ratio
        max_ratio = np.max(selected_prop) / (np.min(selected_prop) + 1e-10)
        
        return {
            'kl_divergence': float(kl_div),
            'entropy': float(entropy),
            'normalized_entropy': float(normalized_entropy),
            'max_min_ratio': float(max_ratio),
            'balance_score': float(1.0 - kl_div),
            'original_distribution': original_prop.tolist(),
            'selected_distribution': selected_prop.tolist()
        }
    
    def compare_techniques(self) -> pd.DataFrame:
        """
        Compare all evaluated techniques
        
        Returns:
            DataFrame with comparison metrics
        """
        if not self.results:
            return pd.DataFrame()
        
        rows = []
        for technique, metrics in self.results.items():
            row = {
                'technique': technique,
                'n_selected': metrics['n_selected'],
                'coverage': metrics['coverage']['overall_coverage'],
                'diversity': metrics['diversity']['diversity_score'],
                'representativeness': metrics['representativeness']['representativeness_score']
            }
            
            if 'class_balance' in metrics:
                row['balance'] = metrics['class_balance']['balance_score']
            
            rows.append(row)
        
        df = pd.DataFrame(rows)
        
        # Add composite score
        df['composite_score'] = (
            0.3 * df['coverage'] +
            0.3 * df['diversity'] +
            0.2 * df['representativeness'] +
            0.2 * df.get('balance', 0.5)
        )
        
        return df.sort_values('composite_score', ascending=False)
    
    def get_best_technique(self) -> str:
        """
        Get the best technique based on composite score
        """
        comparison = self.compare_techniques()
        if comparison.empty:
            return None
        return comparison.iloc[0]['technique']
    
    def generate_report(self) -> str:
        """
        Generate detailed evaluation report
        """
        report = []
        report.append("=" * 70)
        report.append("SAMPLE SELECTION EVALUATION REPORT")
        report.append("=" * 70)
        
        comparison = self.compare_techniques()
        if not comparison.empty:
            report.append("\nCOMPARISON SUMMARY:")
            report.append(comparison.to_string(index=False))
            
            best = self.get_best_technique()
            report.append(f"\nBEST TECHNIQUE: {best}")
        
        report.append("\n" + "=" * 70)
        
        return "\n".join(report)
