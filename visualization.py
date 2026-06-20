import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from typing import Dict, List, Optional
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import logging
import os

logger = logging.getLogger(__name__)


class SelectionVisualizer:
    """
    Visualization tools for sample selection results.
    
    Creates:
    1. Technique comparison charts
    2. Embedding space visualizations
    3. Distribution plots
    4. Voting/ensemble visualizations
    """
    
    def __init__(self, config):
        self.config = config
        self.colors = config.visualization.color_palette
        self.save_dir = config.paths.plots_dir
        os.makedirs(self.save_dir, exist_ok=True)
        
    def plot_technique_comparison(
        self,
        comparison_df: pd.DataFrame,
        save_name: str = "technique_comparison.png"
    ):
        """
        Bar chart comparing all techniques
        
        Shows coverage, diversity, representativeness, and balance
        """
        fig, axes = plt.subplots(2, 2, figsize=(14, 10))
        fig.suptitle("Sample Selection Technique Comparison", fontsize=16, fontweight='bold')
        
        techniques = comparison_df['technique'].values
        
        # Coverage
        axes[0, 0].barh(techniques, comparison_df['coverage'], color=self.colors[0])
        axes[0, 0].set_xlabel('Coverage Score')
        axes[0, 0].set_title('Space Coverage')
        axes[0, 0].set_xlim(0, 1)
        
        # Diversity
        axes[0, 1].barh(techniques, comparison_df['diversity'], color=self.colors[1])
        axes[0, 1].set_xlabel('Diversity Score')
        axes[0, 1].set_title('Sample Diversity')
        axes[0, 1].set_xlim(0, 1)
        
        # Representativeness
        axes[1, 0].barh(techniques, comparison_df['representativeness'], color=self.colors[2])
        axes[1, 0].set_xlabel('Representativeness Score')
        axes[1, 0].set_title('Dataset Representativeness')
        axes[1, 0].set_xlim(0, 1)
        
        # Composite Score
        axes[1, 1].barh(techniques, comparison_df['composite_score'], color=self.colors[3])
        axes[1, 1].set_xlabel('Composite Score')
        axes[1, 1].set_title('Overall Performance (Composite)')
        axes[1, 1].set_xlim(0, 1)
        
        plt.tight_layout()
        
        if self.config.visualization.save_plots:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=self.config.visualization.dpi, bbox_inches='tight')
            logger.info(f"Saved comparison plot: {save_path}")
        
        if self.config.visualization.show_plots:
            plt.show()
        
        plt.close()
    
    def plot_embedding_space(
        self,
        embeddings: np.ndarray,
        selected_indices: np.ndarray,
        technique_name: str,
        method: str = "pca",
        save_name: Optional[str] = None
    ):
        """
        2D visualization of selected samples in embedding space
        
        Shows:
        - All samples (gray)
        - Selected samples (colored)
        - Centroid (red star)
        """
        # Reduce dimensions
        max_tsne_samples = 10000
        
        if method == "pca":
            reducer = PCA(n_components=2, random_state=42)
            embeddings_2d = reducer.fit_transform(embeddings)
        else:
            reducer = TSNE(n_components=2, random_state=42, perplexity=30)
            if len(embeddings) > max_tsne_samples:
                # Subsample for t-SNE to avoid memory issues
                rng = np.random.RandomState(42)
                subset_idx = rng.choice(len(embeddings), max_tsne_samples, replace=False)
                subset_embeddings = embeddings[subset_idx]
                embeddings_2d_full = reducer.fit_transform(subset_embeddings)
                # Project remaining points using PCA as fallback
                pca = PCA(n_components=2, random_state=42)
                pca.fit(embeddings[subset_idx])
                all_idx = np.arange(len(embeddings))
                unseen_idx = np.setdiff1d(all_idx, subset_idx)
                embeddings_2d = np.empty((len(embeddings), 2))
                embeddings_2d[subset_idx] = embeddings_2d_full
                if len(unseen_idx) > 0:
                    embeddings_2d[unseen_idx] = pca.transform(embeddings[unseen_idx])
            else:
                embeddings_2d = reducer.fit_transform(embeddings)
        selected_2d = embeddings_2d[selected_indices]
        
        # Compute centroid
        centroid = np.mean(embeddings_2d, axis=0)
        
        fig, ax = plt.subplots(figsize=(12, 8))
        
        # Plot all samples
        ax.scatter(
            embeddings_2d[:, 0], embeddings_2d[:, 1],
            c='lightgray', alpha=0.3, s=10, label='All samples'
        )
        
        # Plot selected samples
        ax.scatter(
            selected_2d[:, 0], selected_2d[:, 1],
            c=self.colors[0], alpha=0.7, s=30, label=f'Selected ({len(selected_indices)})'
        )
        
        # Plot centroid
        ax.scatter(
            centroid[0], centroid[1],
            c='red', marker='*', s=200, label='Centroid'
        )
        
        ax.set_title(f'{technique_name} - Embedding Space Visualization', fontsize=14)
        ax.set_xlabel('Component 1')
        ax.set_ylabel('Component 2')
        ax.legend()
        ax.grid(True, alpha=0.3)
        
        if save_name is None:
            save_name = f"{technique_name.lower().replace(' ', '_')}_embedding.png"
        
        if self.config.visualization.save_plots:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=self.config.visualization.dpi, bbox_inches='tight')
            logger.info(f"Saved embedding plot: {save_path}")
        
        if self.config.visualization.show_plots:
            plt.show()
        
        plt.close()
    
    def plot_voting_results(
        self,
        vote_counts: np.ndarray,
        final_scores: np.ndarray,
        technique_weights: Dict[str, float],
        save_name: str = "ensemble_voting.png"
    ):
        """
        Visualize ensemble voting results
        
        Shows:
        - Distribution of vote counts
        - Final score distribution
        - Technique weights pie chart
        """
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        fig.suptitle("Ensemble Voting Analysis", fontsize=14, fontweight='bold')
        
        # Vote count distribution
        axes[0].hist(vote_counts, bins=20, color=self.colors[0], edgecolor='black')
        axes[0].set_xlabel('Number of Votes')
        axes[0].set_ylabel('Count')
        axes[0].set_title('Vote Count Distribution')
        axes[0].axvline(
            x=self.config.ensemble.min_votes_threshold,
            color='red', linestyle='--',
            label=f'Threshold = {self.config.ensemble.min_votes_threshold}'
        )
        axes[0].legend()
        
        # Final score distribution
        axes[1].hist(final_scores, bins=30, color=self.colors[1], edgecolor='black')
        axes[1].set_xlabel('Final Score')
        axes[1].set_ylabel('Count')
        axes[1].set_title('Final Score Distribution')
        
        # Technique weights pie chart
        labels = list(technique_weights.keys())
        sizes = list(technique_weights.values())
        colors = self.colors[:len(labels)]
        
        axes[2].pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%')
        axes[2].set_title('Technique Weights')
        
        plt.tight_layout()
        
        if self.config.visualization.save_plots:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=self.config.visualization.dpi, bbox_inches='tight')
            logger.info(f"Saved voting plot: {save_path}")
        
        if self.config.visualization.show_plots:
            plt.show()
        
        plt.close()
    
    def plot_class_distribution(
        self,
        class_labels: np.ndarray,
        selected_indices: np.ndarray,
        technique_name: str,
        class_names: Optional[List[str]] = None,
        save_name: Optional[str] = None
    ):
        """
        Compare class distribution before and after selection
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
        
        # Class names
        if class_names is None:
            class_names = [f'Class {i}' for i in range(n_classes)]
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        fig.suptitle(f'{technique_name} - Class Distribution', fontsize=14)
        
        x = np.arange(n_classes)
        width = 0.35
        
        # Original distribution
        axes[0].bar(x, original_prop, width, label='Original', color='gray')
        axes[0].set_xlabel('Class')
        axes[0].set_ylabel('Proportion')
        axes[0].set_title('Original Distribution')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(class_names, rotation=45)
        axes[0].legend()
        
        # Selected distribution
        axes[1].bar(x - width/2, original_prop, width, label='Original', color='gray')
        axes[1].bar(x + width/2, selected_prop, width, label='Selected', color=self.colors[0])
        axes[1].set_xlabel('Class')
        axes[1].set_ylabel('Proportion')
        axes[1].set_title('Distribution Comparison')
        axes[1].set_xticks(x)
        axes[1].set_xticklabels(class_names, rotation=45)
        axes[1].legend()
        
        plt.tight_layout()
        
        if save_name is None:
            save_name = f"{technique_name.lower().replace(' ', '_')}_class_dist.png"
        
        if self.config.visualization.save_plots:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=self.config.visualization.dpi, bbox_inches='tight')
            logger.info(f"Saved class distribution plot: {save_path}")
        
        if self.config.visualization.show_plots:
            plt.show()
        
        plt.close()
    
    def plot_selection_summary(
        self,
        all_results: Dict[str, Dict],
        save_name: str = "selection_summary.png"
    ):
        """
        Summary plot showing all techniques side by side
        """
        n_techniques = len(all_results)
        fig, axes = plt.subplots(2, 3, figsize=(15, 10))
        fig.suptitle("Sample Selection Techniques Summary", fontsize=16, fontweight='bold')
        
        axes = axes.flatten()
        
        for idx, (technique, result) in enumerate(all_results.items()):
            if idx >= 6:
                break
            
            ax = axes[idx]
            
            # Plot score distribution
            scores = result.get('scores', np.array([0]))
            ax.hist(scores, bins=20, color=self.colors[idx % len(self.colors)], 
                   edgecolor='black', alpha=0.7)
            
            ax.set_title(technique, fontsize=12, fontweight='bold')
            ax.set_xlabel('Selection Score')
            ax.set_ylabel('Count')
            ax.grid(True, alpha=0.3)
        
        # Hide empty subplots
        for idx in range(n_techniques, 6):
            axes[idx].set_visible(False)
        
        plt.tight_layout()
        
        if self.config.visualization.save_plots:
            save_path = os.path.join(self.save_dir, save_name)
            plt.savefig(save_path, dpi=self.config.visualization.dpi, bbox_inches='tight')
            logger.info(f"Saved summary plot: {save_path}")
        
        if self.config.visualization.show_plots:
            plt.show()
        
        plt.close()
