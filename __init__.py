"""
Sample Selection Techniques for mAP Improvement
================================================

A comprehensive library implementing multiple sample selection techniques
with ensemble voting to achieve highest mAP.

Techniques:
- Density-Based Selection (centroid distance)
- Uncertainty-Based Selection (entropy/least confidence/margin)
- Diversity-Based Selection (K-Center/Max-Margin)
- Stratified Selection (class-balanced)
- Hybrid Selection (combined weighted)
- Ensemble Selection (voting-based) ⭐ MAIN FOCUS

Usage:
    from Sample_selection import SampleSelectionPipeline
    
    pipeline = SampleSelectionPipeline()
    results = pipeline.run(target_samples=11256)
"""

from .config import config
from .pipeline import SampleSelectionPipeline
from .data_loader import DataLoader
from .embedding_utils import EmbeddingProcessor
from .evaluation import SelectionEvaluator
from .visualization import SelectionVisualizer

__version__ = "1.0.0"
__author__ = "Avantik"

__all__ = [
    'config',
    'SampleSelectionPipeline',
    'DataLoader',
    'EmbeddingProcessor',
    'SelectionEvaluator',
    'SelectionVisualizer'
]
