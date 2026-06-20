"""
Stratified Sample Selection
============================
MULTI-LABEL AWARE: Each image can contain multiple classes.

PROBLEM: With heavy class overlap (dock_closed: 100%, dock_open: 97%),
naive per-class selection leads to massive duplication. After deduplication,
far fewer unique images are selected than target.

SOLUTION: Multi-pass selection with overlap awareness:
  1. First pass: Select rarest classes (box_in_hand, no_truck, forklift)
  2. Second pass: Fill remaining from under-represented classes
  3. Third pass: Fill to target from any class

Your 8 classes (sorted by rarity):
  7: no_truck (1.3%), 5: box_in_hand (6.8%), 4: forklift (46.5%),
  6: pallet_load (61.2%), 0: person (90.4%), 2: truck (96.0%),
  1: dock_open (97.4%), 3: dock_closed (100%)
"""

import numpy as np
import pandas as pd
from typing import Dict, List, Optional, Set
from .base import BaseSelectionTechnique
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = {
    0: "person", 1: "dock_open", 2: "truck", 3: "dock_closed",
    4: "forklift", 5: "box_in_hand", 6: "pallet_load", 7: "no_truck",
}

# Rarity order: rarest first
RARITY_ORDER = [7, 5, 4, 6, 0, 2, 1, 3]


class StratifiedSelection(BaseSelectionTechnique):
    """
    Multi-label aware stratified selection with overlap handling.
    
    Handles heavy class overlap by:
    1. Selecting rare classes first (dedicated images)
    2. Filling gaps with common classes
    3. Ensuring all 8 classes get covered
    """
    
    def __init__(self, config):
        super().__init__(
            config=config,
            name="Stratified Selection",
            description="Multi-label aware selection across all 8 classes"
        )
        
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
        self._log_start()
        self.validate_inputs(embeddings, img_ids, scores_df, target_samples)
        
        n_samples = len(embeddings)
        target = min(target_samples, n_samples)
        
        use_multilabel = multi_labels is not None
        
        if not use_multilabel and class_labels is None:
            raise ValueError("No class labels provided")
        
        # Track selected images
        selected: Set[int] = set()
        selected_scores: Dict[int, float] = {}
        
        if use_multilabel:
            # Multi-label selection with overlap awareness
            selected, selected_scores = self._select_multilabel(
                embeddings, multi_labels, target
            )
        else:
            # Single-label selection
            selected, selected_scores = self._select_singlelabel(
                embeddings, class_labels, target
            )
        
        # Convert to arrays
        combined_indices = np.array(sorted(selected), dtype=int)
        combined_scores = np.array([selected_scores[i] for i in combined_indices])
        selected_img_ids = img_ids[combined_indices]
        
        # Compute selected distribution
        selected_dist = {}
        if use_multilabel:
            for cid in range(8):
                count = int(multi_labels[combined_indices, cid].sum())
                selected_dist[cid] = count
        else:
            for cid in range(8):
                count = int(np.sum(class_labels[combined_indices] == cid))
                selected_dist[cid] = count
        
        metadata = {
            'n_classes': 8,
            'selected_distribution': selected_dist,
            'mode': 'multi_label' if use_multilabel else 'single_label',
            'target': target,
            'actual_selected': len(combined_indices),
        }
        
        self._log_end(len(combined_indices))
        
        return self.format_results(
            selected_indices=combined_indices,
            selected_ids=selected_img_ids,
            scores=combined_scores,
            metadata=metadata
        )
    
    def _select_multilabel(
        self,
        embeddings: np.ndarray,
        multi_labels: np.ndarray,
        target: int
    ) -> tuple:
        """Multi-label selection with overlap awareness."""
        n_samples = len(embeddings)
        selected = set()
        selected_scores = {}
        
        # Compute centroids for each class
        centroids = {}
        for cid in range(8):
            mask = multi_labels[:, cid] > 0
            if mask.sum() > 0:
                centroids[cid] = np.mean(embeddings[mask], axis=0)
        
        # PASS 1: Select rare classes first (they need dedicated images)
        # Allocate more than proportional to ensure enough unique images
        rare_classes = [7, 5, 4]  # no_truck, box_in_hand, forklift
        for cid in rare_classes:
            mask = multi_labels[:, cid] > 0
            indices = np.where(mask)[0]
            
            if len(indices) == 0:
                continue
            
            # Select all images for rare classes (they're few enough)
            distances = np.linalg.norm(embeddings[indices] - centroids[cid], axis=1)
            
            # Add all rare class images (they're rare, we want them all)
            for idx in indices:
                if idx not in selected:
                    selected.add(int(idx))
                    selected_scores[int(idx)] = float(distances[np.where(indices == idx)[0][0]])
            
            logger.info(f"  Pass 1 [{cid}] {CLASS_NAMES[cid]}: added {len(indices)} images")
        
        # PASS 2: For medium classes, select proportional allocation
        medium_classes = [6, 0, 2]  # pallet_load, person, truck
        remaining = target - len(selected)
        
        if remaining > 0:
            for cid in medium_classes:
                mask = multi_labels[:, cid] > 0
                indices = np.where(mask)[0]
                
                if len(indices) == 0:
                    continue
                
                # How many more do we need from this class?
                currently_selected = sum(1 for i in indices if i in selected)
                needed = max(0, int(remaining * len(indices) / n_samples))
                
                # Select images not yet selected, prefer closest to centroid
                unselected = [i for i in indices if i not in selected]
                if len(unselected) == 0:
                    continue
                
                unselected_arr = np.array(unselected)
                distances = np.linalg.norm(embeddings[unselected_arr] - centroids[cid], axis=1)
                n_pick = min(needed, len(unselected_arr))
                top_k = np.argsort(distances)[:n_pick]
                
                for idx in top_k:
                    global_idx = unselected_arr[idx]
                    selected.add(int(global_idx))
                    selected_scores[int(global_idx)] = float(distances[idx])
                
                logger.info(f"  Pass 2 [{cid}] {CLASS_NAMES[cid]}: added {n_pick} images")
        
        # PASS 3: Fill remaining slots from any unselected images
        remaining = target - len(selected)
        if remaining > 0:
            unselected_all = [i for i in range(n_samples) if i not in selected]
            if len(unselected_all) > 0:
                # Pick random unselected images
                n_fill = min(remaining, len(unselected_all))
                fill_indices = np.random.choice(unselected_all, size=n_fill, replace=False)
                
                for idx in fill_indices:
                    selected.add(int(idx))
                    selected_scores[int(idx)] = 0.0
                
                logger.info(f"  Pass 3: filled {n_fill} remaining slots")
        
        logger.info(f"  Total unique selected: {len(selected)} / {target} target")
        
        return selected, selected_scores
    
    def _select_singlelabel(
        self,
        embeddings: np.ndarray,
        class_labels: np.ndarray,
        target: int
    ) -> tuple:
        """Single-label selection (fallback)."""
        n_samples = len(embeddings)
        selected = set()
        selected_scores = {}
        
        unique_classes = np.unique(class_labels[class_labels >= 0])
        
        for cls_id in unique_classes:
            cls_mask = class_labels == cls_id
            cls_indices = np.where(cls_mask)[0]
            
            if len(cls_indices) == 0:
                continue
            
            # Compute allocation for this class
            n_select = max(1, int(target * len(cls_indices) / n_samples))
            
            # Select closest to centroid
            cls_embeddings = embeddings[cls_indices]
            centroid = np.mean(cls_embeddings, axis=0)
            distances = np.linalg.norm(cls_embeddings - centroid, axis=1)
            
            n_actual = min(n_select, len(cls_indices))
            top_k = np.argsort(distances)[:n_actual]
            
            for idx in top_k:
                global_idx = cls_indices[idx]
                if global_idx not in selected:
                    selected.add(int(global_idx))
                    selected_scores[int(global_idx)] = float(distances[idx])
            
            logger.info(f"  [{cls_id}] {CLASS_NAMES.get(cls_id, '?')}: added {n_actual}")
        
        return selected, selected_scores
    
    def get_technique_info(self) -> Dict:
        return {
            'name': self.name,
            'description': self.description,
            'category': 'Multi-Label Stratified',
            'strengths': [
                'Covers all 8 classes',
                'Handles heavy class overlap',
                'Rare classes get dedicated images',
                'Overlap-aware deduplication'
            ],
            'weaknesses': [
                'Requires class labels',
                'Pass-based approach may not be globally optimal'
            ]
        }
