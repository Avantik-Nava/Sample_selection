"""
Load embeddings, scores, and class labels for sample selection.

MULTI-LABEL APPROACH:
  Each image can contain multiple classes. We use the multi-label CSV
  (image_classes_multilabel.csv) which tracks ALL 8 classes per image.

Class allocation for distribution-aware selection:
  - proportional: Allocate based on how many images contain each class
  - balanced: Equal allocation per class
  - minimum_cap: Proportional but with minimum guarantee for rare classes

Your 8 classes:
  0: person (90.4%), 1: dock_open (97.4%), 2: truck (96.0%),
  3: dock_closed (100%), 4: forklift (46.5%), 5: box_in_hand (6.8%),
  6: pallet_load (61.2%), 7: no_truck (1.3%)
"""

import os
import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
import logging

logger = logging.getLogger(__name__)

CLASS_NAMES = {
    0: "person", 1: "dock_open", 2: "truck", 3: "dock_closed",
    4: "forklift", 5: "box_in_hand", 6: "pallet_load", 7: "no_truck",
}


class DataLoader:
    """Load and prepare data for sample selection."""
    
    def __init__(self, config):
        self.config = config
        self.embeddings = None
        self.img_ids = None
        self.scores_df = None
        self.class_labels = None    # Dominant class per image (0-7)
        self.multi_labels = None    # Multi-label matrix (n_images, 8)
        self.image_class_counts = None  # Per-image class instance counts (n_images, 8)
        
    def load(
        self,
        embeddings_path: str = None,
        scores_path: str = None,
        classes_path: str = None,
    ) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:
        if embeddings_path is None:
            embeddings_path = self.config.paths.embedding_path
        if scores_path is None:
            scores_path = self.config.paths.image_scores_path
        
        # Load embeddings
        logger.info(f"Loading embeddings from {embeddings_path}")
        self.embeddings = np.load(embeddings_path)
        logger.info(f"  Shape: {self.embeddings.shape}")
        
        # Load scores
        logger.info(f"Loading scores from {scores_path}")
        self.scores_df = pd.read_csv(scores_path)
        
        # Load multi-label CSV
        multilabel_path = os.path.join(
            os.path.dirname(scores_path), "image_classes_multilabel.csv"
        )
        singlelabel_path = os.path.join(
            os.path.dirname(scores_path), "image_classes.csv"
        )
        
        if os.path.exists(multilabel_path):
            self._load_multilabel_csv(multilabel_path)
        elif os.path.exists(singlelabel_path):
            self._load_singlelabel_csv(singlelabel_path)
        else:
            logger.warning("No class label files found. Using synthetic labels.")
            self._create_synthetic_labels()
        
        # Handle length mismatch
        n_emb = len(self.embeddings)
        n_scores = len(self.scores_df)
        
        if n_emb != n_scores:
            logger.warning(
                f"Length mismatch: embeddings={n_emb}, scores={n_scores}. Using min."
            )
            min_len = min(n_emb, n_scores)
            self.embeddings = self.embeddings[:min_len]
            self.scores_df = self.scores_df.iloc[:min_len].reset_index(drop=True)
            if self.class_labels is not None:
                self.class_labels = self.class_labels[:min_len]
            if self.multi_labels is not None:
                self.multi_labels = self.multi_labels[:min_len]
        
        self.img_ids = self.scores_df["img_id"].values
        logger.info(f"Loaded {len(self.embeddings)} samples")
        
        return self.embeddings, self.img_ids, self.scores_df
    
    def _load_multilabel_csv(self, path: str):
        """Load multi-label CSV: img_id, classes (pipe-separated), class_ids."""
        df = pd.read_csv(path)
        n = len(df)
        
        # Build multi-label matrix (n_images, 8)
        self.multi_labels = np.zeros((n, 8), dtype=np.float32)
        self.class_labels = np.zeros(n, dtype=int)
        
        for i, row in df.iterrows():
            class_names = str(row["classes"]).split("|")
            for cn in class_names:
                cn = cn.strip()
                for cid, name in CLASS_NAMES.items():
                    if name == cn:
                        self.multi_labels[i, cid] = 1.0
            
            # Dominant class = class with fewest total images (rarest)
            present = np.where(self.multi_labels[i] > 0)[0]
            if len(present) > 0:
                # Count total images per class to find rarest
                class_totals = self.multi_labels.sum(axis=0)
                # Among present classes, pick the one with fewest total images
                best = min(present, key=lambda c: class_totals[c] if class_totals[c] > 0 else float('inf'))
                self.class_labels[i] = best
        
        # Print distribution
        class_image_counts = self.multi_labels.sum(axis=0)
        logger.info(f"Loaded multi-label: {n} images, 8 classes")
        for cid in range(8):
            name = CLASS_NAMES[cid]
            count = int(class_image_counts[cid])
            pct = count / n * 100
            logger.info(f"  [{cid}] {name:15s}: {count:5d} images ({pct:5.1f}%)")
    
    def _load_singlelabel_csv(self, path: str):
        """Fallback: load single-label CSV."""
        df = pd.read_csv(path)
        self.class_labels = df["class_id"].values
        self.multi_labels = None
        logger.info(f"Loaded single-label: {len(df)} images")
    
    def _create_synthetic_labels(self):
        from sklearn.cluster import KMeans
        n_clusters = min(8, len(self.embeddings) // 100)
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        self.class_labels = kmeans.fit_predict(self.embeddings)
        self.multi_labels = None
    
    def compute_class_allocation(
        self,
        target_samples: int,
        mode: str = "proportional"
    ) -> Dict[int, int]:
        """
        Compute per-class sample allocation.
        
        Args:
            target_samples: Total samples to select
            mode: "proportional", "balanced", or "minimum_cap"
            
        Returns:
            {class_id: n_samples} mapping
        """
        n_images = len(self.class_labels) if self.class_labels is not None else 0
        
        if n_images == 0:
            return {cid: target_samples // 8 for cid in range(8)}
        
        if mode == "proportional":
            # Allocate based on how many images contain each class
            if self.multi_labels is not None:
                class_counts = self.multi_labels.sum(axis=0)
            else:
                class_counts = np.zeros(8)
                for cid in range(8):
                    class_counts[cid] = np.sum(self.class_labels == cid)
            
            total = class_counts.sum()
            allocation = {}
            for cid in range(8):
                if total > 0:
                    allocation[cid] = max(1, int(round(target_samples * class_counts[cid] / total)))
                else:
                    allocation[cid] = target_samples // 8
            
            # Adjust to match target exactly
            diff = target_samples - sum(allocation.values())
            if diff != 0:
                # Add/remove from largest class
                largest = max(allocation, key=allocation.get)
                allocation[largest] = max(1, allocation[largest] + diff)
        
        elif mode == "balanced":
            per_class = target_samples // 8
            remainder = target_samples % 8
            allocation = {}
            for cid in range(8):
                allocation[cid] = per_class + (1 if cid < remainder else 0)
        
        elif mode == "minimum_cap":
            # Proportional but guarantee minimum 2% per class
            min_per_class = max(1, int(target_samples * 0.02))
            remaining = target_samples - min_per_class * 8
            
            if self.multi_labels is not None:
                class_counts = self.multi_labels.sum(axis=0)
            else:
                class_counts = np.zeros(8)
                for cid in range(8):
                    class_counts[cid] = np.sum(self.class_labels == cid)
            
            total = class_counts.sum()
            allocation = {}
            for cid in range(8):
                if total > 0:
                    alloc = min_per_class + int(remaining * class_counts[cid] / total)
                else:
                    alloc = min_per_class
                allocation[cid] = max(min_per_class, alloc)
            
            # Adjust to match target
            diff = target_samples - sum(allocation.values())
            if diff != 0:
                largest = max(allocation, key=allocation.get)
                allocation[largest] = max(min_per_class, allocation[largest] + diff)
        
        else:
            raise ValueError(f"Unknown mode: {mode}")
        
        # Print allocation
        logger.info(f"Class allocation ({mode}):")
        for cid in range(8):
            name = CLASS_NAMES[cid]
            n = allocation.get(cid, 0)
            available = int(self.multi_labels[:, cid].sum()) if self.multi_labels is not None else 0
            logger.info(f"  [{cid}] {name:15s}: {n:5d} (available: {available})")
        logger.info(f"  {'TOTAL':15s}: {sum(allocation.values())}")
        
        return allocation
    
    def get_class_info(self) -> Dict:
        if self.class_labels is None:
            return {"status": "no_labels"}
        
        info = {"n_images": len(self.class_labels), "classes": {}}
        
        for cid in range(8):
            name = CLASS_NAMES[cid]
            if self.multi_labels is not None:
                count = int(self.multi_labels[:, cid].sum())
            else:
                count = int(np.sum(self.class_labels == cid))
            info["classes"][cid] = {
                "name": name,
                "count": count,
                "proportion": count / len(self.class_labels),
            }
        
        return info
