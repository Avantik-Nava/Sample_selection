"""
Sample Selection Pipeline
========================
Uses EXISTING data directly:
- saved_embeddings/embeddings.npy
- sample_selection_results/all_image_scores.csv
- sample_selection_results/image_classes_multilabel.csv (multi-label)

MULTI-LABEL: Each image can contain multiple classes.
  Stratified selection ensures all 8 classes get covered.
"""

import os
import sys
import numpy as np
import pandas as pd
import logging
import time
from typing import Dict

from .data_loader import DataLoader, CLASS_NAMES
from .evaluation import SelectionEvaluator
from .visualization import SelectionVisualizer

from .techniques import (
    DensitySelection,
    UncertaintySelection,
    DiversitySelection,
    StratifiedSelection,
    HybridSelection,
    EnsembleSelection
)

logger = logging.getLogger(__name__)


class SampleSelectionPipeline:
    def __init__(self, base_dir=None, config=None):
        if base_dir is None:
            base_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        
        self.base_dir = base_dir
        
        if config is None:
            from .config import config as default_config
            self.config = default_config
        else:
            self.config = config
        
        self.data_loader = DataLoader(self.config)
        self.evaluator = SelectionEvaluator(self.config)
        self.visualizer = SelectionVisualizer(self.config)
        
        self.techniques = {
            'density': DensitySelection(self.config),
            'uncertainty': UncertaintySelection(self.config),
            'diversity': DiversitySelection(self.config),
            'stratified': StratifiedSelection(self.config),
            'hybrid': HybridSelection(self.config),
            'ensemble': EnsembleSelection(self.config)
        }
        
        self.all_results = {}
        self.embeddings = None
        self.img_ids = None
        self.scores_df = None
        self.class_labels = None
        self.multi_labels = None
        self.class_allocation = None
        
    def run(
        self,
        target_samples: int = 5179,
        distribution_mode: str = "proportional"
    ) -> Dict:
        pipeline_start = time.time()
        
        print("=" * 70)
        print("SAMPLE SELECTION PIPELINE")
        print(f"Distribution mode: {distribution_mode}")
        print(f"Class strategy: Multi-label (8 classes)")
        print("=" * 70)
        
        # Step 1: Load existing data
        print("\n[Step 1/6] Loading existing data...")
        self._load_data()
        
        # Cap target to available samples
        available = len(self.embeddings)
        if target_samples > available:
            print(f"\n  WARNING: target ({target_samples}) > available ({available})")
            print(f"  Capping target to {available}")
            target_samples = available
        
        # Step 2: Compute per-class allocation
        print(f"\n[Step 2/6] Computing per-class allocation (target: {target_samples})...")
        self._compute_allocation(target_samples, distribution_mode)
        
        # Step 3: Run all techniques
        print(f"\n[Step 3/6] Running selection techniques...")
        self._run_techniques(target_samples)
        
        # Step 4: Evaluate
        print("\n[Step 4/6] Evaluating techniques...")
        self._evaluate_techniques()
        
        # Step 5: Visualizations
        print("\n[Step 5/6] Generating visualizations...")
        self._generate_visualizations()
        
        # Step 6: Save results
        print("\n[Step 6/6] Saving results...")
        self._save_results()
        
        pipeline_time = time.time() - pipeline_start
        
        print("\n" + "=" * 70)
        print(f"PIPELINE COMPLETE - Total time: {pipeline_time:.2f} seconds")
        print("=" * 70)
        
        return self.all_results
    
    def _load_data(self):
        embeddings, img_ids, scores_df = self.data_loader.load()
        
        self.embeddings = embeddings
        self.img_ids = img_ids
        self.scores_df = scores_df
        self.class_labels = self.data_loader.class_labels
        self.multi_labels = self.data_loader.multi_labels
        
        print(f"\nLoaded:")
        print(f"  - Embeddings: {self.embeddings.shape}")
        print(f"  - Scores: {len(self.scores_df)} images")
        
        info = self.data_loader.get_class_info()
        if "classes" in info:
            print(f"  - Classes: {len(info['classes'])}")
            for cid, cinfo in info['classes'].items():
                print(f"      [{cid}] {cinfo['name']}: {cinfo['count']} ({cinfo['proportion']*100:.1f}%)")
        else:
            print(f"  - Classes: No labels, using synthetic")
    
    def _compute_allocation(self, target_samples: int, mode: str):
        self.class_allocation = self.data_loader.compute_class_allocation(
            target_samples, mode=mode
        )
    
    def _run_techniques(self, target_samples: int):
        for name, technique in self.techniques.items():
            print(f"\n--- {technique.name} ---")
            
            try:
                result = technique.select(
                    embeddings=self.embeddings,
                    img_ids=self.img_ids,
                    scores_df=self.scores_df,
                    target_samples=target_samples,
                    class_labels=self.class_labels,
                    multi_labels=self.multi_labels,
                    class_allocation=self.class_allocation
                )
                
                self.all_results[name] = result
                print(f"  Selected {result['n_selected']} samples ({result['execution_time']:.2f}s)")
                
                # Show per-class coverage
                if self.multi_labels is not None and result['n_selected'] > 0:
                    selected_ml = self.multi_labels[result['selected_indices']]
                    print(f"  Class coverage:")
                    for cid in range(8):
                        name_cls = CLASS_NAMES[cid]
                        count = int(selected_ml[:, cid].sum())
                        total = int(self.multi_labels[:, cid].sum())
                        pct = count / total * 100 if total > 0 else 0
                        print(f"    [{cid}] {name_cls:15s}: {count:5d}/{total:5d} ({pct:5.1f}%)")
                
            except Exception as e:
                print(f"  Failed: {str(e)}")
                import traceback
                traceback.print_exc()
                self.all_results[name] = None
    
    def _evaluate_techniques(self):
        for name, result in self.all_results.items():
            if result is None:
                continue
            
            try:
                metrics = self.evaluator.evaluate(
                    embeddings=self.embeddings,
                    selected_indices=result['selected_indices'],
                    technique_name=name,
                    class_labels=self.class_labels
                )
                
                self.all_results[name]['metrics'] = metrics
                
                print(f"\n  {name}:")
                print(f"    Coverage: {metrics['coverage']['overall_coverage']:.3f}")
                print(f"    Diversity: {metrics['diversity']['diversity_score']:.3f}")
                print(f"    Representativeness: {metrics['representativeness']['representativeness_score']:.3f}")
                
            except Exception as e:
                print(f"  Evaluation failed for {name}: {str(e)}")
    
    def _generate_visualizations(self):
        try:
            comparison_df = self.evaluator.compare_techniques()
            if not comparison_df.empty:
                self.visualizer.plot_technique_comparison(comparison_df)
            
            for name, result in self.all_results.items():
                if result is None:
                    continue
                
                self.visualizer.plot_embedding_space(
                    embeddings=self.embeddings,
                    selected_indices=result['selected_indices'],
                    technique_name=name
                )
            
            self.visualizer.plot_selection_summary(self.all_results)
            print("  Visualizations saved to output/plots/")
            
        except Exception as e:
            print(f"  Visualization failed: {str(e)}")
    
    def _save_results(self):
        output_dir = os.path.join(self.base_dir, "Sample_selection", "output", "selections")
        os.makedirs(output_dir, exist_ok=True)
        
        for name, result in self.all_results.items():
            if result is None:
                continue
            
            df = pd.DataFrame({
                'img_id': result['selected_ids'],
                'selection_score': result['scores'],
                'technique': name
            })
            
            save_path = os.path.join(output_dir, f"{name}_selected.csv")
            df.to_csv(save_path, index=False)
            print(f"  Saved: {save_path}")
        
        comparison_df = self.evaluator.compare_techniques()
        if not comparison_df.empty:
            report_dir = os.path.join(self.base_dir, "Sample_selection", "output", "reports")
            os.makedirs(report_dir, exist_ok=True)
            comparison_path = os.path.join(report_dir, "technique_comparison.csv")
            comparison_df.to_csv(comparison_path, index=False)
            print(f"  Saved: {comparison_path}")
    
    def get_best_technique(self) -> str:
        return self.evaluator.get_best_technique()
    
    def print_summary(self):
        print("\n" + "=" * 70)
        print("SAMPLE SELECTION SUMMARY")
        print("=" * 70)
        
        for name, result in self.all_results.items():
            if result is None:
                print(f"\n{name}: FAILED")
                continue
            
            print(f"\n{name}:")
            print(f"  Selected: {result['n_selected']} samples")
            print(f"  Time: {result['execution_time']:.2f}s")
            
            if 'metrics' in result:
                m = result['metrics']
                print(f"  Coverage: {m['coverage']['overall_coverage']:.3f}")
                print(f"  Diversity: {m['diversity']['diversity_score']:.3f}")
        
        print("\n" + "=" * 70)
        best = self.get_best_technique()
        print(f"BEST TECHNIQUE: {best}")
        print("=" * 70)
