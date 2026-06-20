"""
Sample Selection Techniques - Main Entry Point
===============================================

Uses your EXISTING data:
- saved_embeddings/embeddings.npy
- sample_selection_results/all_image_scores.csv
- sample_selection_results/image_classes_multilabel.csv (multi-label, 8 classes)

MULTI-LABEL: Each image can contain multiple classes.
  All 8 classes are tracked: person, dock_open, truck, dock_closed,
  forklift, box_in_hand, pallet_load, no_truck

Usage:
    python main.py                                # All 5179 images, proportional
    python main.py --target 4000                  # Select 4000 samples
    python main.py --mode balanced                # Equal per class
    python main.py --mode minimum_cap             # Proportional with min 2% per class
    python main.py --voting weighted              # Use weighted voting for ensemble
"""

import argparse
import os
import sys

# Add YOLOX folder to path
yolox_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path.insert(0, yolox_dir)

from Sample_selection.pipeline import SampleSelectionPipeline


def main():
    parser = argparse.ArgumentParser(description="Sample Selection Techniques")
    
    parser.add_argument('--target', '-t', type=int, default=5179,
                        help='Number of samples to select (default: all 5179)')
    
    parser.add_argument('--mode', '-m', type=str, default='proportional',
                        choices=['proportional', 'balanced', 'minimum_cap'],
                        help='Distribution mode (default: proportional)')
    
    parser.add_argument('--voting', type=str, default='weighted',
                        choices=['hard', 'soft', 'weighted'],
                        help='Ensemble voting method (default: weighted)')
    
    args = parser.parse_args()
    
    print(f"\nTarget samples: {args.target}")
    print(f"Distribution mode: {args.mode}")
    print(f"Ensemble voting: {args.voting}\n")
    
    # Create and run pipeline
    pipeline = SampleSelectionPipeline(base_dir=yolox_dir)
    
    # Update voting method
    pipeline.config.ensemble.voting_method = args.voting
    
    # Run
    results = pipeline.run(
        target_samples=args.target,
        distribution_mode=args.mode
    )
    
    # Print summary
    pipeline.print_summary()
    
    # Recommendation
    best = pipeline.get_best_technique()
    print(f"\n{'='*70}")
    print(f"RECOMMENDATION: Use '{best}' for highest mAP")
    print(f"{'='*70}\n")


if __name__ == "__main__":
    main()
