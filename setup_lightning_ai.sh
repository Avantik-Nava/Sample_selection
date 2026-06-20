#!/bin/bash
# ============================================================
# LIGHTNING AI SETUP SCRIPT
# Run this on your Lightning AI Studio instance
# ============================================================

set -e

echo "=========================================="
echo "  LIGHTNING AI - SAMPLE SELECTION SETUP"
echo "=========================================="

# Step 1: Clone Sample_selection repo
echo ""
echo "[Step 1] Cloning Sample_selection repo..."
if [ ! -d "Sample_selection" ]; then
    git clone https://github.com/Avantik-Nava/Sample_selection.git
else
    echo "  Sample_selection already exists, pulling latest..."
    cd Sample_selection && git pull && cd ..
fi

# Step 2: Clone YOLOX base repo (needed for yolox module)
echo ""
echo "[Step 2] Setting up YOLOX..."
if [ ! -d "YOLOX" ]; then
    git clone https://github.com/Megvii-BaseDetection/YOLOX.git
    cd YOLOX
    pip install -e .
    cd ..
else
    echo "  YOLOX already exists"
fi

# Step 3: Install dependencies
echo ""
echo "[Step 3] Installing dependencies..."
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
pip install opencv-python-headless loguru tqdm matplotlib scikit-learn pandas pyyaml

# Step 4: Create directory structure
echo ""
echo "[Step 4] Creating directory structure..."
mkdir -p YOLOX/datasets/VOCdevkit/VOC2012/Annotations
mkdir -p YOLOX/datasets/VOCdevkit/VOC2012/JPEGImages
mkdir -p YOLOX/datasets/VOCdevkit/VOC2012/ImageSets/Main
mkdir -p YOLOX/saved_embeddings
mkdir -p YOLOX/weights
mkdir -p YOLOX/exps/example/yolox_voc
mkdir -p YOLOX/sample_selection_results

# Step 5: Copy files from Sample_selection to YOLOX
echo ""
echo "[Step 5] Linking Sample_selection into YOLOX..."
if [ ! -d "YOLOX/Sample_selection" ]; then
    ln -s ../Sample_selection YOLOX/Sample_selection
fi

# Step 6: Copy experiment config
echo ""
echo "[Step 6] Copying experiment config..."
cp Sample_selection/configs/yolox_voc_s.py YOLOX/exps/example/yolox_voc/yolox_voc_s.py 2>/dev/null || echo "  Config already exists or will be created"

echo ""
echo "=========================================="
echo "  SETUP COMPLETE!"
echo "=========================================="
echo ""
echo "NOW YOU NEED TO UPLOAD THESE FILES:"
echo "  1. Dataset: VOC2012 JPEGImages + Annotations + ImageSets"
echo "     Upload to: YOLOX/datasets/VOCdevkit/VOC2012/"
echo ""
echo "  2. Model weights: best_ckpt.pth"
echo "     Upload to: YOLOX/weights/"
echo ""
echo "  3. Embeddings: embeddings.npy"
echo "     Upload to: YOLOX/saved_embeddings/"
echo ""
echo "  4. Sample selection results:"
echo "     - all_image_scores.csv"
echo "     - image_classes_multilabel.csv"
echo "     - image_classes.csv"
echo "     Upload to: YOLOX/sample_selection_results/"
echo ""
echo "=========================================="
echo "  HOW TO UPLOAD FILES TO LIGHTNING AI:"
echo "=========================================="
echo ""
echo "Option A: Lightning CLI (from your LOCAL machine):"
echo "  lightning run app --name=my-studio --cloud"
echo "  lightning cp <local_file> lightning://my-studio:<remote_path>"
echo ""
echo "Option B: From Lightning AI Studio terminal:"
echo "  Use wget/curl to download from a cloud storage"
echo ""
echo "Option C: Drag & drop in Lightning AI Studio UI"
echo "  Open Studio -> Files panel -> Upload"
echo ""
echo "=========================================="
echo "  AFTER UPLOADING, RUN:"
echo "=========================================="
echo ""
echo "  cd YOLOX"
echo "  python -m Sample_selection.main --target 3000 --mode proportional --voting hybrid"
echo "  python Sample_selection/compare_mAP.py"
echo ""
