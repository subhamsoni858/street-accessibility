#!/bin/bash
# ============================================================
# Street Accessibility Pipeline — Full Setup & Run
# ============================================================
# Usage: bash run_pipeline.sh
# ============================================================

set -e  # Exit on error

PROJECT_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$PROJECT_DIR"

echo "============================================================"
echo "🚀 Street Accessibility Pipeline"
echo "   Project: $PROJECT_DIR"
echo "============================================================"

# ── Step 1: Install dependencies ──────────────────────────────
echo ""
echo "📦 Step 1: Installing dependencies..."
pip3 install -r requirements.txt 2>&1 | tail -5
echo "   ✅ Dependencies installed"

# ── Step 2: Create directories ────────────────────────────────
echo ""
echo "📂 Step 2: Ensuring directory structure..."
mkdir -p data/mapillary/images
mkdir -p data/mapillary/annotations
mkdir -p models
echo "   ✅ Directories ready"

# ── Step 3: Generate labels for existing images ───────────────
echo ""
echo "🔬 Step 3: Generating labels for your existing 15 images..."
echo "   (This uses DeepLabV3 segmentation - may take a few minutes)"
python3 scripts/generate_labels.py \
    --input data/images/ \
    --output-dir data/mapillary/annotations/ \
    --output-csv data/labels_auto.csv

# ── Step 4: Download Mapillary images ─────────────────────────
echo ""
echo "🌍 Step 4: Downloading images from Mapillary API..."
echo "   (Downloading from 12 cities worldwide)"
python3 scripts/download_mapillary.py --per-location 25

# ── Step 5: Generate labels for new Mapillary images ──────────
echo ""
echo "🔬 Step 5: Generating labels for downloaded Mapillary images..."
python3 scripts/generate_labels.py

# ── Step 6: Train the model ───────────────────────────────────
echo ""
echo "🏋️ Step 6: Training the accessibility scoring model..."
python3 scripts/train_model.py \
    --csv data/labels_auto.csv \
    --images data/mapillary/images/ data/images/ \
    --epochs 20 \
    --unfreeze-layers 1

echo ""
echo "============================================================"
echo "🎉 Pipeline complete!"
echo "   Models saved to: models/"
echo "   Labels saved to: data/mapillary/annotations/"
echo "   Training plots:  models/training_history.png"
echo "============================================================"
