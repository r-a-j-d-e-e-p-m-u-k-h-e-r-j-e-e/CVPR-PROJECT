#!/bin/bash
# Download publicly accessible matting datasets for EC-TSS benchmarking
# - PhotoMatte85 (portrait images)
# - BackgroundMatting V2 validation set
# - Possibly RVM test clips if available

set -e

DATASETS_ROOT="${1:-/home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets}"

echo "=== Public Matting Dataset Downloader ==="
echo "Target directory: $DATASETS_ROOT"
echo ""

mkdir -p "$DATASETS_ROOT"
cd "$DATASETS_ROOT"

# ===================================================================
# 1. Download BackgroundMatting V2 datasets (includes PhotoMatte85)
# ===================================================================
echo "=== Downloading BackgroundMatting V2 Datasets ==="
echo "Source: https://grail.cs.washington.edu/projects/background-matting-v2/"
echo ""

# PhotoMatte85 - Test images with ground truth alpha
if [ ! -d "PhotoMatte85" ]; then
    echo "Downloading PhotoMatte85 test set..."
    wget -c https://github.com/PeterL1n/BackgroundMattingV2/releases/download/v1.0.0/PhotoMatte85.zip \
        -O PhotoMatte85.zip
    unzip -q PhotoMatte85.zip
    rm PhotoMatte85.zip
    echo "✓ PhotoMatte85 downloaded"
else
    echo "✓ PhotoMatte85 already exists"
fi

# VideoMatte240K - Training data (large, optional)
# echo "Downloading VideoMatte240K training videos (this is large ~7GB)..."
# if [ ! -d "VideoMatte240K" ]; then
#     wget -c https://github.com/PeterL1n/BackgroundMattingV2/releases/download/v1.0.0/VideoMatte240K_JPEG_SD.zip \
#         -O VideoMatte240K_SD.zip
#     unzip -q VideoMatte240K_SD.zip
#     rm VideoMatte240K_SD.zip
#     echo "✓ VideoMatte240K downloaded"
# fi

# BackgroundVideos_MP4 - Background videos for composition
if [ ! -d "BackgroundVideos_MP4" ]; then
    echo "Downloading background videos..."
    wget -c https://github.com/PeterL1n/BackgroundMattingV2/releases/download/v1.0.0/BackgroundVideos_MP4.zip \
        -O BackgroundVideos_MP4.zip
    unzip -q BackgroundVideos_MP4.zip
    rm BackgroundVideos_MP4.zip
    echo "✓ Background videos downloaded"
else
    echo "✓ Background videos already exist"
fi

# ===================================================================
# 2. Download sample video clips for temporal testing
# ===================================================================
echo ""
echo "=== Setting up sample video sequences ==="

# Create a sample video dataset from existing materials
mkdir -p "SampleVideoSequences"

# Check for existing video files we can use
if [ -f "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/vid.mp4" ]; then
    echo "Using existing test video: vid.mp4"
    cp /home/rajdeepmukherjee/CLAUDE/CVPR-claude/vid.mp4 SampleVideoSequences/
fi

if [ -f "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/vid_test_10s.mp4" ]; then
    echo "Using existing test video: vid_test_10s.mp4"
    cp /home/rajdeepmukherjee/CLAUDE/CVPR-claude/vid_test_10s.mp4 SampleVideoSequences/
fi

echo ""
echo "=== Download Complete! ==="
echo ""
echo "Downloaded datasets:"
ls -lh "$DATASETS_ROOT"
echo ""
echo "Dataset structure:"
echo "  PhotoMatte85/        - 85 portrait images with alpha mattes"
echo "  BackgroundVideos_MP4/ - Background videos for composition"
echo "  SampleVideoSequences/ - Sample test videos"
echo ""
echo "To benchmark EC-TSS, run:"
echo "  python cvpr/scripts/evaluate.py $DATASETS_ROOT/PhotoMatte85 cvpr/models/modnet.onnx --backend modnet"
echo ""
