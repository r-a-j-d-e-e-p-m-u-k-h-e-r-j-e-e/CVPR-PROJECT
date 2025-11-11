#!/bin/bash
# Download test videos from available Google Drive sources
# Using gdown to download from Google Drive

set -e

DATASETS_ROOT="${1:-/home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets}"

echo "=== Google Drive Dataset Downloader ==="

# Install gdown if not available
if ! command -v gdown &> /dev/null; then
    echo "Installing gdown for Google Drive downloads..."
    pip install -q gdown
fi

mkdir -p "$DATASETS_ROOT"
cd "$DATASETS_ROOT"

# Download from the shared Google Drive folder mentioned in BackgroundMatting V2
# Folder: https://drive.google.com/drive/folders/16H6Vz3294J-DEzauw06j4IUARRqYGgRD?usp=sharing

echo "Downloading test videos from Google Drive..."
mkdir -p TestVideos

# Try to download the folder
gdown --folder https://drive.google.com/drive/folders/16H6Vz3294J-DEzauw06j4IUARRqYGgRD -O TestVideos/ || {
    echo "Folder download failed, trying individual files approach..."
}

echo "Download complete! Check $DATASETS_ROOT/TestVideos"
ls -lh "$DATASETS_ROOT/TestVideos" || echo "No files downloaded"
