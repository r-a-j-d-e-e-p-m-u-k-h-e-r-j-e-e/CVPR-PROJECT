#!/bin/bash
# Download VideoMatting108 dataset for EC-TSS benchmarking
# Dataset: https://github.com/yunkezhang/TCVOM
# Size: ~192GB

set -e

DATASET_ROOT="${1:-/home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108}"

echo "=== VideoMatting108 Dataset Downloader ==="
echo "Target directory: $DATASET_ROOT"
echo ""
echo "Dataset info:"
echo "  - 108 videos (80 train + 28 validation)"
echo "  - 1080p resolution with ground-truth alpha mattes"
echo "  - Size: ~192GB total"
echo ""

mkdir -p "$DATASET_ROOT"

# Check if user has access credentials
echo "=== DOWNLOAD INSTRUCTIONS ==="
echo ""
echo "The VideoMatting108 dataset is hosted on BaiduYun cloud storage."
echo "Manual steps required:"
echo ""
echo "1. Visit: https://github.com/yunkezhang/TCVOM"
echo "2. Look for the download link (BaiduYun with code: v108)"
echo "3. Download all parts (192GB split into 1GB chunks)"
echo "4. Extract to: $DATASET_ROOT"
echo ""
echo "Expected structure after extraction:"
echo "  $DATASET_ROOT/"
echo "    ├── train/"
echo "    │   ├── clip_001/FG/"
echo "    │   └── clip_001/BG/"
echo "    └── val/"
echo "        ├── clip_082/FG/"
echo "        └── clip_082/BG/"
echo ""
echo "Alternative: Use a smaller public dataset for faster testing:"
echo "  - RVM's validation set"
echo "  - Deep Image Matting"
echo "  - PhotoMatte85"
echo ""

# Try to fetch the download page
echo "=== Fetching TCVOM repository info ==="
wget -q -O /tmp/tcvom_readme.html https://raw.githubusercontent.com/yunkezhang/TCVOM/master/README.md || true

if [ -f /tmp/tcvom_readme.html ]; then
    echo "README content:"
    cat /tmp/tcvom_readme.html | grep -A 5 -i "dataset\|download" || echo "No download info found in README"
fi

echo ""
echo "=== Next Steps ==="
echo "For automated benchmarking, consider using PhotoMatte85 or RVM datasets"
echo "which have direct download links."
