# EC-TSS Reproduction Guide

The commands below reproduce the quantitative tables reported in the paper:

1. **Temporal benchmark metrics**
   ```bash
   python scripts/evaluate_video.py /path/to/cvpr-matte-video \
     models/modnet.onnx --backend modnet --use-stabilizer \
     --results-csv results/video_metrics.csv
   ```

2. **Component ablations**
   ```bash
   python scripts/ablate.py /path/to/cvpr-matte-video \
     models/modnet.onnx --backend modnet --results-csv results/ablations.csv
   ```

3. **Synthetic robustness sweep**
   ```bash
   python scripts/generate_synthetic_suite.py datasets/stills \
     synthetic_benchmark --frames 24 --max-jitter 12 --exposure-range 2.0
   python scripts/evaluate_video.py synthetic_benchmark models/modnet.onnx \
     --backend modnet --use-stabilizer --results-csv results/synthetic_metrics.csv
   ```

4. **Depth-aware evaluation (Flow-Compensated Delta + Depth Consistency)**
   ```bash
   python scripts/evaluate_depth_matting.py /path/to/cvpr-matte-video \
     models/modnet.onnx --backend modnet --use-stabilizer \
     --enable-depth --depth-model models/midas.onnx \
     --results-csv results/depth_metrics.csv --save-depth
   ```

5. **User study packaging**
   ```bash
   python scripts/user_study_packager.py results/baseline_clips \
     results/ectss_clips user_study --seed 123
   ```

The resulting CSV files can be imported into the manuscript tables directly.
