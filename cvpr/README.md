# Edge-Consistent Temporal Stabilization (EC-TSS)

*A training-free, plug-and-play temporal stabilizer for portrait matting that suppresses
flicker without sacrificing hair detail or latency.*

This repository contains the complete codebase accompanying the EC-TSS CVPR
submission. It provides ONNX Runtime matting back ends, the edge-consistent
temporal stabilizer, new flow-aware metrics, a video benchmark loader, and
automation scripts for experiments and user studies.

## Contributions

* **Occlusion-aware EC-TSS stabilizer** combining face-prior-guided
  histogram-matched exposure normalization, forward–backward flow consistency,
  motion-boundary gating, uncertainty-weighted fusion, an edge-consistent
  exposure tether, and guided refinement.
* **3D Depth-Aware Matting Extension** integrating Neural Video Depth Stabilizer
  (NVDS, ICCV 2023) for handling 3D objects with depth estimation and temporal
  depth stabilization, improving foreground/background separation in complex scenes.
* **Temporal quality metrics** &mdash; Flow-Compensated Delta (FCD), its new
  hairline-weighted companion (FCD_Hair), High-Frequency Temporal Energy (HFTE)
  + HFTE_Hair, Hairline Edge Stability (HES), and classic spatial metrics, plus
  Depth Consistency metrics for 3D evaluation.
* **CVPR-Matte-Video benchmark tooling** for loading real and synthetic
  sequences, including a generator for exposure/jitter sweeps.
* **Experiment automation**: evaluation on still images and videos, component
  ablations, user-study packaging, and reproducibility scripts.

## Project structure

```
.
├── environment.yml           # Conda environment definition
├── models/                   # Default location for downloaded ONNX weights
├── results/                  # Saved CSVs and reproduction notes
├── scripts/                  # Command-line entry points
│   ├── ablate.py             # Component ablation runner
│   ├── download_models.sh    # Helper for fetching pretrained models
│   ├── evaluate.py           # Image dataset evaluation
│   ├── evaluate_video.py     # Temporal video evaluation with FCD/HFTE/HES
│   ├── generate_synthetic_suite.py  # Synthetic jitter/exposure generator
│   ├── run_webcam_demo.py    # Live webcam demo
│   └── user_study_packager.py# Randomized A/B packaging for MOS studies
├── src/
│   ├── __init__.py
│   ├── dataset.py            # Still-image dataset utilities
│   ├── matting_model.py      # MODNet/RVM ONNX abstractions
│   ├── metrics.py            # Spatial + temporal metrics
│   ├── stabilizer.py         # EC-TSS stabilizer implementation
│   ├── depth_stabilizer.py   # NVDS-based depth estimation and stabilization
│   └── video_dataset.py      # Sequence-aware dataset loader
└── repro.sh                  # End-to-end reproduction script
```

## Installation

1. Create and activate the Conda environment:

   ```bash
   conda env create -f environment.yml
   conda activate cvpr-matting
   ```

2. (Optional) Download pretrained weights for MODNet and RVM:

   ```bash
   ./scripts/download_models.sh  # downloads into ./models
   ```

## Webcam demo

Run the real-time demo with a webcam connected to your machine:

```bash
python scripts/run_webcam_demo.py models/modnet.onnx --backend modnet
```

Press `q` to exit. Disable stabilization with `--no-stabilizer`, adjust RVM's
internal resolution via `--downsample-ratio`, or swap execution providers using
`--providers CUDAExecutionProvider`.

## Dataset preparation

### Still images

Image evaluations expect the classic directory layout:

```
<dataset_root>/
├── images/    # RGB frames (.png/.jpg)
└── alpha/     # Corresponding alpha mattes (.png)
```

Run spatial metrics with:

```bash
python scripts/evaluate.py /path/to/dataset models/modnet.onnx \
  --backend modnet --use-stabilizer --output outputs
```

### Video sequences (CVPR-Matte-Video)

Temporal benchmarks follow a per-sequence structure:

```
<dataset_root>/<sequence_name>/
├── images/
└── alpha/
```

Evaluate EC-TSS on the benchmark and log Flow-Compensated Delta (FCD),
High-Frequency Temporal Energy (HFTE), and Hairline Edge Stability (HES):

```bash
python scripts/evaluate_video.py /path/to/cvpr-matte-video models/modnet.onnx \
  --backend modnet --use-stabilizer --results-csv results/video_metrics.csv
```

The script stores per-sequence CSV summaries and prints dataset means. When the
stabilizer is disabled, Farnebäck flow is computed on-the-fly for metric
consistency.

To capture per-frame Flow-Compensated Delta (FCD) and High-Frequency Temporal
Energy (HFTE) traces for qualitative plots, add `--temporal-log-dir logs/temporal`.
This creates `<logs>/sequence_name/temporal_metrics.csv` with one row per frame
transition containing the FCD/HFTE values, their hairline-weighted counterparts
(`FCDHair`, `HFTEHair`), edge-gate coverage stats (`GateMean`, `GateHairMean`),
and tether corrections (`EdgeTetherMean`, `EdgeTetherAbs`) aligned to the
reported summary numbers.
For quick smoke tests or targeted analyses, restrict the evaluation to specific
clips via repeated `--sequence webcam_*` flags (glob syntax supported) or point
to a newline-delimited allowlist with `--sequence-list sequences.txt`. The
scripts warn about unmatched patterns and exit if nothing is selected, keeping
paper numbers reproducible.

When preparing figure-ready diagnostics of the edge-consistency gate, supply
`--edge-gate-log-dir logs/edge_gate_overlays` (requires `--use-stabilizer`).
Every evaluated sequence gets a folder of PNG overlays where the gate heatmap is
blended over the RGB frames, making it easy to visualize where temporal blending
is being suppressed along hairlines. Add `--edge-gate-gif` to automatically
compress each folder into `edge_gate.gif` (tweak playback with
`--edge-gate-gif-fps`), which is perfect for drop-in supplementary figures. The
depth evaluator (`scripts/evaluate_depth_matting.py`) shares the exact same flags
so RGB/depth experiments emit aligned overlays without an extra pass.
Need a browsable index of every qualitative artifact? Provide
`--edge-manifest-csv logs/edge_manifest.csv` and/or
`--edge-manifest-html logs/edge_manifest.html`. Each processed sequence receives
a manifest row with links to its temporal CSV (if requested), overlay directory,
and GIF so reviewers can jump straight to the relevant evidence instead of
digging through nested folders.

## Synthetic robustness suite

Generate synthetic jitter/exposure sweeps from still images to stress-test
temporal stability:

```bash
python scripts/generate_synthetic_suite.py datasets/stills synthetic_benchmark \
  --frames 24 --max-jitter 12 --exposure-range 2.0
```

Evaluate the synthetic clips with `scripts/evaluate_video.py` as described
above.

## Ablations and user study packaging

Run the component ablation sweep (baseline vs. toggled modules):

```bash
python scripts/ablate.py /path/to/cvpr-matte-video models/modnet.onnx \
  --backend modnet --results-csv results/ablations.csv
```

The preset sweep now includes `baseline`, `full`, and single-module drops for the
histogram block (`no_histogram`), face prior (`no_face_prior`), occlusion gating,
motion gating, uncertainty weighting, guided refinement, and clamping. Use the
usual CLI toggles (e.g., `--disable-face-prior`) if you need to change the
defaults for every configuration in one run.

Include `--temporal-log-dir logs/ablations` to dump per-frame FCD/HFTE traces for
every configuration/sequence pair. Each run creates
`logs/ablations/<config>/<sequence>/temporal_metrics.csv`, mirroring the summary
statistics reported in the ablation CSV while also logging the hairline-only
FCD/HFTE values (`FCDHair`, `HFTEHair`), edge-gate coverage (`GateMean`),
hairline-specific activation (`GateHairMean`), and tether activity
(`EdgeTetherMean`, `EdgeTetherAbs`) that powered those temporal improvements.
Need to scope the sweep to a handful of clips? Provide repeatable
`--sequence` filters (glob-aware) or pass `--sequence-list my_subset.txt`; every
configuration in the sweep will honor the same subset, so FCD/HFTE deltas stay
comparable to the main-table runs.

For qualitative sweeps, pair `--edge-gate-log-dir logs/ablations_edges` with
`--edge-gate-gif` so every `config/sequence` folder contains both the PNG stack
and a compact GIF. This keeps per-config overlays, CSV traces, and GIF snippets
perfectly aligned for paper figures or supplemental videos.
Adding `--edge-manifest-csv logs/ablations_manifest.csv` (optionally with
`--edge-manifest-html logs/ablations_manifest.html`) produces a single table that
maps each `(config, sequence)` pair to its temporal CSV, overlay folder, and GIF,
making side-by-side comparisons trivial when writing the paper.

Need table-ready deltas? Add `--summary-csv tables/ablations_deltas.csv` to emit
`config/metric/value/delta_vs_baseline` rows (baseline defaults to `full`, or
override with `--baseline-config`). Use `--summary-metrics FCD HFTE` to focus on
temporal signals only.

Prepare randomized A/B clips for the mean-opinion-score user study:

```bash
python scripts/user_study_packager.py results/baseline_clips \
  results/ectss_clips user_study --seed 123
```

The generated `pairs.csv` file records the ground-truth ordering for each clip.

## 3D Depth-Aware Matting

This repository extends EC-TSS with 3D object handling capabilities by integrating
the Neural Video Depth Stabilizer (NVDS) from ICCV 2023. This enables the system to
handle complex 3D scenes with occlusions and depth-dependent foreground/background
separation.

### Overview

The depth-aware extension combines:

1. **Single-image depth estimation** using MiDaS (or custom ONNX models)
2. **NVDS-style temporal depth stabilization** with occlusion-aware smoothing
3. **Depth-guided matte refinement** for improved 3D scene understanding

### Installation for Depth Support

For depth estimation support, install PyTorch:

```bash
# Option 1: Use PyTorch hub (automatic MiDaS download)
pip install torch torchvision

# Option 2: Use ONNX models (no PyTorch required)
# Download MiDaS ONNX model and provide via --depth-model flag
```

### Usage

Enable depth-aware matting by passing `--enable-depth` to evaluation scripts:

```bash
# Evaluate with depth-aware 3D matting
python scripts/evaluate_depth_matting.py \
  /path/to/cvpr-matte-video \
  models/modnet.onnx \
  --backend modnet \
  --enable-depth \
  --depth-weight 0.3 \
  --save-depth \
  --results-csv results/depth_matting.csv
```
Pair any depth-aware run with `--sequence` / `--sequence-list` when you only need
selected clips (e.g., hair-in-wind sequences) — the filters share the same glob
semantics as `scripts/evaluate_video.py`, so qualitative follow-ups reuse the
exact subset.

Need the same edge-gate diagnostics while sweeping depth weights? Add
`--edge-gate-log-dir logs/depth_edges --edge-gate-gif` to
`scripts/evaluate_depth_matting.py` and every sequence will dump PNG overlays plus
a compact `edge_gate.gif` alongside the temporal CSVs (FCD/HFTE + gate coverage),
mirroring the video and ablation drivers.
For reviewer-friendly browsing, include
`--edge-manifest-csv logs/depth_manifest.csv` (and optionally
`--edge-manifest-html logs/depth_manifest.html`) so the RGB/depth runs emit a
single index with links to every temporal CSV, overlay stack, and GIF.

Programmatic usage:

```python
from src.stabilizer import TemporalStabilizer

# Create stabilizer with depth enabled
stabilizer = TemporalStabilizer(
    enable_multiscale=True,              # Laplacian fusion (default on)
    multiscale_levels=3,                 # Pyramid depth (tweak via CLI)
    enable_depth=True,                    # Enable 3D depth-aware matting
    depth_model_path=None,                # None = use PyTorch hub, or Path to ONNX
    depth_weight=0.3,                     # Strength of depth-based refinement
    depth_threshold=0.5,                  # Foreground depth threshold
)

# Process video with depth
for frame in video_frames:
    matte = model.predict(frame)
    matte_3d = stabilizer.stabilize(frame, matte)

    # Access stabilized depth map
    depth = stabilizer.state.last_depth  # (H, W) in [0, 1]
```

Multi-scale Laplacian fusion is the default; pass `enable_multiscale=False` (or
use `--disable-multiscale` in the CLI wrappers) to reproduce the legacy
single-scale EMA fusion when running baselines.

### Depth Stabilization Pipeline

The depth-aware pipeline follows these steps:

1. **Depth Estimation**: Single-image depth predictor (MiDaS) estimates per-frame depth
2. **Temporal Stabilization**: NVDS-style smoothing using:
   - Forward-backward flow consistency for occlusion detection
   - Depth gradient weighting (smooth regions get higher temporal weight)
   - Adaptive fusion of current and warped depth maps
3. **Matte Refinement**: Depth-guided foreground/background separation:
   - Closer objects (higher depth) weighted as foreground
   - Depth discontinuities aligned with matte edges
   - Adaptive weighting based on matte uncertainty

### Mathematical Formulation

**Occlusion-Aware Depth Fusion:**

```
D_fused = w * D_warped + (1 - w) * D_current

where w = α * w_occ * w_grad

w_occ = exp(-(||F_forward + W(F_backward)||²) / (2σ²))  # Flow consistency
w_grad = exp(-(||∇D||²) / (2σ_grad²))                    # Depth gradient
```

**Depth-Guided Matte Refinement:**

```
α_refined = α + β * u * (D - τ)

where:
  u = 1 - |2α - 1|        # Matte uncertainty (peak at α=0.5)
  β = depth_weight         # User-controlled strength
  τ = depth_threshold      # Foreground/background separator
  D = normalized depth     # [0,1], higher = closer
```

### Evaluation Metrics

The depth-aware evaluation includes standard matting metrics plus:

* **Depth Consistency (DC)**: Flow-compensated temporal error for depth maps
* **FCD**: Flow-Compensated Delta on alpha mattes
* **HFTE**: High-Frequency Temporal Energy
* **HES**: Hairline Edge Stability
* **SAD, Conn, HF_Trimap, MSE, mIoU**: Standard spatial matting metrics

### References

* **EC-TSS**: Edge-Consistent Temporal Stabilization for Selective Segmentation (this work)
* **NVDS**: Wang et al., "Neural Video Depth Stabilizer," ICCV 2023
* **MiDaS**: Ranftl et al., "Towards Robust Monocular Depth Estimation," TPAMI 2021

## Stabilizer configuration

All EC-TSS hyperparameters are exposed through `src.stabilizer.TemporalStabilizer`.
Key options include:

* `enable_histogram` and `exposure_hist_clip` for the histogram/CLAHE exposure
  normalization strength (quickly toggled via `--disable-histogram` in
  `scripts/evaluate_video.py`, `scripts/evaluate_depth_matting.py`, and
  `scripts/ablate.py`), plus `enable_face_prior` to steer the histogram using a
  lightweight Haar-cascade face prior; pass `--disable-face-prior` to ablate the
  prior while keeping the histogram active.
* `enable_occlusion` alongside the shared
  `src.stabilizer.DEFAULT_OCCLUSION_THRESHOLD` constant that also powers the
  evaluation tooling, ensuring consistent forward/backward gating during
  ablations.
* `enable_motion_gating`, `enable_uncertainty`, `enable_guided_refinement`, and
  `enable_clamping` to toggle each stabilizer stage individually when running
  `scripts/ablate.py`.
* Flow parameters such as `flow_winsize`, `flow_iterations`, and
  `flow_poly_sigma` for experimenting with different optical-flow trade-offs.
* **Multi-scale temporal fusion**: `enable_multiscale` (default: `True`),
  `multiscale_levels`, `multiscale_coarse_alpha`, and `multiscale_fine_alpha`
  control the Laplacian pyramid fusion that yields the paper's flicker
  reduction. The video/image/depth evaluators, ablation runner, webcam demo,
  and comprehensive benchmark expose `--disable-multiscale`,
  `--multiscale-levels`, `--multiscale-coarse-alpha`, and
  `--multiscale-fine-alpha` so you can flip back to the legacy single-scale
  blend or sweep fusion weights directly from the CLI.
* **Depth-aware parameters**: `enable_depth`, `depth_model_path`, `depth_weight`,
  and `depth_threshold` for controlling 3D scene understanding and depth-based
  matte refinement.
* Sequence filters: `--sequence` (repeatable glob) and `--sequence-list` (text
  allowlist) are available across `scripts/evaluate_video.py`,
  `scripts/evaluate_depth_matting.py`, and `scripts/ablate.py` so experiments can
  target curated clip subsets without touching the dataset on disk.

Command-line wrappers surface the most common flags directly (e.g.,
`--disable-histogram`, `--disable-face-prior`, `--enable-depth`); consult each
script's `--help` output for the exhaustive list of exposed toggles.

## Temporal trace visualization

Temporal logs (`--temporal-log-dir`) can be summarized or plotted directly with
`scripts/plot_temporal_metrics.py`. Typical usage:

```bash
python scripts/plot_temporal_metrics.py \
    --log-dirs logs/video_eval logs/ablations/no_face_prior \
    --labels "EC-TSS" "No face prior" \
    --sequence webcam_indoor_01 \
    --output plots/webcam_indoor_01.png
```

Omit `--output` to only print the per-sequence statistics, or pass `--list` to
see which sequences are available inside each log tree. Use `--rolling 5`
for a quick moving-average overlay when preparing paper figures. Add
`--summary-csv tables/temporal_summary.csv` (optionally paired with
`--summary-metrics FCD,HFTE`) to emit aggregated run-level means/medians/CI95,
plus Δ-to-baseline deltas, ready for inclusion in tables without another
spreadsheet step. Use `--baseline-label EC-TSS` (or any label you supplied via
`--labels`) when you need the Δ columns to reference a specific run instead of
the first directory passed to `--log-dirs`.

## Reproduction

The top-level `repro.sh` script chains the main experiments. Invoke it with:

```bash
./repro.sh /path/to/cvpr-matte-video models/modnet.onnx results
```

Additional command lines for each table/figure are collected in
`results/README.md`.

## Tests

The lightweight regression suite exercises the new temporal metrics and CSV
logging paths. From the `cvpr/` directory run:

```bash
python -m unittest tests.test_metrics tests.test_flow_utils
```

or just use the shortcut:

```bash
make test
```

## Library usage

Programmatic access mirrors the CLI tools:

```python
from pathlib import Path
from src.matting_model import MattingModelConfig, create_matting_model
from src.stabilizer import TemporalStabilizer

config = MattingModelConfig(model_path=Path("models/modnet.onnx"))
model = create_matting_model("modnet", config)
stabilizer = TemporalStabilizer()

matte = model.predict(frame_bgr)
matte_stable = stabilizer.stabilize(frame_bgr, matte)
```

Refer to `src/metrics.py` for metric implementations and `src/video_dataset.py`
for sequence iteration helpers.

## License

This project is provided for research and educational purposes.
