# EC-TSS CVPR Repository - Comprehensive Codebase Overview

## 1. PROJECT SUMMARY: Edge-Consistent Temporal Stabilization (EC-TSS)

**What is EC-TSS?**
EC-TSS is a training-free, plug-and-play temporal stabilizer for portrait matting that suppresses flicker/temporal artifacts without sacrificing hair detail or inference latency. It's a CVPR submission that combines:

- Histogram-matched exposure normalization
- Forward-backward optical flow consistency
- Motion-boundary gating
- Uncertainty-weighted fusion
- Guided edge-aware refinement

**Key Innovation:** Unlike learning-based approaches, EC-TSS operates purely through signal processing on pre-computed alpha mattes, making it compatible with any matting backbone (MODNet, RVM, etc.).

---

## 2. REPOSITORY STRUCTURE

```
/home/user/cvpr/
├── README.md                          # Main project documentation
├── environment.yml                    # Conda environment definition
├── repro.sh                          # End-to-end reproduction script
├── models/                           # Directory for ONNX model weights (empty initially)
│   └── .gitkeep
├── results/                          # Output directory for CSVs and metrics
│   └── README.md                     # Reproduction command reference
└── scripts/ & src/                   # Entry points and core libraries
```

---

## 3. CORE SOURCE MODULES (`/home/user/cvpr/src/`)

### 3.1 `stabilizer.py` (19,197 bytes) - MAIN STABILIZATION ENGINE

**Key Components:**

**a) TemporalStabilizer Class**
- Main API: `stabilize(frame_bgr, matte)` → stabilized_matte
- State management via `TemporalStabilizerState` dataclass
- Reset method for sequence boundaries

**b) Configurable Parameters (All with Toggle Flags):**

| Parameter | Default | Purpose | Toggle Flag |
|-----------|---------|---------|------------|
| `exposure_hist_clip` | 2.0 | Histogram matching intensity | `enable_histogram` (`--disable-histogram`) |
| `enable_face_prior` | True | Use Haar-cascade mask to guide exposure matching | `enable_face_prior` (`--disable-face-prior`) |
| `exposure_smoothing` | 0.6 | Temporal smoothing for exposure | - |
| `fusion_alpha` | 0.7 | Weight for adaptive fusion | - |
| `flow_scale` | 0.5 | Farnebäck pyramid scale | - |
| `flow_levels` | 3 | Flow pyramid levels | - |
| `flow_winsize` | 15 | Flow window size | - |
| `flow_iterations` | 3 | Flow refinement iterations | - |
| `flow_poly_n`, `flow_poly_sigma` | 5, 1.2 | Polynomial approximation | - |
| `confidence_sigma` | 10-15 | Gaussian confidence curve | - |
| `confidence_floor` | 0.05 | Minimum confidence weight | - |
| `uncertainty_window` | 9 | Local variance window | - |
| `ema_strength` | 0.85 | Exponential moving average strength | - |
| `clamp_percentile` | 0.995 | Change magnitude threshold | - |
| `clamp_max_change` | 0.2 | Max allowed matte change | - |
| `occlusion_threshold` | 1.5 | Forward-backward flow consistency | `enable_occlusion` |
| `motion_gate_strength` | 0.75 | Motion edge gating intensity | `enable_motion_gating` |
| `edge_gate_strength` | 0.6 | Edge-consistency gate strength | `enable_edge_gating` |
| `enable_uncertainty` | True | Photometric+variance uncertainty | `enable_uncertainty` |
| `enable_guided_refinement` | True | Edge-aware bilateral smoothing | `enable_guided_refinement` |
| `enable_clamping` | True | Restrict changes in low-motion | `enable_clamping` |

**c) Pipeline Stages:**

1. **Exposure Normalization**
   - `normalize_exposure()`: Histogram matching + CLAHE guided by the optional face prior
   - Face mask focuses statistics on consistent skin tones; gracefully falls back to global histograms
   - Gain is clipped and blended to prevent extreme corrections

2. **Optical Flow Computation**
   - `compute_flow_fb()`: Forward & backward Farnebäck
   - `compute_flow()`: Single direction (alternative)
   - Returns dense 2-channel (u, v) flow fields

3. **Occlusion & Motion Gating**
   - `occlusion_mask()`: Forward-backward consistency
   - `motion_edge_mask()`: Canny edges + optical flow gradients
   - Identifies regions with high uncertainty

4. **Edge-Consistency Gating**
   - `compute_edge_consistency_gate()`: Laplacian disagreement + image edges
   - Damps confidence on unstable hairlines, boosts uncertainty there
   - Feeds the clamping stage to avoid freezing new high-frequency detail

5. **Confidence Estimation**
   - `compute_confidence()`: Gaussian-weighted photometric consistency
   - Combines warping error + occlusion + motion gating
   - Outputs per-pixel confidence [0, 1]

6. **Uncertainty Mapping**
   - `uncertainty_map()`: Local variance + photometric difference
   - Identifies regions with conflicting predictions

7. **Adaptive Fusion**
   - `adaptive_fusion()`: Confidence-weighted blend of current & warped matte
   - Balances temporal coherence vs. responsiveness

8. **Guided Refinement**
   - `guided_refinement()`: Joint bilateral filtering or guided filter
   - Uses frame luminance as edge guide
   - Preserves hair boundaries

9. **Change Clamping**
   - `clamp_changes()`: Restricts changes in low-motion regions
   - Prevents erratic flicker in stable areas

**State Variables:**
- `prev_frame`, `prev_gray`, `prev_matte`: Previous frame data
- `ema_matte`: Exponential moving average matte
- `last_flow_forward`, `last_occlusion`, `last_motion_gating`, `last_edge_gate`: Cached for diagnostics

---

### 3.2 `matting_model.py` (9,989 bytes) - ONNX MODEL INTERFACE

**Class Hierarchy:**

```
MattingModel (base)
├── MODNetMattingModel
└── RVMMattingModel
```

**Key Classes:**

**MattingModelConfig:**
- `model_path`: Path to ONNX file
- `input_size`: Optional (H, W) resize target
- `providers`: ONNX Runtime execution backends (CPU, CUDA, etc.)
- `downsample_ratio`: For RVM temporal state resolution

**MattingModel (Abstract):**
- Loads ONNX via `onnxruntime.InferenceSession`
- `preprocess()`: Resize → BGR2RGB → normalize → NCHW format
- `predict()`: Run inference, return alpha ∈ [0, 1]
- `postprocess()`: Resize back to original resolution

**MODNetMattingModel:**
- Subclass with MODNet-specific preprocessing
- Normalization: `(x - 0.5) / 0.5` (mean/std = 0.5)

**RVMMattingModel:**
- Handles temporal state (r1i, r2i, r3i, r4i inputs; r1o, r2o outputs)
- Lazy initialization of state
- Supports `downsample_ratio` parameter for internal resolution

**Factory:**
- `create_matting_model(name, config)`: "modnet" | "rvm"

---

### 3.3 `metrics.py` (12,771 bytes) - EVALUATION METRICS

**Spatial Metrics (per-frame):**

| Metric | Full Name | Definition |
|--------|-----------|-----------|
| **SAD** | Sum Absolute Difference | Σ\|pred - target\| over unknown trimap |
| **Conn** | Foreground Connectivity Error | L2 distance between connectivity maps |
| **HF_Trimap** | High-Frequency Trimap Error | Mean gradient difference in unknown region |
| **MSE** | Mean Squared Error | Mean((pred - target)²) |
| **mIoU** | Mean Intersection over Union | IoU at α > 0.5 threshold |

**Temporal Metrics (sequence-level):**

| Metric | Full Name | Definition |
|--------|-----------|-----------|
| **FCD** | Flow-Compensated Delta | MAE of flow-warped previous vs. current with occlusion/motion gating |
| **HFTE** | High-Frequency Temporal Energy | Mean Laplacian energy of the gated residual |
| **HES** | Hairline Edge Stability | Temporal std-dev on fine edges (Canny + detail mask) |
| **FCD_CI95** | 95% Confidence Interval | 1.96 × SE for FCD |

**Key Functions:**

- `sum_absolute_difference()`: Total error
- `foreground_connectivity_error()`: Topology-aware error
- `high_frequency_trimap_error()`: Edge quality (Laplacian-based)
- `mean_iou()`: Binary segmentation IoU
- `mse()`: Pixel-wise variance
- `flow_compensated_temporal_error()`: Temporal flicker metric
- `hairline_edge_mask()`: Detects fine structures (Canny + detail)
- `hairline_edge_stability()`: Per-frame std-dev on edges

**MetricsAccumulator Class:**
- Accumulates per-frame metrics across dataset
- Aggregates per-sequence temporal metrics
- `update()`: Add spatial metrics
- `update_temporal()`: Add FCD/HFTE/HES plus gate/tether traces for each frame pair
- `finalize_sequence()`: Compute per-sequence summary
- `compute()`: Return dataset-wide means

---

### 3.4 `dataset.py` (3,350 bytes) - IMAGE DATASET LOADER

**Classes:**

- **MattingSample**: Dataclass holding (image_path, alpha_path, image, alpha)
- **MattingDataset**: In-memory dataset with lazy-loading
  - `from_root()`: Build from root directory
  - `__iter__()`, `__getitem__()`: Access samples

**Structure Expected:**
```
<dataset_root>/
├── images/    # RGB frames (.png/.jpg/.jpeg)
└── alpha/     # Alpha mattes (.png) - must match filenames
```

**Utility Functions:**
- `load_image()`: Read BGR image
- `load_alpha()`: Read grayscale alpha or extract from multi-channel
- `load_image_pair_paths()`: Match image/alpha pairs by filename

---

### 3.5 `video_dataset.py` (4,284 bytes) - VIDEO SEQUENCE LOADER

**Classes:**

- **VideoTriplet**: Container for (t-1, t, t+1) frame samples
- **VideoSequence**: Single video with ordered frame pairs
  - `iter_frames()`: Iterate ordered samples
  - `iter_triplets()`: (prev, curr, next) tuples for temporal ops
  - `compute_flows()`: Pre-compute & cache Farnebäck optical flows

- **VideoMattingDataset**: Collection of sequences
  - `from_root()`: Build from directory of per-sequence subdirs
  - Structure: `<root>/seq_name/{images, alpha}/`
  - Recursively discovers sequences

---

### 3.6 `sequence_filter.py` (1,1xx bytes) - CLI SEQUENCE FILTERING

- `load_sequence_patterns()`: Merge repeated `--sequence` flags and optional
  newline-delimited files into a single list of glob patterns.
- `filter_items_by_sequence()`: Apply those patterns to any iterable (e.g.,
  `VideoMattingDataset.sequences`) using a `key` function such as
  `lambda seq: seq.name`, returning both the filtered list and any unmatched
  patterns so scripts can warn the user.

This helper is shared by `scripts/evaluate_video.py`,
`scripts/evaluate_depth_matting.py`, and `scripts/ablate.py`, guaranteeing that
subset runs use identical glob semantics and warning behavior across all
evaluation entry points.

---

## 4. ENTRY POINT SCRIPTS (`/home/user/cvpr/scripts/`)

### 4.1 `evaluate.py` - Still Image Evaluation

**Usage:**
```bash
python scripts/evaluate.py /path/to/dataset models/modnet.onnx \
  --backend modnet --use-stabilizer --output outputs
```

**Arguments:**
- `dataset`: Path to image dataset
- `model`: ONNX model path
- `--backend`: "modnet" | "rvm"
- `--use-stabilizer`: Enable EC-TSS
- `--output`: Directory to save predicted alphas
- `--input-width/height`: Optional resize
- `--downsample-ratio`: RVM parameter (default 0.25)

**Output:** Prints SAD, Conn, HF_Trimap, MSE, mIoU to stdout; optionally saves PNGs

---

### 4.2 `evaluate_video.py` - Temporal Video Evaluation

**Usage:**
```bash
python scripts/evaluate_video.py /path/to/cvpr-matte-video models/modnet.onnx \
  --backend modnet --use-stabilizer --results-csv results/video_metrics.csv
```

**Arguments:** Same as evaluate.py, plus:
- `--results-csv`: Append per-sequence metrics to CSV
- `--temporal-log-dir`: Dump per-frame `frame/FCD/HFTE/FCDHair/HFTEHair/GateMean/GateHairMean/EdgeTetherMean/EdgeTetherAbs` traces (`sequence/temporal_metrics.csv`)
- `--sequence` / `--sequence-list`: Glob-aware clip filters (repeatable flag or newline file)

**Output:**
- Prints spatial metrics + FCD, HFTE, HES, FCD_CI95
- Optionally saves sequence outputs to `--output`
- Appends rows to CSV with sequence-level aggregates

**Key Feature:** Computes optical flow on-the-fly if stabilizer disabled; reuses flow from stabilizer otherwise

---

### 4.3 `ablate.py` - Component Ablation Runner

**Usage:**
```bash
python scripts/ablate.py /path/to/cvpr-matte-video models/modnet.onnx \
  --backend modnet --results-csv results/ablations.csv
```

**Predefined Ablations:**
```python
ABLATIONS = {
    "baseline": {},              # No stabilizer
    "full": {},                  # All components enabled
    "no_histogram": {"enable_histogram": False},
    "no_face_prior": {"enable_face_prior": False},
    "no_occlusion": {"enable_occlusion": False},
    "no_motion": {"enable_motion_gating": False},
    "no_uncertainty": {"enable_uncertainty": False},
    "no_guided": {"enable_guided_refinement": False},
    "no_clamp": {"enable_clamping": False},
}
```

**Flags of note:**
- `--temporal-log-dir`: Saves per-frame `frame/FCD/HFTE` traces per config+sequence
- `--summary-csv`: Emits `config/metric/value/delta_vs_baseline` rows (baseline via `--baseline-config`, subset via `--summary-metrics`)
- `--sequence` / `--sequence-list`: Limit sweep to a subset of sequences (glob-aware)

**Output:** CSV with per-ablation metrics across all sequences plus optional summary table

---

### 4.4 `run_webcam_demo.py` - Real-Time Webcam Demo

**Usage:**
```bash
python scripts/run_webcam_demo.py models/modnet.onnx --backend modnet
```

**Arguments:**
- `--no-stabilizer`: Disable temporal stabilization
- `--width/height`: Frame size (default 640×480)
- `--downsample-ratio`: RVM parameter
- `--providers`: ONNX Runtime providers

**Output:** Live window with:
- Left: Original frame
- Middle: Matted composite (foreground + white background)
- Right: Heatmap of alpha confidence

**Controls:** Press 'q' to exit

---

### 4.5 `generate_synthetic_suite.py` - Jitter/Exposure Test Generator

**Usage:**
```bash
python scripts/generate_synthetic_suite.py datasets/stills synthetic_benchmark \
  --frames 24 --max-jitter 12 --exposure-range 2.0
```

**Arguments:**
- `dataset`: Input still-image dataset
- `output`: Output directory for clips
- `--frames`: Frames per clip (default 16)
- `--max-jitter`: Max pixel displacement (default 15)
- `--exposure-range`: Exposure swing in EV (default 1.5)
- `--seed`: Random seed (default 7)

**Output:**
- Per-clip directories: `synthetic_XXXX/{images, alpha}`
- Metadata JSON with jitter/exposure per frame
- Enables stress-testing stabilizer robustness

---

### 4.6 `user_study_packager.py` - MOS Study Randomization

**Usage:**
```bash
python scripts/user_study_packager.py results/baseline_clips results/ectss_clips \
  user_study --seed 123
```

**Arguments:**
- `method_a`: Baseline method directory
- `method_b`: EC-TSS method directory
- `output`: Output study directory
- `--seed`: Random seed for shuffling

**Output:**
- `clip_XXX/`: Randomized A/B pairs (option1.mp4, option2.mp4)
- `pairs.csv`: Ground-truth mapping (which is A, which is B)

---

### 4.7 `download_models.sh` - ONNX Weight Fetcher

**Usage:**
```bash
./scripts/download_models.sh [target_dir]
```

**Downloads:**
- MODNet: `https://github.com/Xuebinqin/MODNet/.../modnet_photographic_portrait_matting.onnx`
- RVM: `https://github.com/PeterL1n/RobustVideoMatting/.../rvm_mobilenetv3_fp32.onnx`

**Destination:** `models/` (or specified dir)

---

## 5. CONFIGURATION & ENTRY POINTS

### 5.1 `environment.yml` - Dependencies

**Core:**
```yaml
name: cvpr-matting
python: 3.10
numpy: 1.26.4
opencv: 4.8.1.78 (opencv-contrib-python)
```

**Key Libraries:**
- `onnxruntime==1.16.3`: Model inference
- `pillow==10.3.0`: Image I/O
- `tqdm==4.66.1`: Progress bars
- `matplotlib==3.8.2`: Visualization
- `scikit-image==0.21.0`: Image processing
- `pandas==2.1.4`: Data manipulation

**Setup:**
```bash
conda env create -f environment.yml
conda activate cvpr-matting
./scripts/download_models.sh
```

---

### 5.2 `repro.sh` - Reproduction Script

**Chains two main experiments:**
```bash
./repro.sh /path/to/cvpr-matte-video models/modnet.onnx results
```

**Steps:**
1. Run `evaluate_video.py` with stabilizer enabled → `results/video_metrics.csv`
2. Run `ablate.py` → `results/ablations.csv`

---

### 5.3 `results/README.md` - Command Reference

**Reproduction commands for all paper tables/figures:**
1. Temporal benchmark metrics
2. Component ablations
3. Synthetic robustness sweeps
4. User study packaging

---

## 6. EXISTING STABILIZATION PIPELINE

### Overall Flow

```
Input Frame (BGR) + Raw Matte (normalized to [0,1])
            ↓
    [Initialize State?] ─→ Yes ─→ Guided Refinement → Return
            ↓ No
    Normalize Exposure (histogram + CLAHE)
            ↓
    Compute F/B Optical Flow (Farnebäck)
            ↓
    Warp Previous Matte Using Flow
            ↓
    Compute Masks:
      - Occlusion (F/B consistency)
      - Motion Edge (Canny + flow gradients)
            ↓
    Compute Confidence (photometric + occlusion + motion)
            ↓
    Compute Uncertainty (local variance + photometric)
            ↓
    Adaptive Fusion (confidence-weighted blend)
            ↓
    EMA Temporal Smoothing (high confidence regions)
            ↓
    Guided Refinement (bilateral on matte)
            ↓
    Change Clamping (restrict in low-motion)
            ↓
    Update State (prev_frame, prev_matte, etc.)
            ↓
    Return Stabilized Matte ∈ [0, 1]
```

### Key Characteristics

1. **Training-Free:** Pure signal processing, no learned parameters
2. **Plug-and-Play:** Works with any matting model (MODNet, RVM, etc.)
3. **Stateful:** Maintains temporal context across frames
4. **Ablatable:** Each component can be independently toggled
5. **Flow-Based:** Uses optical flow for motion compensation
6. **Edge-Aware:** Preserves fine details (hair) through guided filtering

---

## 7. TEST/DEMO SCRIPTS

| Script | Purpose | Input | Output |
|--------|---------|-------|--------|
| `evaluate.py` | Spatial metrics on stills | Image dataset | CSV + PNGs |
| `evaluate_video.py` | Temporal metrics on sequences | Video dataset | CSV (FCD/HFTE/HES) |
| `ablate.py` | Component comparison | Video dataset | Ablation CSV |
| `run_webcam_demo.py` | Live demo | Webcam | Live window |
| `generate_synthetic_suite.py` | Robustness testing | Still images | Jitter/exposure clips |
| `user_study_packager.py` | MOS study prep | Method A & B dirs | Randomized pairs |
| `download_models.sh` | Fetch weights | (HTTP) | ONNX files |

---

## 8. DOCUMENTATION STRUCTURE

- **`README.md`** (Main): Project overview, installation, dataset prep, evaluation commands, library usage
- **`results/README.md`** (Experiments): Reproduction commands for all tables/figures
- **`environment.yml`**: Dependency specifications
- **`repro.sh`**: Automated end-to-end pipeline

---

## 9. KEY CONSTANTS & DEFAULTS

**In `stabilizer.py`:**
```python
DEFAULT_OCCLUSION_THRESHOLD = 1.5  # F/B flow consistency threshold
```

**In `evaluate_video.py` / `ablate.py`:**
```python
Flow Parameters (hardcoded in utility functions):
  pyr_scale=0.5, levels=3, winsize=15, iterations=3,
  poly_n=5, poly_sigma=1.2
```

---

## 10. COMMON WORKFLOWS

### Quick Start
```bash
# Install
conda env create -f environment.yml
conda activate cvpr-matting

# Download models
./scripts/download_models.sh

# Run webcam demo
python scripts/run_webcam_demo.py models/modnet.onnx
```

### Evaluate Full Dataset
```bash
# Videos with temporal metrics
python scripts/evaluate_video.py /path/to/cvpr-matte-video \
  models/modnet.onnx --backend modnet --use-stabilizer \
  --results-csv results/metrics.csv

# Still images (spatial only)
python scripts/evaluate.py /path/to/stills models/modnet.onnx \
  --backend modnet --use-stabilizer --output outputs
```

### Ablation Study
```bash
python scripts/ablate.py /path/to/cvpr-matte-video \
  models/modnet.onnx --backend modnet \
  --results-csv results/ablations.csv
```

### Synthetic Robustness Test
```bash
python scripts/generate_synthetic_suite.py datasets/stills \
  synthetic_benchmark --frames 24 --max-jitter 12

python scripts/evaluate_video.py synthetic_benchmark \
  models/modnet.onnx --backend modnet --use-stabilizer \
  --results-csv results/synthetic_metrics.csv
```

---

## 11. PROJECT STATISTICS

| Component | LOC | Purpose |
|-----------|-----|---------|
| `stabilizer.py` | ~425 (with duplicates) | Core EC-TSS algorithm |
| `matting_model.py` | ~250 | ONNX inference wrapper |
| `metrics.py` | ~360 | Evaluation metrics |
| `dataset.py` | ~110 | Image/alpha loader |
| `video_dataset.py` | ~136 | Video sequence loader |
| `evaluate.py` | ~83 | Still image eval script |
| `evaluate_video.py` | ~192 | Video eval script |
| `ablate.py` | ~80+ | Ablation runner |
| **Total** | **~1600** | Complete system |

---

## 12. TESTING & VALIDATION

**No unit tests directory present** - validation through:
1. **Quantitative Evaluation:** metrics.py with spatial + temporal metrics
2. **Ablation Study:** ablate.py isolates component contributions
3. **Visual Inspection:** webcam demo for real-time feedback
4. **Synthetic Benchmarks:** generate_synthetic_suite.py for controlled tests
5. **User Studies:** user_study_packager.py for MOS evaluation

---

## 13. KNOWN ISSUES & DESIGN NOTES

**In stabilizer.py (Lines ~400-450):**
- Duplicated code sections (multiple `compute_flow_fb()`, `warp()`, `adaptive_fusion()` definitions)
- Suggests incomplete refactoring or merge conflicts
- Both versions should be reconciled for production

**In matting_model.py:**
- Duplicate `predict()` method in RVMMattingModel (~lines 201-231)
- State management could be clearer

**In evaluate.py, evaluate_video.py:**
- Config creation duplicated/inconsistent across scripts
- Some parameters hardcoded in utilities

---

This comprehensive overview provides all necessary context for understanding, maintaining, and extending the EC-TSS codebase!
