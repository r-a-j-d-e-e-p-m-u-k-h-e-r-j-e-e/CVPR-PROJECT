"""Core modules for the CVPR matting demo."""

from .matting_model import MattingModel, MattingModelConfig, MODNetMattingModel, RVMMattingModel
from .stabilizer import DEFAULT_OCCLUSION_THRESHOLD, TemporalStabilizer
from .metrics import (
    MetricResult,
    MetricsAccumulator,
    flow_compensated_temporal_error,
    foreground_connectivity_error,
    hairline_edge_mask,
    hairline_edge_stability,
    high_frequency_trimap_error,
    mean_iou,
    mse,
    sum_absolute_difference,
)
from .dataset import MattingDataset, MattingSample, load_image_pair_paths
from .video_dataset import VideoMattingDataset, VideoSequence, VideoTriplet
from .utils import detect_gpu_availability
from .edge_utils import compute_edge_consistency_gate, render_edge_gate_overlay, write_edge_gate_animation
from .manifest import EdgeArtifactManifest, EdgeArtifactRecord

# Depth-aware 3D matting components (optional)
try:
    from .depth_stabilizer import DepthStabilizer, MiDaSDepthEstimator
    _DEPTH_AVAILABLE = True
except ImportError:
    _DEPTH_AVAILABLE = False

# Multi-scale fusion (always available, no dependencies)
try:
    from .multiscale_fusion import MultiScaleFusion
    _MULTISCALE_AVAILABLE = True
except ImportError:
    _MULTISCALE_AVAILABLE = False

__all__ = [
    "MattingModel",
    "MattingModelConfig",
    "MODNetMattingModel",
    "RVMMattingModel",
    "TemporalStabilizer",
    "DEFAULT_OCCLUSION_THRESHOLD",
    "MetricResult",
    "MetricsAccumulator",
    "flow_compensated_temporal_error",
    "foreground_connectivity_error",
    "hairline_edge_mask",
    "hairline_edge_stability",
    "high_frequency_trimap_error",
    "mean_iou",
    "mse",
    "sum_absolute_difference",
    "compute_edge_consistency_gate",
    "render_edge_gate_overlay",
    "write_edge_gate_animation",
    "EdgeArtifactManifest",
    "EdgeArtifactRecord",
    "MattingDataset",
    "MattingSample",
    "load_image_pair_paths",
    "VideoMattingDataset",
    "VideoSequence",
    "VideoTriplet",
    "detect_gpu_availability",
]

if _DEPTH_AVAILABLE:
    __all__.extend(["DepthStabilizer", "MiDaSDepthEstimator"])

if _MULTISCALE_AVAILABLE:
    __all__.extend(["MultiScaleFusion"])
