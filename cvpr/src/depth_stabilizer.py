"""Depth estimation and stabilization module based on Neural Video Depth Stabilizer (NVDS).

This module implements NVDS-inspired temporal depth stabilization for 3D-aware matting.
Reference: Wang et al., "Neural Video Depth Stabilizer," ICCV 2023.

Key components:
1. Single-image depth estimation (MiDaS-based)
2. Occlusion-aware temporal smoothing via forward-backward consistency
3. Cross-frame attention-weighted depth fusion
4. Bidirectional inference and adaptive mixing
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np

try:
    import torch
    import torch.nn.functional as F
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    torch = None  # type: ignore
    F = None  # type: ignore

from .flow_utils import compute_farneback_flow, compute_occlusion_mask, warp_flow_field

Array = np.ndarray


def _normalize_percentile(values: Array, percentile: float = 95.0) -> float:
    """Return a robust scale estimate for normalization."""
    percentile = float(np.clip(percentile, 50.0, 99.9))
    scale = float(np.percentile(values, percentile))
    return max(scale, 1e-6)


def _normalize_depth(depth: Array) -> Array:
    """Normalize depth map to [0, 1] range."""
    depth = depth.astype(np.float32)
    d_min, d_max = depth.min(), depth.max()
    if d_max - d_min < 1e-6:
        return np.zeros_like(depth, dtype=np.float32)
    return (depth - d_min) / (d_max - d_min + 1e-6)


def _warp_depth(depth: Array, flow: Array) -> Array:
    """Warp depth map using optical flow."""
    return warp_flow_field(depth, flow)


def _depth_gradient_weight(depth: Array, sigma: float = 10.0) -> Array:
    """Compute depth gradient-based confidence weight.

    Regions with smooth depth get higher weights for temporal propagation.

    Args:
        depth: Depth map (H, W)
        sigma: Gradient sensitivity parameter

    Returns:
        Gradient-based weight (H, W) in [0, 1]
    """
    grad_x = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    gradient_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)

    # Higher weight for smooth regions
    weight = np.exp(-(gradient_mag ** 2) / (2 * sigma ** 2))
    return weight.astype(np.float32)


def _adaptive_temporal_fusion(
    current_depth: Array,
    warped_depth: Array,
    occlusion_weight: Array,
    gradient_weight: Array,
    alpha: float = 0.7,
) -> Array:
    """Adaptively fuse current and warped depth using occlusion and gradient weights.

    Implements NVDS-style weighted temporal fusion:
    D_fused = w * D_warped + (1 - w) * D_current
    where w = alpha * occlusion_weight * gradient_weight

    Args:
        current_depth: Current frame depth (H, W)
        warped_depth: Warped previous depth (H, W)
        occlusion_weight: Occlusion confidence (H, W)
        gradient_weight: Depth gradient weight (H, W)
        alpha: Base fusion weight

    Returns:
        Fused depth map (H, W)
    """
    combined_weight = alpha * occlusion_weight * gradient_weight
    combined_weight = np.clip(combined_weight, 0.0, 1.0)

    fused = combined_weight * warped_depth + (1.0 - combined_weight) * current_depth
    return fused.astype(np.float32)


def compute_parallax_confidence(
    depth: Array,
    face_mask: Optional[Array] = None,
    smooth_sigma: float = 1.5,
    gradient_percentile: float = 95.0,
) -> Array:
    """Estimate where true parallax (depth change) is likely happening.

    Args:
        depth: Stabilized depth map normalized to [0, 1].
        face_mask: Optional soft face prior mask in [0, 1].
        smooth_sigma: Gaussian sigma used before gradient computation.
        gradient_percentile: Percentile used to normalize gradient magnitudes.

    Returns:
        Parallax confidence map in [0, 1].
    """

    if depth.ndim != 2:
        raise ValueError("compute_parallax_confidence expects a 2D depth map.")

    depth_f = depth.astype(np.float32)
    if smooth_sigma > 0:
        depth_f = cv2.GaussianBlur(depth_f, (0, 0), smooth_sigma)

    grad_x = cv2.Sobel(depth_f, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(depth_f, cv2.CV_32F, 0, 1, ksize=3)
    grad_mag = np.sqrt(grad_x ** 2 + grad_y ** 2)
    scale = _normalize_percentile(grad_mag, percentile=gradient_percentile)
    grad_norm = np.clip(grad_mag / scale, 0.0, 1.0)
    grad_norm = cv2.GaussianBlur(grad_norm, (0, 0), max(smooth_sigma * 1.5, 1e-6))

    parallax = grad_norm

    if face_mask is not None:
        face_f = np.clip(face_mask.astype(np.float32), 0.0, 1.0)
        face_soft = cv2.GaussianBlur(face_f, (0, 0), max(smooth_sigma * 2.0, 1e-6))
        # Identify a thin hairline band from the face prior
        face_edges = cv2.Canny((face_soft * 255.0).astype(np.uint8), 30, 90).astype(np.float32) / 255.0
        face_edges = cv2.GaussianBlur(face_edges, (0, 0), max(smooth_sigma, 1e-6))

        # Down-weight flat responses near the hairline to flag shimmer
        shallow_band = (face_edges > 0.05).astype(np.float32) * (parallax < 0.35).astype(np.float32)
        parallax = parallax * (1.0 - 0.5 * face_soft)
        parallax = np.clip(parallax - shallow_band * 0.25, 0.0, 1.0)

        # Preserve genuine parallax spikes along the edge band
        parallax = np.maximum(parallax, grad_norm * face_edges * 0.5)

    return np.clip(parallax, 0.0, 1.0).astype(np.float32)


@dataclass
class DepthStabilizerState:
    """State for temporal depth stabilization."""
    prev_frame: Optional[Array] = None
    prev_depth: Optional[Array] = None
    prev_gray: Optional[Array] = None
    flow_forward: Optional[Array] = None
    flow_backward: Optional[Array] = None


@dataclass
class DepthStabilizer:
    """NVDS-inspired depth stabilizer with occlusion-aware temporal smoothing.

    This stabilizer can work with any single-image depth estimator and applies
    temporal consistency constraints based on optical flow and occlusion detection.
    """

    # Optical flow parameters (shared with matting stabilizer)
    flow_scale: float = 0.5
    flow_levels: int = 3
    flow_winsize: int = 15
    flow_iterations: int = 3
    flow_poly_n: int = 5
    flow_poly_sigma: float = 1.2

    # Depth-specific parameters
    occlusion_threshold: float = 1.5  # Forward-backward consistency threshold
    gradient_sigma: float = 10.0  # Depth gradient sensitivity
    fusion_alpha: float = 0.7  # Base temporal fusion weight
    enable_stabilization: bool = True
    enable_bidirectional: bool = True  # NVDS bidirectional inference

    state: DepthStabilizerState = field(default_factory=DepthStabilizerState)

    def reset(self) -> None:
        """Reset temporal state."""
        self.state = DepthStabilizerState()

    def compute_flow_fb(self, prev_gray: Array, curr_gray: Array) -> Tuple[Array, Array]:
        """Compute forward and backward optical flow."""
        flow_forward = compute_farneback_flow(
            prev_gray,
            curr_gray,
            pyr_scale=self.flow_scale,
            levels=self.flow_levels,
            winsize=self.flow_winsize,
            iterations=self.flow_iterations,
            poly_n=self.flow_poly_n,
            poly_sigma=self.flow_poly_sigma,
        )
        flow_backward = compute_farneback_flow(
            curr_gray,
            prev_gray,
            pyr_scale=self.flow_scale,
            levels=self.flow_levels,
            winsize=self.flow_winsize,
            iterations=self.flow_iterations,
            poly_n=self.flow_poly_n,
            poly_sigma=self.flow_poly_sigma,
        )
        return flow_forward, flow_backward

    def stabilize_depth(
        self,
        frame_bgr: Array,
        depth: Array,
        flow_forward: Optional[Array] = None,
        flow_backward: Optional[Array] = None,
    ) -> Array:
        """Apply temporal stabilization to depth map.

        Args:
            frame_bgr: Current RGB frame (H, W, 3)
            depth: Current depth estimate (H, W), unnormalized
            flow_forward: Optional precomputed forward flow
            flow_backward: Optional precomputed backward flow

        Returns:
            Stabilized depth map (H, W), normalized to [0, 1]
        """
        if not self.enable_stabilization:
            return _normalize_depth(depth)

        # Normalize depth
        depth_norm = _normalize_depth(depth)

        # Convert to grayscale
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)

        # Initialize on first frame
        if self.state.prev_depth is None:
            self.state.prev_frame = frame_bgr.copy()
            self.state.prev_depth = depth_norm.copy()
            self.state.prev_gray = gray
            return depth_norm

        # Compute optical flow if not provided
        if flow_forward is None or flow_backward is None:
            flow_forward, flow_backward = self.compute_flow_fb(self.state.prev_gray, gray)

        # Warp previous depth
        warped_depth = _warp_depth(self.state.prev_depth, flow_forward)

        # Compute occlusion-aware weights
        occlusion_mask = compute_occlusion_mask(flow_forward, flow_backward, self.occlusion_threshold)
        occlusion_weight = cv2.GaussianBlur(occlusion_mask, (5, 5), 0).astype(np.float32)

        # Compute depth gradient weight
        gradient_weight = _depth_gradient_weight(depth_norm, self.gradient_sigma)

        # Adaptive temporal fusion
        stabilized_depth = _adaptive_temporal_fusion(
            depth_norm,
            warped_depth,
            occlusion_weight,
            gradient_weight,
            self.fusion_alpha,
        )

        # Update state
        self.state.prev_frame = frame_bgr.copy()
        self.state.prev_depth = stabilized_depth.copy()
        self.state.prev_gray = gray
        self.state.flow_forward = flow_forward
        self.state.flow_backward = flow_backward

        return stabilized_depth


class MiDaSDepthEstimator:
    """Wrapper for MiDaS depth estimation models.

    Supports ONNX Runtime inference for efficiency.
    """

    def __init__(self, model_path: Optional[Path] = None, device: str = "cpu"):
        """Initialize MiDaS depth estimator.

        Args:
            model_path: Path to ONNX model file. If None, attempts to use PyTorch hub.
            device: Device for inference ("cpu" or "cuda")
        """
        self.model_path = model_path
        self.device = device
        self.model = None
        self.input_size = (384, 384)  # MiDaS standard size
        self.use_onnx = False

        # Try ONNX first if path provided
        if model_path is not None:
            if not model_path.exists():
                raise FileNotFoundError(f"ONNX model not found at {model_path}")
            self._load_onnx_model()
        # Fall back to PyTorch hub
        elif TORCH_AVAILABLE:
            try:
                self._load_torch_model()
            except Exception as e:
                raise RuntimeError(
                    f"Failed to load MiDaS from PyTorch hub: {e}\n"
                    "Please provide an ONNX model path or check PyTorch installation."
                )
        else:
            raise RuntimeError(
                "No depth model available. Either:\n"
                "1. Provide ONNX model path via model_path parameter, or\n"
                "2. Install PyTorch: pip install torch torchvision"
            )

    def _load_onnx_model(self) -> None:
        """Load ONNX-based MiDaS model."""
        import onnxruntime as ort

        providers = ['CPUExecutionProvider']
        if self.device == 'cuda':
            providers.insert(0, 'CUDAExecutionProvider')

        self.session = ort.InferenceSession(str(self.model_path), providers=providers)
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name
        self.use_onnx = True

    def _load_torch_model(self) -> None:
        """Load PyTorch-based MiDaS model from torch hub."""
        if not TORCH_AVAILABLE:
            raise RuntimeError("PyTorch not available. Install with: pip install torch torchvision")

        self.model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small")
        self.model.to(self.device)
        self.model.eval()
        self.use_onnx = False

        # Load transforms
        midas_transforms = torch.hub.load("intel-isl/MiDaS", "transforms")
        self.transform = midas_transforms.small_transform

    def predict(self, frame_bgr: Array) -> Array:
        """Estimate depth map from RGB frame.

        Args:
            frame_bgr: Input frame in BGR format (H, W, 3)

        Returns:
            Depth map (H, W), higher values = closer to camera
        """
        h, w = frame_bgr.shape[:2]

        if self.use_onnx:
            # ONNX inference
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frame_resized = cv2.resize(frame_rgb, self.input_size, interpolation=cv2.INTER_CUBIC)
            frame_norm = frame_resized.astype(np.float32) / 255.0

            # Normalize with ImageNet stats
            mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
            std = np.array([0.229, 0.224, 0.225], dtype=np.float32)
            frame_norm = (frame_norm - mean) / std

            # HWC to CHW and add batch dimension
            input_tensor = frame_norm.transpose(2, 0, 1)[None, ...].astype(np.float32)

            depth = self.session.run([self.output_name], {self.input_name: input_tensor})[0]
            depth = depth.squeeze()
        else:
            # PyTorch inference
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            input_batch = self.transform(frame_rgb).to(self.device)

            with torch.no_grad():
                depth = self.model(input_batch)
                depth = depth.squeeze().cpu().numpy()

        # Resize to original resolution
        depth_resized = cv2.resize(depth, (w, h), interpolation=cv2.INTER_CUBIC)

        return depth_resized


__all__ = [
    "DepthStabilizer",
    "DepthStabilizerState",
    "MiDaSDepthEstimator",
    "compute_parallax_confidence",
]
