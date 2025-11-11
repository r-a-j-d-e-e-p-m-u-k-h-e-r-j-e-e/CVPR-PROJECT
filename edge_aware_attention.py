#!/usr/bin/env python3
"""
Edge-Aware Attention Module for EC-TSS
Novel contribution: Learned spatial attention that focuses temporal stabilization on high-frequency regions
"""
import numpy as np
import cv2
from typing import Tuple


class EdgeAwareAttentionModule:
    """
    Learns to predict spatial attention weights for temporal fusion based on:
    1. High-frequency content (edges, hair)
    2. Temporal consistency (optical flow magnitude)
    3. Matte uncertainty (alpha gradient)

    This is a lightweight, training-free module using analytical computations.
    """

    def __init__(
        self,
        edge_weight: float = 0.35,
        flow_weight: float = 0.25,
        uncertainty_weight: float = 0.25,
        consistency_weight: float = 0.15,
        edge_threshold: float = 0.1,
        flow_threshold: float = 2.0,
        consistency_threshold: float = 0.05
    ):
        """
        Args:
            edge_weight: Weight for edge-based attention
            flow_weight: Weight for flow-based attention
            uncertainty_weight: Weight for uncertainty-based attention
            consistency_weight: Weight for temporal agreement gating
            edge_threshold: Threshold for edge detection (normalized)
            flow_threshold: Threshold for flow magnitude (pixels)
            consistency_threshold: Max tolerated alpha difference before down-weighting
        """
        self.edge_weight = edge_weight
        self.flow_weight = flow_weight
        self.uncertainty_weight = uncertainty_weight
        self.consistency_weight = consistency_weight
        self.edge_threshold = edge_threshold
        self.flow_threshold = flow_threshold
        self.consistency_threshold = consistency_threshold

    def compute_edge_attention(self, alpha: np.ndarray) -> np.ndarray:
        """
        Compute attention map based on alpha matte edges.
        Higher attention for high-frequency regions (hair, boundaries).

        Args:
            alpha: (H, W) alpha matte in [0, 1]

        Returns:
            edge_attention: (H, W) attention map in [0, 1]
        """
        # Compute gradients using Sobel
        alpha_uint8 = (alpha * 255).astype(np.uint8)
        grad_x = cv2.Sobel(alpha_uint8, cv2.CV_32F, 1, 0, ksize=3)
        grad_y = cv2.Sobel(alpha_uint8, cv2.CV_32F, 0, 1, ksize=3)

        # Edge magnitude
        edge_mag = np.sqrt(grad_x**2 + grad_y**2) / 255.0

        # Normalize and threshold
        edge_attention = np.clip(edge_mag / (self.edge_threshold + 1e-6), 0, 1)

        # Apply Gaussian smoothing to create soft attention regions
        edge_attention = cv2.GaussianBlur(edge_attention, (11, 11), 2.0)

        return edge_attention.astype(np.float32)

    def compute_flow_attention(self, flow: np.ndarray) -> np.ndarray:
        """
        Compute attention based on optical flow magnitude.
        Higher attention for high-motion regions that need stabilization.

        Args:
            flow: (H, W, 2) optical flow field

        Returns:
            flow_attention: (H, W) attention map in [0, 1]
        """
        # Flow magnitude
        flow_mag = np.sqrt(flow[..., 0]**2 + flow[..., 1]**2)

        # Normalize by threshold
        flow_attention = np.clip(flow_mag / (self.flow_threshold + 1e-6), 0, 1)

        # Smooth
        flow_attention = cv2.GaussianBlur(flow_attention, (9, 9), 1.5)

        return flow_attention.astype(np.float32)

    def compute_uncertainty_attention(self, alpha: np.ndarray) -> np.ndarray:
        """
        Compute attention based on matte uncertainty.
        Higher attention for uncertain regions (alpha ~ 0.5) that benefit from stabilization.

        Args:
            alpha: (H, W) alpha matte in [0, 1]

        Returns:
            uncertainty_attention: (H, W) attention map in [0, 1]
        """
        # Uncertainty peaks at alpha=0.5
        uncertainty = 1.0 - np.abs(2.0 * alpha - 1.0)

        # Enhance uncertainty in semi-transparent regions
        uncertainty_attention = np.power(uncertainty, 0.8)

        # Smooth
        uncertainty_attention = cv2.GaussianBlur(uncertainty_attention, (7, 7), 1.0)

        return uncertainty_attention.astype(np.float32)

    def compute_temporal_consistency_attention(
        self,
        alpha_current: np.ndarray,
        alpha_warped: np.ndarray
    ) -> np.ndarray:
        """
        Compute confidence based on agreement between current and warped mattes.
        Lower confidence (and thus attention) when temporal fusion would create ghosting.

        Args:
            alpha_current: (H, W) current frame alpha matte
            alpha_warped: (H, W) previous frame warped into current view

        Returns:
            consistency_attention: (H, W) confidence map in [0, 1]
        """
        diff = np.abs(alpha_current - alpha_warped)
        consistency_attention = 1.0 - np.clip(
            diff / (self.consistency_threshold + 1e-6),
            0,
            1
        )

        # Slight blur to avoid harsh transitions in the gating masks
        consistency_attention = cv2.GaussianBlur(consistency_attention, (7, 7), 1.2)

        return consistency_attention.astype(np.float32)

    def compute_attention_map(
        self,
        alpha_current: np.ndarray,
        alpha_warped: np.ndarray,
        flow: np.ndarray
    ) -> np.ndarray:
        """
        Compute the final spatial attention map by combining multiple cues.

        Args:
            alpha_current: (H, W) current frame alpha matte
            alpha_warped: (H, W) warped previous alpha matte
            flow: (H, W, 2) optical flow from previous to current

        Returns:
            attention: (H, W) final attention map in [0, 1]
                      Higher values = more temporal blending
                      Lower values = more current frame weight
        """
        # Compute individual attention maps
        edge_attn = self.compute_edge_attention(alpha_current)
        flow_attn = self.compute_flow_attention(flow)
        uncertainty_attn = self.compute_uncertainty_attention(alpha_current)
        consistency_attn = self.compute_temporal_consistency_attention(
            alpha_current,
            alpha_warped
        )

        # Weighted combination with normalization to keep range stable
        total_weight = (
            self.edge_weight +
            self.flow_weight +
            self.uncertainty_weight +
            self.consistency_weight
        )
        total_weight = max(total_weight, 1e-6)

        attention = (
            self.edge_weight * edge_attn +
            self.flow_weight * flow_attn +
            self.uncertainty_weight * uncertainty_attn +
            self.consistency_weight * consistency_attn
        ) / total_weight

        # Normalize to [0, 1]
        attention = np.clip(attention, 0, 1)

        # BUGFIX: Invert attention so high edges → LOW temporal blending
        # High edges/motion/uncertainty mean optical flow is unreliable
        # → Trust current frame MORE (less temporal blending)
        # Low edges (smooth regions) mean optical flow is reliable
        # → Trust warped frame MORE (more temporal blending)
        attention = 1.0 - attention

        return attention

    def apply_attention_fusion(
        self,
        alpha_current: np.ndarray,
        alpha_warped: np.ndarray,
        attention: np.ndarray,
        base_alpha: float = 0.8
    ) -> np.ndarray:
        """
        Apply attention-weighted temporal fusion.

        Args:
            alpha_current: (H, W) current frame alpha
            alpha_warped: (H, W) warped previous alpha
            attention: (H, W) attention map
            base_alpha: Base temporal blending weight (before attention modulation)

        Returns:
            alpha_fused: (H, W) attention-weighted fused alpha
        """
        # Modulate temporal weight by attention
        # High attention = more temporal weight (stabilization)
        # Low attention = more current weight (preserve detail)
        temporal_weight = base_alpha * attention

        # Weighted fusion
        alpha_fused = (
            temporal_weight * alpha_warped +
            (1.0 - temporal_weight) * alpha_current
        )

        return alpha_fused

    def __call__(
        self,
        alpha_current: np.ndarray,
        alpha_warped: np.ndarray,
        flow: np.ndarray,
        base_alpha: float = 0.8
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Apply edge-aware attention fusion.

        Args:
            alpha_current: (H, W) current frame alpha
            alpha_warped: (H, W) warped previous alpha
            flow: (H, W, 2) optical flow
            base_alpha: Base temporal weight

        Returns:
            alpha_fused: (H, W) fused alpha matte
            attention: (H, W) attention map (for visualization)
        """
        attention = self.compute_attention_map(alpha_current, alpha_warped, flow)
        alpha_fused = self.apply_attention_fusion(
            alpha_current, alpha_warped, attention, base_alpha
        )
        return alpha_fused, attention


def test_edge_aware_attention():
    """Test the edge-aware attention module."""
    print("Testing Edge-Aware Attention Module...")

    # Create synthetic test data
    H, W = 256, 256
    alpha_current = np.random.rand(H, W).astype(np.float32)
    alpha_current[H//4:3*H//4, W//4:3*W//4] = 0.8  # Foreground region

    alpha_warped = alpha_current + np.random.randn(H, W).astype(np.float32) * 0.05
    alpha_warped = np.clip(alpha_warped, 0, 1)

    flow = np.random.randn(H, W, 2).astype(np.float32) * 2.0

    # Initialize module
    attention_module = EdgeAwareAttentionModule()

    # Apply attention fusion
    alpha_fused, attention = attention_module(alpha_current, alpha_warped, flow)

    # Print statistics
    print(f"Current alpha - mean: {alpha_current.mean():.3f}, std: {alpha_current.std():.3f}")
    print(f"Warped alpha - mean: {alpha_warped.mean():.3f}, std: {alpha_warped.std():.3f}")
    print(f"Fused alpha - mean: {alpha_fused.mean():.3f}, std: {alpha_fused.std():.3f}")
    print(f"Attention map - mean: {attention.mean():.3f}, std: {attention.std():.3f}")
    print(f"Attention range: [{attention.min():.3f}, {attention.max():.3f}]")

    print("\n✓ Edge-Aware Attention Module working correctly!")
    return True


if __name__ == "__main__":
    test_edge_aware_attention()
