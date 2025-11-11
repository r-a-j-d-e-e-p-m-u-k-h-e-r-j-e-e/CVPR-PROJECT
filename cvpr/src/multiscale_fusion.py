"""Multi-scale temporal fusion for improved temporal stability.

This module implements a novel pyramid-based temporal fusion approach that:
- Handles global motion at coarse scales (aggressive fusion)
- Preserves fine details at fine scales (conservative fusion)
- Improves upon single-scale fusion in the base EC-TSS implementation
"""
from __future__ import annotations

import cv2
import numpy as np
from typing import List, Tuple

Array = np.ndarray


class MultiScaleFusion:
    """Multi-scale temporal fusion using Laplacian pyramid decomposition."""

    def __init__(
        self,
        num_levels: int = 3,
        coarse_alpha: float = 0.90,
        fine_alpha: float = 0.70,
    ):
        """Initialize multi-scale fusion.

        Args:
            num_levels: Number of pyramid levels (default: 3)
            coarse_alpha: Fusion weight for coarsest level - aggressive smoothing (default: 0.90)
            fine_alpha: Fusion weight for finest level - preserve detail (default: 0.70)
        """
        self.num_levels = num_levels
        self.coarse_alpha = coarse_alpha
        self.fine_alpha = fine_alpha

    def build_gaussian_pyramid(self, image: Array, levels: int) -> List[Array]:
        """Build Gaussian pyramid from image.

        Args:
            image: Input image (H, W) or (H, W, C)
            levels: Number of pyramid levels

        Returns:
            List of images at different scales, from fine to coarse
        """
        pyramid = [image]
        current = image.copy()

        for _ in range(levels - 1):
            current = cv2.pyrDown(current)
            pyramid.append(current)

        return pyramid

    def build_laplacian_pyramid(self, image: Array, levels: int) -> List[Array]:
        """Build Laplacian pyramid from image.

        Args:
            image: Input image (H, W) or (H, W, C)
            levels: Number of pyramid levels

        Returns:
            List of Laplacian images (high-frequency components)
        """
        gaussian_pyramid = self.build_gaussian_pyramid(image, levels)
        laplacian_pyramid = []

        for i in range(levels - 1):
            # Expand smaller level and subtract from current level
            expanded = cv2.pyrUp(gaussian_pyramid[i + 1], dstsize=(
                gaussian_pyramid[i].shape[1],
                gaussian_pyramid[i].shape[0]
            ))
            laplacian = cv2.subtract(gaussian_pyramid[i], expanded)
            laplacian_pyramid.append(laplacian)

        # Add the smallest level as-is (residual)
        laplacian_pyramid.append(gaussian_pyramid[-1])

        return laplacian_pyramid

    def reconstruct_from_laplacian(self, laplacian_pyramid: List[Array]) -> Array:
        """Reconstruct image from Laplacian pyramid.

        Args:
            laplacian_pyramid: List of Laplacian levels

        Returns:
            Reconstructed image
        """
        # Start with coarsest level
        current = laplacian_pyramid[-1]

        # Iteratively expand and add Laplacian levels
        for i in range(len(laplacian_pyramid) - 2, -1, -1):
            # Expand current level
            expanded = cv2.pyrUp(current, dstsize=(
                laplacian_pyramid[i].shape[1],
                laplacian_pyramid[i].shape[0]
            ))
            # Add Laplacian detail
            current = cv2.add(expanded, laplacian_pyramid[i])

        return current

    def get_fusion_weight(self, level: int) -> float:
        """Get fusion weight for a pyramid level.

        Coarse levels get higher weight (more aggressive smoothing for global motion).
        Fine levels get lower weight (preserve detail).

        Args:
            level: Pyramid level (0 = finest, num_levels-1 = coarsest)

        Returns:
            Fusion weight in [fine_alpha, coarse_alpha]
        """
        # Linear interpolation from fine to coarse
        t = level / (self.num_levels - 1) if self.num_levels > 1 else 0.0
        return self.fine_alpha + t * (self.coarse_alpha - self.fine_alpha)

    def fuse_pyramids(
        self,
        current_pyramid: List[Array],
        warped_pyramid: List[Array],
        confidence_pyramid: List[Array] = None,
    ) -> List[Array]:
        """Fuse two Laplacian pyramids with scale-dependent weights.

        Args:
            current_pyramid: Current frame Laplacian pyramid
            warped_pyramid: Warped previous frame Laplacian pyramid
            confidence_pyramid: Optional confidence weights per level

        Returns:
            Fused Laplacian pyramid
        """
        fused_pyramid = []

        for level in range(len(current_pyramid)):
            # Get fusion weight for this level
            alpha = self.get_fusion_weight(level)

            # Get confidence if provided
            if confidence_pyramid is not None and level < len(confidence_pyramid):
                conf = confidence_pyramid[level]
                # Modulate fusion weight by confidence
                weight = alpha * conf + (1.0 - alpha) * (1.0 - conf)
            else:
                weight = alpha

            # Fuse: weighted average
            # fused = weight * warped + (1 - weight) * current
            current_level = current_pyramid[level]
            warped_level = warped_pyramid[level]

            # Ensure shapes match (they should, but be safe)
            if current_level.shape != warped_level.shape:
                warped_level = cv2.resize(
                    warped_level,
                    (current_level.shape[1], current_level.shape[0])
                )

            # Handle different input types
            if current_level.dtype in [np.float32, np.float64]:
                fused_level = weight * warped_level + (1.0 - weight) * current_level
            else:
                # Convert to float for fusion
                current_f = current_level.astype(np.float32)
                warped_f = warped_level.astype(np.float32)
                fused_level = weight * warped_f + (1.0 - weight) * current_f
                fused_level = fused_level.astype(current_level.dtype)

            fused_pyramid.append(fused_level)

        return fused_pyramid

    def fuse_multiscale(
        self,
        current: Array,
        warped: Array,
        confidence: Array = None,
    ) -> Array:
        """Perform multi-scale temporal fusion.

        Args:
            current: Current frame matte (H, W)
            warped: Warped previous frame matte (H, W)
            confidence: Optional confidence map (H, W)

        Returns:
            Fused matte (H, W)
        """
        # Build Laplacian pyramids
        current_pyramid = self.build_laplacian_pyramid(current, self.num_levels)
        warped_pyramid = self.build_laplacian_pyramid(warped, self.num_levels)

        # Build confidence pyramid if provided
        confidence_pyramid = None
        if confidence is not None:
            confidence_pyramid = self.build_gaussian_pyramid(confidence, self.num_levels)

        # Fuse pyramids with scale-dependent weights
        fused_pyramid = self.fuse_pyramids(
            current_pyramid,
            warped_pyramid,
            confidence_pyramid
        )

        # Reconstruct from fused pyramid
        fused = self.reconstruct_from_laplacian(fused_pyramid)

        # Ensure output is in valid range
        return np.clip(fused, 0.0, 1.0)


def visualize_pyramid(pyramid: List[Array], title: str = "Pyramid") -> Array:
    """Visualize a pyramid for debugging.

    Args:
        pyramid: List of pyramid levels
        title: Title for visualization

    Returns:
        Concatenated visualization image
    """
    # Normalize each level to [0, 255] for visualization
    vis_levels = []
    for level in pyramid:
        if level.dtype in [np.float32, np.float64]:
            # For Laplacian pyramids, center around 0.5 and normalize
            level_vis = level - level.min()
            level_vis = level_vis / (level_vis.max() + 1e-6)
        else:
            level_vis = level.astype(np.float32) / 255.0

        vis_levels.append((level_vis * 255).astype(np.uint8))

    # Resize all to same height for concatenation
    max_height = max(level.shape[0] for level in vis_levels)
    resized = []
    for level in vis_levels:
        scale = max_height / level.shape[0]
        new_width = int(level.shape[1] * scale)
        resized.append(cv2.resize(level, (new_width, max_height)))

    # Concatenate horizontally
    return np.hstack(resized)


__all__ = ["MultiScaleFusion", "visualize_pyramid"]
