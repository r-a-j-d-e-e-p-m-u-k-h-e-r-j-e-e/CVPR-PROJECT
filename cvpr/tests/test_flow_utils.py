import unittest

import numpy as np

from src.flow_utils import compute_motion_edge_mask, compute_occlusion_mask, warp_flow_field


class FlowUtilsTestCase(unittest.TestCase):
    def test_warp_flow_field_translation(self) -> None:
        h, w = 16, 16
        field = np.tile(np.arange(w, dtype=np.float32), (h, 1))
        reference = np.zeros((h, w, 2), dtype=np.float32)
        reference[..., 0] = 1.0  # Request a +1px horizontal warp

        warped = warp_flow_field(field, reference)
        # Ignore border pixels affected by reflection padding.
        self.assertTrue(
            np.allclose(
                warped[:, :-2],
                field[:, 1:-1],
                atol=1e-4,
            )
        )

    def test_compute_occlusion_mask_consistent_flow(self) -> None:
        shape = (8, 8, 2)
        flow_forward = np.zeros(shape, dtype=np.float32)
        flow_forward[..., 0] = 0.5
        flow_backward = -flow_forward

        mask = compute_occlusion_mask(flow_forward, flow_backward, threshold=0.3)
        self.assertTrue(np.allclose(mask, 1.0, atol=1e-6))

    def test_compute_occlusion_mask_detects_inconsistency(self) -> None:
        shape = (8, 8, 2)
        flow_forward = np.zeros(shape, dtype=np.float32)
        flow_forward[..., 1] = 2.0
        flow_backward = np.zeros(shape, dtype=np.float32)

        mask = compute_occlusion_mask(flow_forward, flow_backward, threshold=0.5)
        self.assertLess(mask.mean(), 0.05)

    def test_motion_edge_mask_emphasizes_image_edge(self) -> None:
        h, w = 64, 64
        flow_forward = np.zeros((h, w, 2), dtype=np.float32)
        current_gray = np.zeros((h, w), dtype=np.uint8)
        current_gray[:, w // 2 :] = 255  # Sharp vertical edge down the center

        mask = compute_motion_edge_mask(flow_forward, current_gray)

        left_band = mask[:, : w // 4].mean()
        edge_band = mask[:, w // 2 - 2 : w // 2 + 2].mean()

        self.assertGreater(edge_band, left_band + 0.1)
        self.assertGreaterEqual(mask.min(), 0.0)
        self.assertLessEqual(mask.max(), 1.0)


if __name__ == "__main__":
    unittest.main()
