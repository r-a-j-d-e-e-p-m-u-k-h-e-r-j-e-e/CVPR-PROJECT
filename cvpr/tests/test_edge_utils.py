import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.edge_utils import (
    compute_edge_consistency_gate,
    render_edge_gate_overlay,
    write_edge_gate_animation,
)


class EdgeConsistencyGateTests(unittest.TestCase):
    def test_gate_high_on_edge_mismatch(self) -> None:
        h, w = 64, 64
        current = np.zeros((h, w), dtype=np.float32)
        warped = np.zeros((h, w), dtype=np.float32)
        current[:, w // 2 :] = 1.0
        warped[:, w // 2 + 2 :] = 1.0

        frame_gray = np.zeros((h, w), dtype=np.uint8)
        frame_gray[:, w // 2 :] = 255

        gate = compute_edge_consistency_gate(current, warped, frame_gray)
        self.assertEqual(gate.shape, current.shape)
        self.assertGreaterEqual(gate.min(), 0.0)
        self.assertLessEqual(gate.max(), 1.0)

        edge_band = gate[:, w // 2 - 2 : w // 2 + 2].mean()
        background_band = gate[:, : w // 4].mean()
        self.assertGreater(edge_band, background_band + 0.2)

    def test_gate_zero_when_mattes_match(self) -> None:
        matte = np.full((16, 16), 0.5, dtype=np.float32)
        frame_gray = np.zeros((16, 16), dtype=np.uint8)

        gate = compute_edge_consistency_gate(matte, matte, frame_gray)
        self.assertTrue(np.allclose(gate, 0.0, atol=1e-6))

    def test_overlay_aligns_and_respects_intensity(self) -> None:
        frame = np.zeros((8, 8, 3), dtype=np.uint8)
        frame[:, :, 1] = 128
        gate = np.zeros((8, 8), dtype=np.float32)
        gate[2:6, 2:6] = 1.0

        overlay = render_edge_gate_overlay(frame, gate, gate_alpha=1.0)
        self.assertEqual(overlay.shape, frame.shape)
        self.assertTrue((overlay >= 0).all() and (overlay <= 255).all())

        self.assertTrue(np.allclose(overlay[:2, :2], frame[:2, :2]))
        center_delta = np.abs(overlay[3, 3].astype(np.int16) - frame[3, 3].astype(np.int16)).sum()
        self.assertGreater(center_delta, 25)

    def test_animation_writer_outputs_gif(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir)
            frame_paths = []
            for idx in range(3):
                frame = np.zeros((16, 16, 3), dtype=np.uint8)
                frame[:, :, 2] = idx * 40
                path = tmp_path / f"{idx:03d}.png"
                cv2.imwrite(str(path), frame)
                frame_paths.append(path)

            gif_path = tmp_path / "edge_gate.gif"
            output = write_edge_gate_animation(frame_paths, gif_path, fps=5.0, max_long_edge=8)
            self.assertEqual(output, gif_path)
            self.assertTrue(gif_path.exists())
            self.assertGreater(gif_path.stat().st_size, 0)


if __name__ == "__main__":
    unittest.main()
