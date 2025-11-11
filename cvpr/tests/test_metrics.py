import csv
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

from src.metrics import MetricsAccumulator, write_temporal_traces_csv


def _expected_temporal_values(
    residual: np.ndarray,
    weight: np.ndarray,
    epsilon: float = 1e-6,
) -> tuple[float, float]:
    """Helper to compute the reference FCD / HFTE for the synthetic arrays."""

    abs_residual = np.abs(residual)
    laplacian = cv2.Laplacian(residual.astype(np.float32), cv2.CV_32F, ksize=3)
    hf_energy = np.square(laplacian)
    denom = float(weight.sum())
    if denom <= 0.0:
        return 0.0, 0.0
    if epsilon:
        denom += epsilon
    fcd = float((abs_residual * weight).sum() / denom)
    hfte = float((hf_energy * weight).sum() / denom)
    return fcd, hfte


class MetricsAccumulatorTemporalTests(unittest.TestCase):
    def test_temporal_values_match_reference(self) -> None:
        acc = MetricsAccumulator()
        prev = np.zeros((3, 3), dtype=np.float32)
        current = np.zeros((3, 3), dtype=np.float32)
        current[1, 1] = 1.0
        flow = np.zeros((3, 3, 2), dtype=np.float32)
        occlusion = np.ones((3, 3), dtype=np.float32)
        occlusion[0, 0] = 0.0  # drop one pixel to verify weighting
        hair_mask = np.zeros((3, 3), dtype=bool)
        hair_mask[1, 1] = True
        edge_gate = np.zeros((3, 3), dtype=np.float32)
        edge_gate[1, 1] = 1.0

        tether_mean = 0.05
        tether_abs = 0.12
        exposure_delta = 0.02
        exposure_delta_face = 0.015
        exposure_gain = 1.03
        exposure_gain_face = 1.01
        face_ratio = 0.18
        exposure_drift_pre = -0.01
        exposure_drift_post = 0.005
        stress = 0.42
        stress_fcd = 0.11
        stress_hf = 0.08
        stress_gate = 0.03
        tether_gain = 1.15
        spectral_gain = 0.92
        spectral_suppression = 0.6
        returned_fcd = acc.update_temporal(
            "seqA",
            current,
            prev,
            flow,
            occlusion=occlusion,
            frame_index=7,
            hair_mask=hair_mask,
            edge_gate=edge_gate,
            edge_tether_mean=tether_mean,
            edge_tether_abs=tether_abs,
            edge_spectral_energy=None,
            edge_spectral_suppression=spectral_suppression,
            exposure_delta=exposure_delta,
            exposure_delta_face=exposure_delta_face,
            exposure_gain=exposure_gain,
            exposure_gain_face=exposure_gain_face,
            face_mask_ratio=face_ratio,
            exposure_drift_pre=exposure_drift_pre,
            exposure_drift_post=exposure_drift_post,
            controller_stress=stress,
            controller_stress_fcd=stress_fcd,
            controller_stress_hf=stress_hf,
            controller_stress_gate=stress_gate,
            controller_edge_tether_gain=tether_gain,
            controller_spectral_blend_gain=spectral_gain,
        )

        residual = current - prev
        expected_fcd, expected_hfte = _expected_temporal_values(residual, occlusion)
        hair_weight = occlusion * hair_mask.astype(np.float32)
        expected_fcd_hair, expected_hfte_hair = _expected_temporal_values(residual, hair_weight, epsilon=0.0)
        self.assertAlmostEqual(returned_fcd, expected_fcd, places=6)

        sequence_metrics = acc.finalize_sequence("seqA")
        self.assertAlmostEqual(sequence_metrics["FCD"], expected_fcd, places=6)
        self.assertAlmostEqual(sequence_metrics["HFTE"], expected_hfte, places=6)
        self.assertAlmostEqual(sequence_metrics["FCD_Hair"], expected_fcd_hair, places=6)
        self.assertAlmostEqual(sequence_metrics["HFTE_Hair"], expected_hfte_hair, places=6)
        self.assertAlmostEqual(sequence_metrics["FCD_std"], 0.0, places=6)
        self.assertAlmostEqual(sequence_metrics["FCD_p95"], expected_fcd, places=6)
        self.assertAlmostEqual(sequence_metrics["FCD_burst_ratio"], 1.0, places=6)
        self.assertAlmostEqual(sequence_metrics["HFTE_std"], 0.0, places=6)
        self.assertAlmostEqual(sequence_metrics["HFTE_p95"], expected_hfte, places=6)
        self.assertAlmostEqual(sequence_metrics["HFTE_burst_ratio"], 1.0, places=6)

        traces = acc.temporal_traces("seqA")
        self.assertEqual(traces["frame"], [7])
        self.assertAlmostEqual(traces["FCD"][0], expected_fcd, places=6)
        self.assertAlmostEqual(traces["HFTE"][0], expected_hfte, places=6)
        self.assertAlmostEqual(traces["FCDHair"][0], expected_fcd_hair, places=6)
        self.assertAlmostEqual(traces["HFTEHair"][0], expected_hfte_hair, places=6)
        self.assertAlmostEqual(traces["GateMean"][0], float(edge_gate.mean()), places=6)
        self.assertAlmostEqual(traces["GateHairMean"][0], 1.0, places=6)
        self.assertAlmostEqual(traces["EdgeTetherMean"][0], tether_mean, places=6)
        self.assertAlmostEqual(traces["EdgeTetherAbs"][0], tether_abs, places=6)
        self.assertTrue(np.isnan(traces["EdgeSpectralHF"][0]))
        self.assertAlmostEqual(traces["EdgeSpectralSuppression"][0], spectral_suppression, places=6)
        self.assertAlmostEqual(traces["ExposureDelta"][0], exposure_delta, places=6)
        self.assertAlmostEqual(traces["ExposureDeltaFace"][0], exposure_delta_face, places=6)
        self.assertAlmostEqual(traces["ExposureGain"][0], exposure_gain, places=6)
        self.assertAlmostEqual(traces["ExposureGainFace"][0], exposure_gain_face, places=6)
        self.assertAlmostEqual(traces["FaceMaskRatio"][0], face_ratio, places=6)
        self.assertAlmostEqual(traces["ExposureDriftPre"][0], exposure_drift_pre, places=6)
        self.assertAlmostEqual(traces["ExposureDriftPost"][0], exposure_drift_post, places=6)
        self.assertAlmostEqual(traces["Stress"][0], stress, places=6)
        self.assertAlmostEqual(traces["StressFCD"][0], stress_fcd, places=6)
        self.assertAlmostEqual(traces["StressHF"][0], stress_hf, places=6)
        self.assertAlmostEqual(traces["StressGate"][0], stress_gate, places=6)
        self.assertAlmostEqual(traces["EdgeTetherGain"][0], tether_gain, places=6)
        self.assertAlmostEqual(traces["SpectralBlendGain"][0], spectral_gain, places=6)

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "seqA_metrics.csv"
            write_temporal_traces_csv(csv_path, traces)
            with csv_path.open() as handle:
                rows = list(csv.DictReader(handle))
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["frame"], "7")
        self.assertAlmostEqual(float(rows[0]["FCD"]), expected_fcd, places=6)
        self.assertAlmostEqual(float(rows[0]["HFTE"]), expected_hfte, places=6)
        self.assertAlmostEqual(float(rows[0]["FCDHair"]), expected_fcd_hair, places=6)
        self.assertAlmostEqual(float(rows[0]["HFTEHair"]), expected_hfte_hair, places=6)
        self.assertAlmostEqual(float(rows[0]["GateMean"]), float(edge_gate.mean()), places=6)
        self.assertAlmostEqual(float(rows[0]["GateHairMean"]), 1.0, places=6)
        self.assertAlmostEqual(float(rows[0]["Stress"]), stress, places=6)
        self.assertAlmostEqual(float(rows[0]["StressFCD"]), stress_fcd, places=6)
        self.assertAlmostEqual(float(rows[0]["StressHF"]), stress_hf, places=6)
        self.assertAlmostEqual(float(rows[0]["StressGate"]), stress_gate, places=6)
        self.assertAlmostEqual(float(rows[0]["EdgeTetherMean"]), tether_mean, places=6)
        self.assertAlmostEqual(float(rows[0]["EdgeTetherAbs"]), tether_abs, places=6)
        self.assertEqual(rows[0]["EdgeSpectralHF"], "")
        self.assertAlmostEqual(float(rows[0]["EdgeSpectralSuppression"]), spectral_suppression, places=6)
        self.assertAlmostEqual(float(rows[0]["EdgeTetherGain"]), tether_gain, places=6)
        self.assertAlmostEqual(float(rows[0]["SpectralBlendGain"]), spectral_gain, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureDelta"]), exposure_delta, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureDeltaFace"]), exposure_delta_face, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureGain"]), exposure_gain, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureGainFace"]), exposure_gain_face, places=6)
        self.assertAlmostEqual(float(rows[0]["FaceMaskRatio"]), face_ratio, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureDriftPre"]), exposure_drift_pre, places=6)
        self.assertAlmostEqual(float(rows[0]["ExposureDriftPost"]), exposure_drift_post, places=6)

        summary = acc.compute()
        self.assertAlmostEqual(summary["FCD_std"], 0.0, places=6)
        self.assertAlmostEqual(summary["FCD_p95"], expected_fcd, places=6)
        self.assertAlmostEqual(summary["FCD_burst_ratio"], 1.0, places=6)
        self.assertAlmostEqual(summary["HFTE_std"], 0.0, places=6)
        self.assertAlmostEqual(summary["HFTE_p95"], expected_hfte, places=6)
        self.assertAlmostEqual(summary["HFTE_burst_ratio"], 1.0, places=6)

    def test_temporal_traces_default_indices(self) -> None:
        acc = MetricsAccumulator()
        prev = np.zeros((2, 2), dtype=np.float32)
        flow = np.zeros((2, 2, 2), dtype=np.float32)
        for idx in range(2):
            current = np.full((2, 2), fill_value=float(idx + 1), dtype=np.float32)
            acc.update_temporal("seqB", current, prev, flow)
            prev = current

        traces = acc.temporal_traces("seqB")
        self.assertEqual(traces["frame"], [1, 2])

        with tempfile.TemporaryDirectory() as tmp_dir:
            csv_path = Path(tmp_dir) / "seqB" / "metrics.csv"
            write_temporal_traces_csv(csv_path, traces)
            self.assertTrue(csv_path.exists())
            with csv_path.open() as handle:
                rows = list(csv.DictReader(handle))
            frames = [int(row["frame"]) for row in rows]
            gate_means = [row["GateMean"] for row in rows]
            tether_means = [row["EdgeTetherMean"] for row in rows]
            fcd_hair = [row["FCDHair"] for row in rows]
            hfte_hair = [row["HFTEHair"] for row in rows]
            spectral_vals = [row["EdgeSpectralHF"] for row in rows]
            spectral_supp_vals = [row["EdgeSpectralSuppression"] for row in rows]
            stress_vals = [row["Stress"] for row in rows]
            stress_f_vals = [row["StressFCD"] for row in rows]
            stress_h_vals = [row["StressHF"] for row in rows]
            stress_g_vals = [row["StressGate"] for row in rows]
            exposure_vals = [row["ExposureDelta"] for row in rows]
            exposure_face_vals = [row["ExposureDeltaFace"] for row in rows]
            gain_vals = [row["ExposureGain"] for row in rows]
            gain_face_vals = [row["ExposureGainFace"] for row in rows]
            ratio_vals = [row["FaceMaskRatio"] for row in rows]
            tether_gain_vals = [row["EdgeTetherGain"] for row in rows]
            spectral_gain_vals = [row["SpectralBlendGain"] for row in rows]
            drift_pre_vals = [row["ExposureDriftPre"] for row in rows]
            drift_post_vals = [row["ExposureDriftPost"] for row in rows]
        self.assertEqual(frames, [1, 2])
        self.assertEqual(gate_means, ["", ""])
        self.assertEqual(tether_means, ["", ""])
        self.assertEqual(fcd_hair, ["", ""])
        self.assertEqual(hfte_hair, ["", ""])
        self.assertEqual(spectral_vals, ["", ""])
        self.assertEqual(spectral_supp_vals, ["", ""])
        self.assertEqual(stress_vals, ["", ""])
        self.assertEqual(stress_f_vals, ["", ""])
        self.assertEqual(stress_h_vals, ["", ""])
        self.assertEqual(stress_g_vals, ["", ""])
        self.assertEqual(exposure_vals, ["", ""])
        self.assertEqual(exposure_face_vals, ["", ""])
        self.assertEqual(gain_vals, ["", ""])
        self.assertEqual(gain_face_vals, ["", ""])
        self.assertEqual(ratio_vals, ["", ""])
        self.assertEqual(tether_gain_vals, ["", ""])
        self.assertEqual(spectral_gain_vals, ["", ""])
        self.assertEqual(drift_pre_vals, ["", ""])
        self.assertEqual(drift_post_vals, ["", ""])


if __name__ == "__main__":
    unittest.main()
