#!/usr/bin/env python3
"""Comprehensive temporal benchmark harness for EC-TSS.

This script evaluates multiple temporal stabilization strategies (per-frame,
EMA, EC-TSS, and ablations) on a video matting dataset with ground-truth
alphas. It reuses a single pass of base matting predictions for every method,
then runs Flow-Compensated Delta (FCD), High-Frequency Temporal Energy (HFTE),
and classical spatial metrics through ``MetricsAccumulator`` so each method is
directly comparable.

Features:
- Shared inference cache so all methods see identical per-frame mattes.
- Plug-and-play method registry (per-frame, EMA, EC-TSS, EC-TSS ablations).
- Automatic FCD/HFTE traces + CSV export per method/sequence.
- Optional matte dumps for qualitative inspection.

Outputs:
- Sequence-level CSV with spatial + temporal metrics per method.
- Summary CSV with dataset-wide averages.
- Optional temporal trace CSVs and stabilized matte frames.
"""
from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import cv2
import numpy as np
from tqdm import tqdm

from cvpr.src.dataset import MattingSample
from cvpr.src.flow_utils import compute_farneback_flow, compute_motion_edge_mask, compute_occlusion_mask
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.metrics import MetricsAccumulator, write_temporal_traces_csv
from cvpr.src.stabilizer import DEFAULT_OCCLUSION_THRESHOLD, TemporalStabilizer
from cvpr.src.video_dataset import VideoMattingDataset, VideoSequence


Array = np.ndarray


# ---------------------------------------------------------------------------
# Data containers
# ---------------------------------------------------------------------------

@dataclass
class SequenceAssets:
    """Precomputed assets for a single video sequence."""

    samples: List[MattingSample]
    mattes: List[Array]
    flows: List[Array]
    occlusions: List[Array]
    motions: List[Array]


@dataclass
class MethodSpec:
    """Metadata + factory for an evaluation method."""

    name: str
    label: str
    description: str
    factory: Callable[[], "MethodRunner"]


@dataclass
class MethodContext:
    """Runtime context for a registered method."""

    spec: MethodSpec
    runner: "MethodRunner"
    metrics: MetricsAccumulator = field(default_factory=MetricsAccumulator)
    rows: List[Dict[str, float]] = field(default_factory=list)
    summary: Mapping[str, float] | None = None


# ---------------------------------------------------------------------------
# Method implementations
# ---------------------------------------------------------------------------

class MethodRunner:
    """Base interface for temporal methods."""

    def __init__(self, name: str, label: str, description: str) -> None:
        self.name = name
        self.label = label
        self.description = description

    def reset(self) -> None:  # pragma: no cover - overridden by subclasses
        """Reset per-sequence state."""

    def process(self, sample: MattingSample, matte: Array) -> Tuple[Array, Dict[str, object]]:
        """Return the stabilized matte and optional telemetry for metrics."""
        return matte.astype(np.float32), {}


class PerFrameRunner(MethodRunner):
    """Identity baseline (no temporal stabilization)."""

    def process(self, sample: MattingSample, matte: Array) -> Tuple[Array, Dict[str, object]]:
        return matte.astype(np.float32), {}


class EMARunner(MethodRunner):
    """Simple exponential moving average baseline."""

    def __init__(
        self,
        name: str,
        label: str,
        description: str,
        decay: float,
    ) -> None:
        super().__init__(name, label, description)
        self.decay = float(np.clip(decay, 0.0, 1.0))
        self._ema: Optional[Array] = None

    def reset(self) -> None:
        self._ema = None

    def process(self, sample: MattingSample, matte: Array) -> Tuple[Array, Dict[str, object]]:
        matte_f = matte.astype(np.float32)
        if self._ema is None:
            self._ema = matte_f.copy()
        else:
            self._ema = self.decay * self._ema + (1.0 - self.decay) * matte_f
        return self._ema.copy(), {}


class TemporalStabilizerRunner(MethodRunner):
    """Wrapper around the EC-TSS stabilizer with telemetry exposure."""

    def __init__(
        self,
        name: str,
        label: str,
        description: str,
        stabilizer_kwargs: Optional[Dict[str, object]] = None,
    ) -> None:
        super().__init__(name, label, description)
        kwargs = stabilizer_kwargs or {}
        self.stabilizer = TemporalStabilizer(**kwargs)

    def reset(self) -> None:
        self.stabilizer.reset()

    def process(self, sample: MattingSample, matte: Array) -> Tuple[Array, Dict[str, object]]:
        matte_f = matte.astype(np.float32)
        stabilized = self.stabilizer.stabilize(sample.image, matte_f)
        state = self.stabilizer.state
        telemetry = {
            "edge_gate": state.last_edge_gate,
            "hf_energy_map": state.last_hf_energy_map if state.last_hf_energy_valid else None,
            "edge_tether_mean": state.last_edge_tether_mean,
            "edge_tether_abs": state.last_edge_tether_abs,
            "edge_spectral_energy": state.last_spectral_energy,
            "edge_spectral_suppression": state.last_spectral_suppression,
            "exposure_delta": state.last_exposure_delta_mean,
            "exposure_delta_face": state.last_exposure_delta_face,
            "exposure_gain": state.last_exposure_gain_mean,
            "exposure_gain_face": state.last_exposure_gain_face,
            "face_mask_ratio": state.last_face_mask_ratio,
            "exposure_drift_pre": state.last_exposure_drift_pre,
            "exposure_drift_post": state.last_exposure_drift_post,
            "controller_stress": state.last_temporal_edge_stress,
            "controller_stress_fcd": state.last_stress_fcd,
            "controller_stress_hf": state.last_stress_hf,
            "controller_stress_gate": state.last_stress_gate,
            "controller_edge_tether_gain": state.last_edge_tether_gain_applied,
            "controller_spectral_blend_gain": state.last_spectral_blend_gain_applied,
        }
        return stabilized, telemetry


# ---------------------------------------------------------------------------
# Benchmark runner
# ---------------------------------------------------------------------------

class BenchmarkRunner:
    """Coordinate dataset loading, inference caching, and per-method scoring."""

    def __init__(
        self,
        dataset: VideoMattingDataset,
        model_path: Path,
        backend: str,
        providers: Optional[Sequence[str]],
        method_specs: Dict[str, MethodSpec],
        results_csv: Optional[Path],
        summary_csv: Optional[Path],
        temporal_log_dir: Optional[Path],
        save_predictions: Optional[Path],
    ) -> None:
        self.dataset = dataset
        config = MattingModelConfig(model_path=model_path, providers=providers, input_size=(512, 512))
        self.model = create_matting_model(backend, config)
        self.method_contexts = {
            name: MethodContext(spec=spec, runner=spec.factory())
            for name, spec in method_specs.items()
        }
        self.results_csv = results_csv
        self.summary_csv = summary_csv
        self.temporal_log_dir = temporal_log_dir
        self.save_predictions = save_predictions
        self._prediction_dirs: Dict[Tuple[str, str], Path] = {}

        if self.save_predictions:
            self.save_predictions.mkdir(parents=True, exist_ok=True)
        if self.temporal_log_dir:
            self.temporal_log_dir.mkdir(parents=True, exist_ok=True)

    # --------------------------- public API ---------------------------------

    def run(self) -> None:
        """Run all registered methods over the dataset."""

        for sequence in tqdm(self.dataset, desc="Sequences", unit="seq"):
            assets = self._prepare_sequence(sequence)
            for context in self.method_contexts.values():
                row = self._evaluate_method_on_sequence(context, sequence.name, assets)
                context.rows.append(row)
                if self.temporal_log_dir:
                    traces = context.metrics.temporal_traces(sequence.name)
                    trace_path = (
                        self.temporal_log_dir
                        / context.spec.name
                        / sequence.name
                        / "temporal_metrics.csv"
                    )
                    write_temporal_traces_csv(trace_path, traces)

        for context in self.method_contexts.values():
            context.summary = context.metrics.compute()

        self._write_sequence_csv()
        self._write_summary_csv()
        self._print_summary_table()

    # -------------------------- internal helpers ----------------------------

    def _prepare_sequence(self, sequence: VideoSequence) -> SequenceAssets:
        """Run the base matting model + optical flow for a sequence once."""

        samples = list(sequence.iter_frames())
        mattes: List[Array] = []
        flows: List[Array] = []
        occlusions: List[Array] = []
        motions: List[Array] = []

        prev_gray: Optional[Array] = None
        for sample in tqdm(samples, desc=f"Infer {sequence.name}", unit="frame", leave=False):
            matte = self.model.predict(sample.image)
            mattes.append(matte.astype(np.float32))

            gray = cv2.cvtColor(sample.image, cv2.COLOR_BGR2GRAY)
            if prev_gray is not None:
                flow_forward = compute_farneback_flow(prev_gray, gray)
                flow_backward = compute_farneback_flow(gray, prev_gray)
                flows.append(flow_forward)
                occlusion = compute_occlusion_mask(flow_forward, flow_backward, DEFAULT_OCCLUSION_THRESHOLD)
                occlusions.append(occlusion)
                motion = compute_motion_edge_mask(flow_forward, gray)
                motions.append(motion)
            prev_gray = gray

        return SequenceAssets(
            samples=samples,
            mattes=mattes,
            flows=flows,
            occlusions=occlusions,
            motions=motions,
        )

    def _evaluate_method_on_sequence(
        self,
        context: MethodContext,
        sequence_name: str,
        assets: SequenceAssets,
    ) -> Dict[str, float]:
        runner = context.runner
        metrics = context.metrics
        runner.reset()

        spatial_sums = {"sad": 0.0, "conn": 0.0, "hf_trimap": 0.0, "mse": 0.0, "miou": 0.0}
        frame_count = 0
        prev_pred: Optional[Array] = None

        for idx, (sample, matte) in enumerate(zip(assets.samples, assets.mattes)):
            pred, telemetry = runner.process(sample, matte)
            frame_metrics = metrics.update(pred, sample.alpha)
            spatial_sums["sad"] += frame_metrics.sad
            spatial_sums["conn"] += frame_metrics.conn
            spatial_sums["hf_trimap"] += frame_metrics.hf_trimap
            spatial_sums["mse"] += frame_metrics.mse
            spatial_sums["miou"] += frame_metrics.miou
            frame_count += 1

            if prev_pred is not None:
                flow_forward = assets.flows[idx - 1]
                occlusion = assets.occlusions[idx - 1]
                motion = assets.motions[idx - 1]
                metrics.update_temporal(
                    sequence_id=sequence_name,
                    pred=pred,
                    prev_pred=prev_pred,
                    flow_forward=flow_forward,
                    occlusion=occlusion,
                    motion_mask=motion,
                    target=sample.alpha,
                    image=sample.image,
                    frame_index=idx,
                    edge_gate=telemetry.get("edge_gate"),
                    hf_energy_map=telemetry.get("hf_energy_map"),
                    edge_tether_mean=telemetry.get("edge_tether_mean"),
                    edge_tether_abs=telemetry.get("edge_tether_abs"),
                    edge_spectral_energy=telemetry.get("edge_spectral_energy"),
                    edge_spectral_suppression=telemetry.get("edge_spectral_suppression"),
                    exposure_delta=telemetry.get("exposure_delta"),
                    exposure_delta_face=telemetry.get("exposure_delta_face"),
                    exposure_gain=telemetry.get("exposure_gain"),
                    exposure_gain_face=telemetry.get("exposure_gain_face"),
                    face_mask_ratio=telemetry.get("face_mask_ratio"),
                    exposure_drift_pre=telemetry.get("exposure_drift_pre"),
                    exposure_drift_post=telemetry.get("exposure_drift_post"),
                    controller_stress=telemetry.get("controller_stress"),
                    controller_stress_fcd=telemetry.get("controller_stress_fcd"),
                    controller_stress_hf=telemetry.get("controller_stress_hf"),
                    controller_stress_gate=telemetry.get("controller_stress_gate"),
                    controller_edge_tether_gain=telemetry.get("controller_edge_tether_gain"),
                    controller_spectral_blend_gain=telemetry.get("controller_spectral_blend_gain"),
                )

            if self.save_predictions is not None:
                self._write_prediction(context.spec.name, sequence_name, idx, pred)

            prev_pred = pred

        seq_metrics = metrics.finalize_sequence(sequence_name)
        if frame_count:
            seq_row = {
                "method": context.spec.name,
                "label": context.spec.label,
                "sequence": sequence_name,
                "SAD": spatial_sums["sad"] / frame_count,
                "Conn": spatial_sums["conn"] / frame_count,
                "HF_Trimap": spatial_sums["hf_trimap"] / frame_count,
                "MSE": spatial_sums["mse"] / frame_count,
                "mIoU": spatial_sums["miou"] / frame_count,
            }
        else:
            seq_row = {
                "method": context.spec.name,
                "label": context.spec.label,
                "sequence": sequence_name,
                "SAD": float("nan"),
                "Conn": float("nan"),
                "HF_Trimap": float("nan"),
                "MSE": float("nan"),
                "mIoU": float("nan"),
            }

        seq_row.update(seq_metrics)
        return seq_row

    def _write_prediction(self, method: str, sequence: str, frame_idx: int, matte: Array) -> None:
        key = (method, sequence)
        directory = self._prediction_dirs.get(key)
        if directory is None:
            directory = self.save_predictions / method / sequence  # type: ignore[arg-type]
            directory.mkdir(parents=True, exist_ok=True)
            self._prediction_dirs[key] = directory
        matte_uint8 = (np.clip(matte, 0.0, 1.0) * 255).astype(np.uint8)
        path = directory / f"{frame_idx:05d}.png"
        cv2.imwrite(str(path), matte_uint8)

    def _write_sequence_csv(self) -> None:
        if not self.results_csv:
            return
        self.results_csv.parent.mkdir(parents=True, exist_ok=True)

        # Collect all possible fieldnames from actual data
        all_keys = set()
        for context in self.method_contexts.values():
            for row in context.rows:
                all_keys.update(row.keys())

        # Define required fields in order, then add any extra fields
        base_fieldnames = [
            "method",
            "label",
            "sequence",
            "SAD",
            "Conn",
            "HF_Trimap",
            "MSE",
            "mIoU",
            "FCD",
            "FCD_CI95",
            "FCD_std",
            "FCD_p95",
            "FCD_burst_ratio",
            "HFTE",
            "HFTE_std",
            "HFTE_p95",
            "HFTE_burst_ratio",
            "FCD_Hair",
            "HFTE_Hair",
            "HES",
        ]
        extra_fields = sorted(all_keys - set(base_fieldnames))
        fieldnames = base_fieldnames + extra_fields
        with self.results_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for context in self.method_contexts.values():
                for row in context.rows:
                    writer.writerow(row)

    def _write_summary_csv(self) -> None:
        if not self.summary_csv:
            return
        self.summary_csv.parent.mkdir(parents=True, exist_ok=True)
        fieldnames = [
            "method",
            "label",
            "SAD",
            "Conn",
            "HF_Trimap",
            "MSE",
            "mIoU",
            "FCD",
            "FCD_CI95",
            "FCD_std",
            "FCD_p95",
            "FCD_burst_ratio",
            "FCD_Hair",
            "HFTE",
            "HFTE_std",
            "HFTE_p95",
            "HFTE_burst_ratio",
            "HFTE_Hair",
            "HES",
        ]
        with self.summary_csv.open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=fieldnames)
            writer.writeheader()
            for context in self.method_contexts.values():
                summary = context.summary or {}
                writer.writerow(
                    {
                        "method": context.spec.name,
                        "label": context.spec.label,
                        "SAD": summary.get("SAD"),
                        "Conn": summary.get("Conn"),
                        "HF_Trimap": summary.get("HF_Trimap"),
                        "MSE": summary.get("MSE"),
                        "mIoU": summary.get("mIoU"),
                        "FCD": summary.get("FCD"),
                        "FCD_CI95": summary.get("FCD_CI95"),
                        "FCD_std": summary.get("FCD_std"),
                        "FCD_p95": summary.get("FCD_p95"),
                        "FCD_burst_ratio": summary.get("FCD_burst_ratio"),
                        "FCD_Hair": summary.get("FCD_Hair"),
                        "HFTE": summary.get("HFTE"),
                        "HFTE_std": summary.get("HFTE_std"),
                        "HFTE_p95": summary.get("HFTE_p95"),
                        "HFTE_burst_ratio": summary.get("HFTE_burst_ratio"),
                        "HFTE_Hair": summary.get("HFTE_Hair"),
                        "HES": summary.get("HES"),
                    }
                )

    def _print_summary_table(self) -> None:
        headers = [
            "Method",
            "SAD",
            "Conn",
            "HF_Trimap",
            "MSE",
            "mIoU",
            "FCD",
            "HFTE",
            "HES",
        ]
        print("\n" + "=" * 80)
        print("EC-TSS BENCHMARK SUMMARY")
        print("=" * 80)
        print(f"{headers[0]:<18}" + "".join(f"{h:>12}" for h in headers[1:]))
        print("-" * (18 + 12 * (len(headers) - 1)))

        def _fmt(value: Optional[float]) -> str:
            if value is None:
                return f"{'n/a':>12}"
            try:
                if np.isnan(value):
                    return f"{'nan':>12}"
            except TypeError:
                return f"{value:>12}"
            return f"{value:12.4f}"

        for context in self.method_contexts.values():
            summary = context.summary or {}
            row = [
                context.spec.label,
                summary.get("SAD"),
                summary.get("Conn"),
                summary.get("HF_Trimap"),
                summary.get("MSE"),
                summary.get("mIoU"),
                summary.get("FCD"),
                summary.get("HFTE"),
                summary.get("HES"),
            ]
            print(f"{row[0]:<18}" + "".join(_fmt(val) for val in row[1:]))
        print("=" * 80 + "\n")


# ---------------------------------------------------------------------------
# Method registry
# ---------------------------------------------------------------------------

def build_method_registry(stabilizer_kwargs: Optional[Dict[str, object]] = None) -> Dict[str, MethodSpec]:
    """Return the default method registry."""

    base_kwargs = dict(stabilizer_kwargs or {})

    def per_frame_factory() -> MethodRunner:
        return PerFrameRunner(
            name="per_frame",
            label="Per-frame",
            description="Raw matting predictions (no temporal smoothing)",
        )

    def ema_factory() -> MethodRunner:
        return EMARunner(
            name="ema",
            label="EMA-0.9",
            description="Exponential moving average with decay=0.9",
            decay=0.9,
        )

    def ectss_full_factory() -> MethodRunner:
        return TemporalStabilizerRunner(
            name="ectss",
            label="EC-TSS",
            description="Full stabilizer (histogram tether + edge gates + spectral filter)",
            stabilizer_kwargs=base_kwargs,
        )

    def ectss_no_hist_factory() -> MethodRunner:
        return TemporalStabilizerRunner(
            name="ectss_no_hist",
            label="EC-TSS (-hist)",
            description="Ablation without histogram/face-guided exposure matching",
            stabilizer_kwargs={
                **base_kwargs,
                "enable_histogram": False,
                "enable_face_prior": False,
            },
        )

    def ectss_no_spectral_factory() -> MethodRunner:
        return TemporalStabilizerRunner(
            name="ectss_no_spectral",
            label="EC-TSS (-spectral)",
            description="Ablation without edge-conditioned spectral suppression",
            stabilizer_kwargs={
                **base_kwargs,
                "enable_edge_spectral": False,
            },
        )

    return {
        "per_frame": MethodSpec("per_frame", "Per-frame", "Raw predictions", per_frame_factory),
        "ema": MethodSpec("ema", "EMA-0.9", "Simple EMA baseline", ema_factory),
        "ectss": MethodSpec(
            "ectss",
            "EC-TSS",
            "Full stabilizer",
            ectss_full_factory,
        ),
        "ectss_no_hist": MethodSpec(
            "ectss_no_hist",
            "EC-TSS (-hist)",
            "Disable histogram/face prior exposure tether",
            ectss_no_hist_factory,
        ),
        "ectss_no_spectral": MethodSpec(
            "ectss_no_spectral",
            "EC-TSS (-spectral)",
            "Disable edge spectral shimmer suppression",
            ectss_no_spectral_factory,
        ),
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark EC-TSS and baselines on video matting datasets.")
    parser.add_argument("dataset", type=Path, help="Dataset root containing per-sequence images/alpha subfolders.")
    parser.add_argument("model", type=Path, help="ONNX model path for the base matting network.")
    parser.add_argument("--backend", choices=["modnet", "rvm"], default="modnet", help="Matting model backend.")
    parser.add_argument("--providers", nargs="*", help="Optional ONNX Runtime provider override.")
    parser.add_argument(
        "--methods",
        nargs="+",
        choices=list(build_method_registry().keys()),
        default=["per_frame", "ema", "ectss"],
        help="Subset of methods to evaluate.",
    )
    parser.add_argument(
        "--results-csv",
        type=Path,
        default=Path("results/benchmark_sequences.csv"),
        help="Where to write per-sequence metrics.",
    )
    parser.add_argument(
        "--summary-csv",
        type=Path,
        default=Path("results/benchmark_summary.csv"),
        help="Where to write dataset-level averages.",
    )
    parser.add_argument(
        "--temporal-log-dir",
        type=Path,
        help="If set, dumps per-frame FCD/HFTE traces under this directory (method/sequence).",
    )
    parser.add_argument(
        "--save-predictions",
        type=Path,
        help="Optional directory to save stabilized mattes for every method.",
    )
    parser.set_defaults(enable_multiscale=True)
    parser.add_argument(
        "--disable-multiscale",
        dest="enable_multiscale",
        action="store_false",
        help="Disable Laplacian multi-scale fusion inside EC-TSS runners",
    )
    parser.add_argument(
        "--multiscale-levels",
        type=int,
        default=3,
        help="Number of pyramid levels for multi-scale fusion (default: 3)",
    )
    parser.add_argument(
        "--multiscale-coarse-alpha",
        type=float,
        default=0.90,
        help="Fusion weight at the coarsest pyramid level (default: 0.90)",
    )
    parser.add_argument(
        "--multiscale-fine-alpha",
        type=float,
        default=0.70,
        help="Fusion weight at the finest pyramid level (default: 0.70)",
    )
    parser.add_argument(
        "--enable-learned-fusion",
        action="store_true",
        help="Enable learned adaptive fusion for EC-TSS runners (requires PyTorch)",
    )
    parser.add_argument(
        "--learned-fusion-device",
        default="cuda",
        help="Device for learned fusion/uncertainty modules (default: cuda)",
    )
    parser.add_argument(
        "--learned-fusion-weights",
        type=Path,
        help="Optional path to learned fusion weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-uncertainty-weights",
        type=Path,
        help="Optional path to learned uncertainty weights (.pt/.pth)",
    )
    parser.add_argument(
        "--learned-fusion-uncertainty-weight",
        type=float,
        default=0.3,
        help="Scale applied to learned uncertainty priors (default: 0.3)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    stabilizer_kwargs = {
        "enable_multiscale": args.enable_multiscale,
        "multiscale_levels": args.multiscale_levels,
        "multiscale_coarse_alpha": args.multiscale_coarse_alpha,
        "multiscale_fine_alpha": args.multiscale_fine_alpha,
        "enable_learned_fusion": args.enable_learned_fusion,
        "learned_fusion_device": args.learned_fusion_device,
        "learned_fusion_weights": args.learned_fusion_weights,
        "learned_uncertainty_weights": args.learned_uncertainty_weights,
        "learned_fusion_uncertainty_weight": args.learned_fusion_uncertainty_weight,
    }
    registry = build_method_registry(stabilizer_kwargs)
    missing = [name for name in args.methods if name not in registry]
    if missing:
        raise SystemExit(f"Unknown methods requested: {', '.join(missing)}")
    ordered_specs = {name: registry[name] for name in args.methods}

    dataset = VideoMattingDataset.from_root(args.dataset)
    runner = BenchmarkRunner(
        dataset=dataset,
        model_path=args.model,
        backend=args.backend,
        providers=args.providers,
        method_specs=ordered_specs,
        results_csv=args.results_csv,
        summary_csv=args.summary_csv,
        temporal_log_dir=args.temporal_log_dir,
        save_predictions=args.save_predictions,
    )
    runner.run()


if __name__ == "__main__":
    main()
