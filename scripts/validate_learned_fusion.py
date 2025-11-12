#!/usr/bin/env python3
"""Validation script for EC-TSS methods on held-out sequences.

Computes per-sequence, ground-truth-free temporal metrics (FCD, HFTE, EPR)
for Per-frame, EMA baselines, and the learned fusion (if checkpoint provided).
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
import torch
import torch.nn.functional as F

from cvpr.src.edge_utils import compute_edge_consistency_gate
from cvpr.src.learned_fusion import LearnedFusionNetwork, UncertaintyPredictor
from cvpr.src.matting_model import MattingModelConfig, create_matting_model
from cvpr.src.video_dataset import VideoMattingDataset, VideoSequence
from cvpr.src.flow_utils import compute_farneback_flow
from scripts.train_learned_fusion import (
    _bgr_to_gray,
    _normalize_frame,
    _convert_to_tensor,
    _warp_prev_to_curr,
    _warp_forward_flow_to_current,
    _compute_occlusion_from_consistency,
    _flow_magnitude,
)


@torch.no_grad()
def _sobel_grad(tensor: torch.Tensor) -> torch.Tensor:
    kernel_x = torch.tensor([[[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]], dtype=torch.float32, device=tensor.device).unsqueeze(0)
    kernel_y = torch.tensor([[[-1, -2, -1], [0, 0, 0], [1, 2, 1]]], dtype=torch.float32, device=tensor.device).unsqueeze(0)
    grad_x = F.conv2d(tensor, kernel_x, padding=1)
    grad_y = F.conv2d(tensor, kernel_y, padding=1)
    return torch.sqrt(grad_x ** 2 + grad_y ** 2 + 1e-6)


def _fcd_sequence(alphas: List[torch.Tensor], flows_bp: List[np.ndarray]) -> float:
    if len(alphas) < 2:
        return 0.0
    errs = []
    for t in range(1, len(alphas)):
        prev_warp = _warp_prev_to_curr(alphas[t - 1], flows_bp[t - 1])
        errs.append(torch.abs(alphas[t] - prev_warp).mean().item())
    return float(np.mean(errs))


def _hfte_sequence(alphas: List[torch.Tensor], flows_bp: List[np.ndarray]) -> float:
    if len(alphas) < 2:
        return 0.0
    mags = []
    for t in range(1, len(alphas)):
        prev_warp = _warp_prev_to_curr(alphas[t - 1], flows_bp[t - 1])
        residual = alphas[t] - prev_warp
        lap = cv2.Laplacian(residual.squeeze().cpu().numpy().astype(np.float32), cv2.CV_32F, ksize=3)
        mags.append(np.mean(np.abs(lap)))
    return float(np.mean(mags))


def _epr_sequence(perframe_alphas: List[torch.Tensor], fused_alphas: List[torch.Tensor]) -> float:
    numerator = denominator = 1e-6
    for perframe, fused in zip(perframe_alphas, fused_alphas):
        numerator += _sobel_grad(fused).sum().item()
        denominator += _sobel_grad(perframe).sum().item()
    return float(numerator / denominator)


def _run_method_on_sequence(
    sequence: VideoSequence,
    backbone,
    device: torch.device,
    method: str,
    fusion_net: Optional[LearnedFusionNetwork],
    uncertainty_net: Optional[UncertaintyPredictor],
) -> Optional[Dict[str, List]]:
    frames = list(sequence.iter_frames())
    if len(frames) < 2:
        return None

    alphas_perframe: List[torch.Tensor] = []
    alphas_out: List[torch.Tensor] = []
    flows_backward: List[np.ndarray] = []

    prev_output: Optional[torch.Tensor] = None

    for idx, sample in enumerate(frames):
        frame_norm = _normalize_frame(sample.image)
        frame_tensor = torch.from_numpy(frame_norm.transpose(2, 0, 1)).unsqueeze(0).to(device)

        alpha_pf_np = backbone.predict(sample.image).astype(np.float32)
        alpha_pf = _convert_to_tensor(alpha_pf_np).to(device)
        alphas_perframe.append(alpha_pf)

        if idx == 0:
            alphas_out.append(alpha_pf.clone())
            prev_output = alpha_pf.clone()
            continue

        prev_gray = _bgr_to_gray(frames[idx - 1].image)
        curr_gray = _bgr_to_gray(sample.image)
        flow_forward = compute_farneback_flow(prev_gray, curr_gray)
        flow_backward = compute_farneback_flow(curr_gray, prev_gray)
        flows_backward.append(flow_backward)

        if method == "perframe":
            alphas_out.append(alpha_pf)
            prev_output = alpha_pf
            continue

        prev_output = prev_output if prev_output is not None else alpha_pf
        prev_warp = _warp_prev_to_curr(prev_output, flow_backward)
        ema_factor = 0.9

        if method == "ema_unaligned":
            ema = ema_factor * prev_output + (1.0 - ema_factor) * alpha_pf
            output = ema
        elif method == "ema_aligned":
            ema = ema_factor * prev_warp + (1.0 - ema_factor) * alpha_pf
            output = ema
        elif method == "learned":
            if fusion_net is None or uncertainty_net is None:
                raise RuntimeError("Fusion checkpoint required for learned mode.")
            flow_mag = _flow_magnitude(flow_backward)
            occlusion = _compute_occlusion_from_consistency(flow_forward, flow_backward, device=device, threshold=1.5)
            edge_gate = compute_edge_consistency_gate(alpha_pf_np, prev_warp.squeeze().cpu().numpy(), curr_gray)
            hf_energy = np.abs(cv2.Laplacian(alpha_pf_np, cv2.CV_32F, ksize=3))
            if hf_energy.size:
                hf_energy = cv2.normalize(hf_energy, None, 0.0, 1.0, cv2.NORM_MINMAX)
            uncertainty = uncertainty_net(frame_tensor)

            fusion_weight = fusion_net(
                current=alpha_pf,
                warped=prev_warp,
                flow_mag=_convert_to_tensor(flow_mag).to(device),
                occlusion=_convert_to_tensor(occlusion).to(device),
                edge_gate=_convert_to_tensor(edge_gate).to(device),
                hf_energy=_convert_to_tensor(hf_energy).to(device),
                uncertainty=uncertainty.detach(),
            ).clamp_(1e-4, 1.0 - 1e-4)
            output = (fusion_weight * prev_warp + (1.0 - fusion_weight) * alpha_pf).clamp(0.0, 1.0)
        else:
            raise ValueError(f"Unsupported method {method}")

        alphas_out.append(output)
        prev_output = output

    if method != "perframe" and len(flows_backward) != len(alphas_out) - 1:
        flows_backward = flows_backward[: len(alphas_out) - 1]

    return {
        "alphas_perframe": alphas_perframe,
        "alphas_out": alphas_out,
        "flows_backward": flows_backward,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate EC-TSS pipelines on held-out sequences.")
    parser.add_argument("--dataset-root", type=Path, required=True, help="Root folder containing the dataset split.")
    parser.add_argument("--split-file", type=Path, required=True, help="Text file listing sequence names to evaluate.")
    parser.add_argument("--model-path", type=Path, required=True, help="ONNX backbone path (MODNet/RVM).")
    parser.add_argument("--model-type", type=str, default="modnet", choices=["modnet", "rvm"])
    parser.add_argument("--fusion-ckpt", type=Path, default=None, help="Trained learned fusion checkpoint.")
    parser.add_argument("--out-csv", type=Path, required=True, help="Where to write metrics CSV.")
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")

    backbone = create_matting_model(
        args.model_type,
        MattingModelConfig(
            model_path=args.model_path,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        ),
    )

    fusion_net: Optional[LearnedFusionNetwork] = None
    uncertainty_net: Optional[UncertaintyPredictor] = None
    methods = ["perframe", "ema_unaligned", "ema_aligned"]
    if args.fusion_ckpt:
        payload = torch.load(args.fusion_ckpt, map_location=device)
        fusion_net = LearnedFusionNetwork().to(device).eval()
        uncertainty_net = UncertaintyPredictor().to(device).eval()
        fusion_net.load_state_dict(payload["fusion_state"])
        uncertainty_net.load_state_dict(payload["uncertainty_state"])
        methods.append("learned")

    dataset = VideoMattingDataset.from_root(args.dataset_root, require_alpha=False)
    with args.split_file.open("r", encoding="utf-8") as handle:
        keep = {line.strip() for line in handle if line.strip()}
    sequences = [seq for seq in dataset.sequences if seq.name in keep]
    sequences.sort(key=lambda seq: seq.name)

    rows: List[Dict[str, float | str]] = []
    for sequence in sequences:
        per_method_outputs = {}
        for method in methods:
            result = _run_method_on_sequence(sequence, backbone, device, method, fusion_net, uncertainty_net)
            if result is not None:
                per_method_outputs[method] = result

        perframe_ref = per_method_outputs.get("perframe")
        if perframe_ref is None:
            continue

        for method, result in per_method_outputs.items():
            fcd = _fcd_sequence(result["alphas_out"], result["flows_backward"])
            hfte = _hfte_sequence(result["alphas_out"], result["flows_backward"])
            epr = _epr_sequence(perframe_ref["alphas_out"], result["alphas_out"])
            rows.append(
                {
                    "sequence": sequence.name,
                    "method": method,
                    "FCD": fcd,
                    "HFTE": hfte,
                    "EPR": epr,
                }
            )

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["sequence", "method", "FCD", "HFTE", "EPR"])
        writer.writeheader()
        writer.writerows(rows)

    summary = {}
    for method in methods:
        method_rows = [row for row in rows if row["method"] == method]
        summary[method] = {
            "FCD_mean": float(np.mean([row["FCD"] for row in method_rows] or [np.nan])),
            "HFTE_mean": float(np.mean([row["HFTE"] for row in method_rows] or [np.nan])),
            "EPR_mean": float(np.mean([row["EPR"] for row in method_rows] or [np.nan])),
        }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
