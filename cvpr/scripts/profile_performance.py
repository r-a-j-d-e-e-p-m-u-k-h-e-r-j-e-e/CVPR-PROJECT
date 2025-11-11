#!/usr/bin/env python3
"""Profile EC-TSS performance to identify bottlenecks."""
import sys
import time
from pathlib import Path
from typing import Dict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.matting_model import MattingModelConfig, create_matting_model
from src.stabilizer import TemporalStabilizer
from src.utils import detect_gpu_availability


class PerformanceProfiler:
    """Profile EC-TSS component performance."""

    def __init__(self):
        self.timings: Dict[str, list] = {}

    def time_operation(self, name: str, func, *args, **kwargs):
        """Time a single operation."""
        start = time.time()
        result = func(*args, **kwargs)
        elapsed = time.time() - start
        if name not in self.timings:
            self.timings[name] = []
        self.timings[name].append(elapsed)
        return result, elapsed

    def report(self):
        """Print timing report."""
        print("\n" + "=" * 70)
        print("EC-TSS PERFORMANCE PROFILE")
        print("=" * 70)
        total_time = 0
        for name, times in sorted(self.timings.items(), key=lambda x: -np.mean(x[1])):
            mean_time = np.mean(times)
            std_time = np.std(times)
            min_time = np.min(times)
            max_time = np.max(times)
            calls = len(times)
            total = np.sum(times)
            total_time += total

            print(f"\n{name}:")
            print(f"  Calls: {calls}")
            print(f"  Mean:  {mean_time*1000:.1f} ms ± {std_time*1000:.1f} ms")
            print(f"  Min:   {min_time*1000:.1f} ms")
            print(f"  Max:   {max_time*1000:.1f} ms")
            print(f"  Total: {total:.2f}s ({total/total_time*100:.1f}%)")

        print(f"\nTotal time: {total_time:.2f}s")
        print(f"FPS: {len(next(iter(self.timings.values())))/total_time:.2f}")
        print("=" * 70)


def profile_on_video(video_path: Path, model_path: Path, num_frames: int = 30):
    """Profile EC-TSS on a video."""
    print(f"Profiling on {num_frames} frames from {video_path}")

    profiler = PerformanceProfiler()

    # Load model
    providers = detect_gpu_availability()
    config = MattingModelConfig(model_path=model_path, providers=providers, input_size=(512, 512))
    model = create_matting_model("modnet", config)

    # Create stabilizer with optimized parameters
    stabilizer = TemporalStabilizer(
        enable_multiscale=True,
        fusion_alpha=0.85,
        ema_strength=0.90,
        flow_iterations=5,
        flow_levels=4,
        motion_gate_strength=0.4,
        occlusion_threshold=1.0,
        confidence_sigma=15.0,
    )

    # Open video
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"Could not open video: {video_path}")

    frame_count = 0
    while frame_count < num_frames:
        ret, frame = cap.read()
        if not ret:
            break

        # Profile matting
        matte, t_matting = profiler.time_operation(
            "1_Matting_Inference",
            model.predict,
            frame
        )

        # Profile stabilization (will internally time sub-components)
        if hasattr(stabilizer, '_profile_mode'):
            stabilizer._profile_mode = True

        matte_stable, t_stabilize = profiler.time_operation(
            "2_Total_Stabilization",
            stabilizer.stabilize,
            frame,
            matte
        )

        # Get sub-timings if available
        if hasattr(stabilizer, '_last_timings'):
            for component, timing in stabilizer._last_timings.items():
                profiler.timings[f"  2_{component}"] = profiler.timings.get(f"  2_{component}", [])
                profiler.timings[f"  2_{component}"].append(timing)

        frame_count += 1
        print(f"\rProcessed {frame_count}/{num_frames} frames", end="", flush=True)

    print()
    cap.release()

    profiler.report()

    # Provide optimization suggestions
    print("\nOPTIMIZATION SUGGESTIONS:")
    if "1_Matting_Inference" in profiler.timings:
        matting_time = np.mean(profiler.timings["1_Matting_Inference"])
        print(f"1. Matting inference: {matting_time*1000:.1f}ms")
        print("   → Use GPU acceleration (TensorRT) for 10x speedup")

    if "  2_optical_flow" in profiler.timings:
        flow_time = np.mean(profiler.timings["  2_optical_flow"])
        print(f"2. Optical flow: {flow_time*1000:.1f}ms")
        print("   → Use cv2.cuda optical flow for 100x speedup")

    print("\n" + "=" * 70)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Profile EC-TSS performance")
    parser.add_argument("video", type=Path, help="Input video")
    parser.add_argument("model", type=Path, help="Matting model path")
    parser.add_argument("--frames", type=int, default=30, help="Number of frames to profile")

    args = parser.parse_args()

    profile_on_video(args.video, args.model, args.frames)
