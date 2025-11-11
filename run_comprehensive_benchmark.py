#!/usr/bin/env python3
"""
Comprehensive benchmark comparing EC-TSS with baselines.
Generates CSV results with all metrics (FCD, HFTE, HES, SAD, MSE, etc.)
"""
import argparse
import os
import subprocess
from pathlib import Path
import pandas as pd

try:
    # Local import so dataset validation runs before long benchmarks.
    from scripts.check_dataset_integrity import (
        SUPPORTED_EXTS as DATASET_FRAME_EXTS,
        run_checks as validate_dataset,
    )
except ImportError:  # pragma: no cover - safety net if script moves.
    validate_dataset = None
    DATASET_FRAME_EXTS = (".png", ".jpg", ".jpeg")

BASE_DIR = Path("/home/rajdeepmukherjee/CLAUDE/CVPR-claude")


def run_command(cmd, desc, *, env=None, cwd=BASE_DIR):
    """Run a command and return success status."""
    print(f"\n{'='*80}")
    print(f"Running: {desc}")
    print(f"Command: {' '.join(str(c) for c in cmd)}")
    print(f"{'='*80}\n")

    try:
        result = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            cwd=str(cwd),
            env=env,
        )
        print(result.stdout)
        if result.stderr:
            print("STDERR:", result.stderr)
        return result.returncode
    except subprocess.CalledProcessError as e:
        print(f"ERROR: {desc} failed!")
        print(f"Return code: {e.returncode}")
        print(f"STDOUT: {e.stdout}")
        print(f"STDERR: {e.stderr}")
        return e.returncode

def parse_args():
    parser = argparse.ArgumentParser(
        description="Run EC-TSS comprehensive benchmark suite."
    )
    base = BASE_DIR
    parser.add_argument(
        "--dataset",
        type=Path,
        default=base / "datasets/rvm_benchmark",
        help="Path to benchmark dataset root",
    )
    parser.add_argument(
        "--modnet",
        type=Path,
        default=base / "cvpr/models/modnet.onnx",
        help="Path to MODNet weights (.onnx)",
    )
    parser.add_argument(
        "--rvm",
        type=Path,
        default=base / "cvpr/models/rvm_mobilenetv3_fp32.onnx",
        help="Path to RVM weights (.onnx)",
    )
    parser.add_argument(
        "--python",
        type=Path,
        default=base / "env/bin/python3",
        help="Python executable to use for running benchmarks",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=base / "results",
        help="Directory where CSV outputs will be stored",
    )
    parser.add_argument(
        "--image-dir-name",
        type=str,
        default="images",
        help="Subdirectory containing RGB frames for dataset validation.",
    )
    parser.add_argument(
        "--alpha-dir-name",
        type=str,
        default="alpha",
        help="Subdirectory containing alpha mattes; set empty to skip alpha checks.",
    )
    parser.add_argument(
        "--skip-dataset-check",
        action="store_true",
        help="Skip dataset integrity validation (not recommended).",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    results_dir = args.results_dir
    results_dir.mkdir(parents=True, exist_ok=True)

    dataset = str(args.dataset.resolve())
    modnet = str(args.modnet.resolve())
    rvm = str(args.rvm.resolve())
    python = str(args.python.resolve())

    if not args.skip_dataset_check:
        if validate_dataset is None:
            raise RuntimeError(
                "scripts.check_dataset_integrity module is unavailable; rerun from project root "
                "or install the project as a package, or pass --skip-dataset-check to override."
            )
        alpha_dir = args.alpha_dir_name or None
        print("\n[preflight] Running dataset integrity validation...")
        payload = validate_dataset(
            dataset_root=Path(dataset),
            image_dir=args.image_dir_name,
            alpha_dir=alpha_dir,
            extensions=tuple(ext.lower() for ext in DATASET_FRAME_EXTS),
        )
        invalid = payload["sequences_invalid"]
        print(
            f"[preflight] Dataset check: {payload['sequences_valid']} / {payload['sequences_scanned']} "
            "sequences ready"
        )
        if invalid:
            raise SystemExit(
                f"[preflight] Dataset integrity check failed for {invalid} sequences. "
                "Fix the dataset or rerun with --skip-dataset-check if you really want to proceed."
            )

    benchmarks = [
        # MODNet baselines
        {
            "name": "MODNet Per-Frame (Baseline)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, modnet,
                "--backend", "modnet",
                "--results-csv", str(results_dir / "modnet_perframe.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
        {
            "name": "MODNet with EC-TSS (Single-scale EMA)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, modnet,
                "--backend", "modnet",
                "--use-stabilizer",
                "--disable-multiscale",
                "--results-csv", str(results_dir / "modnet_ectss_singlescale.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
        {
            "name": "MODNet with EC-TSS (Full Multi-scale)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, modnet,
                "--backend", "modnet",
                "--use-stabilizer",
                "--results-csv", str(results_dir / "modnet_ectss_full.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
        {
            "name": "MODNet with EC-TSS (No Histogram)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, modnet,
                "--backend", "modnet",
                "--use-stabilizer",
                "--disable-histogram",
                "--results-csv", str(results_dir / "modnet_ectss_no_histogram.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
        # RVM baselines
        {
            "name": "RVM Per-Frame (Baseline)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, rvm,
                "--backend", "rvm",
                "--results-csv", str(results_dir / "rvm_perframe.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
        {
            "name": "RVM with EC-TSS (Full)",
            "cmd": [
                python, "cvpr/scripts/evaluate_video.py",
                dataset, rvm,
                "--backend", "rvm",
                "--use-stabilizer",
                "--results-csv", str(results_dir / "rvm_ectss_full.csv")
            ],
            "env": {"PYTHONPATH": "/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr"}
        },
    ]

    results = []
    for i, benchmark in enumerate(benchmarks, 1):
        print(f"\n\n{'#'*80}")
        print(f"# Benchmark {i}/{len(benchmarks)}: {benchmark['name']}")
        print(f"{'#'*80}")

        # Update environment
        env = os.environ.copy()
        env.update(benchmark.get("env", {}))

        returncode = run_command(
            benchmark["cmd"],
            benchmark["name"],
            env=env,
            cwd=BASE_DIR,
        )

        success = returncode == 0
        results.append({
            "benchmark": benchmark["name"],
            "success": success,
            "returncode": returncode
        })

        if not success:
            print(f"\n⚠️  {benchmark['name']} FAILED (return code: {returncode})")
        else:
            print(f"\n✓ {benchmark['name']} COMPLETED")

    # Summary
    print(f"\n\n{'='*80}")
    print("BENCHMARK SUMMARY")
    print(f"{'='*80}")

    for r in results:
        status = "✓ PASS" if r["success"] else "✗ FAIL"
        print(f"{status:8} {r['benchmark']}")

    # Combine all results
    print(f"\n\n{'='*80}")
    print("COMBINING RESULTS")
    print(f"{'='*80}\n")

    all_results = []
    for benchmark in benchmarks:
        csv_path = None
        for part in benchmark["cmd"]:
            if str(part).endswith(".csv"):
                csv_path = Path(part)
                break

        if csv_path and csv_path.exists():
            df = pd.read_csv(csv_path)
            df["method"] = benchmark["name"]
            all_results.append(df)
            print(f"Loaded {len(df)} sequences from {csv_path.name}")

    if all_results:
        combined = pd.concat(all_results, ignore_index=True)
        output_path = results_dir / "comprehensive_benchmark_results.csv"
        combined.to_csv(output_path, index=False)
        print(f"\n✓ Combined results saved to: {output_path}")

        # Print summary statistics
        print(f"\n{'='*80}")
        print("AGGREGATE METRICS (Mean ± Std)")
        print(f"{'='*80}\n")

        metrics = ["FCD", "HFTE", "HES", "SAD", "MSE", "mIoU"]
        summary = combined.groupby("method")[metrics].agg(["mean", "std"])
        print(summary.to_string())

        # Save summary
        summary_path = results_dir / "benchmark_summary.csv"
        summary.to_csv(summary_path)
        print(f"\n✓ Summary statistics saved to: {summary_path}")
    else:
        print("\n⚠️  No results to combine")

    print("\n" + "="*80)
    print("COMPREHENSIVE BENCHMARK COMPLETE!")
    print("="*80)

if __name__ == "__main__":
    main()
