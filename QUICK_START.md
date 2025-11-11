# EC-TSS Quick Start Guide

## 🚀 ONE-TIME SETUP

### Enable GPU (Recommended - 10x speedup):
```bash
cd /home/rajdeepmukherjee/CLAUDE/CVPR-claude
bash install_cuda.sh
source ~/.bashrc
```

---

## 📹 PROCESS VIDEOS

### Standard Processing (with all improvements):
```bash
cd /home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr

/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 scripts/demo_depth_matting.py \
    ../vid.mp4 \
    models/modnet.onnx \
    ../output.mp4
```

### With Matte Cleaning (reduces background noise):
```bash
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 scripts/demo_depth_matting.py \
    ../vid.mp4 \
    models/modnet.onnx \
    ../output_clean.mp4 \
    --clean-matte
```

### With Depth Visualization:
```bash
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 scripts/demo_depth_matting.py \
    ../vid.mp4 \
    models/modnet.onnx \
    ../output_depth.mp4 \
    --enable-depth \
    --show-depth
```

---

## 🔬 PROFILING & TESTING

### Profile Performance:
```bash
cd /home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr

/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 scripts/profile_performance.py \
    ../vid.mp4 \
    models/modnet.onnx \
    --frames 30
```

### Create Test Clip (for faster iteration):
```bash
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 scripts/create_test_clip.py \
    ../vid.mp4 \
    10
# Creates vid_test_10s.mp4 with first 10 seconds
```

### Check GPU Status:
```bash
/home/rajdeepmukherjee/CLAUDE/CVPR-claude/env/bin/python3 -c \
    "import onnxruntime; print(onnxruntime.get_available_providers())"

# Should show: ['TensorrtExecutionProvider', 'CUDAExecutionProvider', 'CPUExecutionProvider']
```

---

## 📈 TEMPORAL BENCHMARK

Use the optimized benchmark runner in the repo root to gather FCD/HFTE metrics.

### Discover which sequences will run (no model load)
```bash
cd /home/rajdeepmukherjee/CLAUDE/CVPR-claude

python run_temporal_benchmark.py \
    --dataset datasets/video_benchmark_generated \
    --list-sequences
# Prints the filtered sequence names (plus frame counts/totals) and exits immediately.
# Pair with --summary-output results/temporal_list_summary.json to persist the roster + selector metadata (mode is recorded as "list") and add --console-report-output results/temporal_list_console.txt (or just pass --auto-console-report-output to derive results/<run_id>_console.txt automatically) so dry-run sweeps archive the same console transcript without scraping stdout.
# Summary/manifest JSON now also emit "console_report_output" so automations know exactly which transcript file was written (manual or derived), and you can simply pass --auto-manifest-output when you also want the manifest JSON saved beside the summary without hard-coding a filename.
```

### Smoke-sample a subset for faster iteration
```bash
python run_temporal_benchmark.py \
    --dataset datasets/video_benchmark_generated \
    --list-sequences \
    --sequence-sample-count 3 \
    --sequence-sample-seed 123
# Deterministically selects 3 sequences before either listing or benchmarking.
# (Legacy --sample-count/--sample-seed still work; the new names match quick_benchmark.py.)
# Include --summary-output / --console-report-output (or --auto-console-report-output if you want the path derived automatically) to capture the deterministic roster transcript alongside the selector inputs for automation—the summary/manifest artifacts echo the final console path via "console_report_output". Add --auto-manifest-output whenever you just want the JSON manifest written next to the summary (or results/<run_id>_manifest.json when no summary is given) without specifying --manifest-output explicitly.
```

### Curate the roster via manifests/patterns/exclusions
```bash
python run_temporal_benchmark.py \
    --dataset datasets/video_benchmark_generated \
    --sequence-manifest configs/videomatting108_curated.txt \
    --sequence-patterns 'vid_test_*' 'broll_*' \
    --sequence-exclude 'vid_test_flaky*' \
    --sequence-sample-count 5 \
    --sequence-sample-seed 42 \
    --list-sequences
# Priority order: --all-sequences → --sequence-manifest → --sequence-patterns/--sequence-names.
# Exclusions always run after selection; sampling trims the final roster deterministically.
# quick_benchmark.py supports the exact same flags so both harnesses share the ergonomics.
```

### Execute the benchmark after checking the roster
```bash
python run_temporal_benchmark.py \
    --dataset datasets/video_benchmark_generated \
    --max-frames 50 \
    --backend modnet \
    --output results/temporal.csv \
    --summary-output results/temporal_summary.json
# Add --append --run-id <tag> to accumulate sweeps without overwriting files.
# Add --cpu-only if you want to bypass CUDA during smoke tests.
# Add --min-frames 10 to enforce a stricter minimum before computing temporal deltas.
# Add --fail-on-skip so CI alerts surface immediately when any sequence was skipped (exits with status 2).
# Add --fail-on-skip-reasons insufficient_frames no_metrics to fail only for specific skip reasons
# (values are case-insensitive; valid options: insufficient_frames, no_metrics, unknown; implies fail-on-skip).
# Passing both flags is fine—the reason filters still narrow the guard so only the listed skips exit the run.
# Add --console-report-output results/latest_console.txt to persist the aggregate/per-method log for notifications.
# Summary/manifest JSON now also expose `console_report_lines` so alerting can reuse the same text even without writing a separate file.
# The console summary text now always states whether the fail-on-skip guard fired (or stayed idle) so Slack/email mirrors the exit status.
# Every per-sequence row and aggregate now includes the 95th-percentile tail (`FCD_p95`/`HFTE_p95`) plus a burst ratio (`tail / mean`) so we can prove EC-TSS knocks down worst-case shimmer spikes instead of just the mean. Quick-schema CSVs emit the same columns, letting manifest-attached audits track hairline flicker bursts without reprocessing the raw frame pairs.
# The analyzer console/CSV exports now include `TailGain%`, a composite score that averages the sign-corrected percent deltas for `FCD_p95`, `HFTE_p95`, and both burst ratios so we can rank methods by how much headroom they buy on extreme shimmer spikes instead of eyeballing four separate columns.
# Edge-consistent shimmer is now first-class too: `run_temporal_benchmark.py` emits EdgeFCD/EdgeHFTE means, p95s, and burst ratios, and the analyzer ingests them so every JSON/CSV/console table surfaces edge-specific deltas alongside the global metrics.
# Use the new analyzer guards (`--tail-alert-edgefcd-threshold`, `--tail-alert-edgehfte-threshold`) to raise tamper-evident alerts whenever EC-TSS regresses along matte boundaries; the structured tail report lists both the global and edge-weighted violations so tuning can focus on hairlines.
```

#### Example `results/temporal_summary.json`
Use the summary artifact to sanity-check which providers, sampling knobs, the min/max frame gates (including the new `min_frames_required` threshold), per-sequence runtime/throughput (the `sequence_runtimes` array is alphabetized by sequence—with start/end timestamps used as deterministic tie-breakers—so diff-based automation stays stable even if sampling shuffles execution order, and the manifest bootstrap now seeds the same roster (empty) so subscribers can rely on the schema before any sequence finishes), the `sequence_stats` roster (also alphabetized by sequence name with frame-count and planned-frame tie-breakers so the plan overview in the summary/manifest no longer churns when random sampling changes execution order, and the manifest bootstrap now emits the same plan immediately so subscribers can diff the schedule before any processing starts), **per-sequence metric rows (mirrors the CSV, including human-friendly `method_label` fields and the exact `min_frames_required` gate used for the run, and the JSON summary/manifest now alphabetize those rows by sequence + method so diff-based automation stays deterministic even when sampling executes clips in varying orders, and the new `per_sequence_rows_limit` field surfaces the `--limit-per-sequence-json` cap that produced the included/truncated counts)**, git provenance, aggregate metrics (the aggregate tables/JSON sections are now alphabetized by method name so diff-based automation doesn’t reorder when sequences finish in varying orders, and the manifest bootstrap now seeds the `aggregate_rows`/`aggregate_summary` placeholders so subscribers can bind to those keys immediately while the closing manifest fills them with real stats), run timing data (duration plus `overall_throughput_fps`), and the exact emission timestamps (`generated_at` for the summary; `timestamp` for every manifest write) so automation can treat those fields as reliable update markers instead of run-start placeholders, the skip metadata (`skipped_sequences` entries now surface `frames_planned` + `frames_available` and are alphabetized for deterministic diffs, and the manifest bootstrap now seeds the same array (empty) so automation can rely on its schema even before the run finishes, the `skip_reason_counts` histogram, per-reason ratios via `skip_reason_rates`, explicit sequence counters via `processed_sequences`/`skipped_sequence_count` plus the derived `skip_rate` ratio and the new `processed_sequence_rate` so coverage math doesn’t need to be recomputed downstream, **and every coverage metric now ships with a `_percent` companion (for example `skip_rate_percent`, `processed_sequence_rate_percent`, `skipped_planned_frame_rate_percent`) so automation can ingest the same 0–100 values shown in the console without multiplying by 100**, the derived `processed_frame_rate` so you immediately know how much of the planned frame budget actually executed, the new `processed_available_frame_rate` pair so you can see how much of the raw footage (total available frames) actually ran, the total `skipped_frame_count` so you know how many frames never contributed metrics, the derived `skipped_frame_rate` so you immediately see what percentage of your planned frames never ran, the new `skipped_planned_frame_count`/`skipped_planned_frame_rate` pair so you can tell how much of the frame budget was tied to sequences that never cleared the gates, the brand-new `skipped_available_frame_count`/`skipped_available_frame_rate` pair so you can quantify how much raw footage (regardless of planning) belonged to sequences that were skipped, **the `skip_reason_frame_counts` map so you can see how many frames each reason left on the floor without rebuilding that histogram downstream, the companion `skip_reason_frame_rates` map that normalizes those frame totals against the planned-frame budget, the `skip_reason_available_frame_counts` map plus the normalized `skip_reason_available_frame_rates` / `skip_reason_skipped_available_frame_rates` entries so you can instantly gauge how much real footage each reason sidelined (and each reason’s share of the skipped-available budget), the new `skip_reason_planned_frame_counts` / `skip_reason_planned_frame_rates` / `skip_reason_skipped_planned_frame_rates` trio so you can quantify each reason’s share of the planned budget and of the skipped plan without recomputing it, the new `skip_reason_skipped_sequence_rates` / `skip_reason_skipped_frame_rates` maps so you can tell which reasons dominated the skips without recomputing ratios, the fresh `skip_reason_sequences` map that lists the exact sequences per reason without re-grouping the raw list and now sorts those rosters alphabetically for stable diffs, the companion `skip_reason_sequence_details` map that includes the attempted/planned/available frame counts plus enforcement threshold for every skipped clip per reason and is likewise sorted by sequence, and the consolidated `skip_reason_breakdown` object that bundles the counts/rates/rosters/details into a single per-reason payload for automation while mirroring `_percent` companions for every rate so you can diff the JSON directly against the console percentages**), **and every `skip_reason_*_rates` map now mirrors the console output with a `_percent` sibling (`skip_reason_rates_percent`, `skip_reason_frame_rates_percent`, `skip_reason_available_frame_rates_percent`, `skip_reason_planned_frame_rates_percent`, `skip_reason_skipped_sequence_rates_percent`, `skip_reason_skipped_frame_rates_percent`, `skip_reason_skipped_available_frame_rates_percent`, `skip_reason_skipped_planned_frame_rates_percent`) so ingestion no longer needs to multiply those values by 100**, the captured console summary (`console_report_lines`) that powers Slack/email notifications, **and now the fail-fast knobs** (`fail_on_skip`, the optional `fail_on_skip_reasons` filter, plus `fail_on_skip_triggered` & its companion `fail_on_skip_triggered_reasons`) so automation knows whether a non-zero exit was intentional and which reason(s) tripped it. Every manifest write (bootstrap/list/empty/completion) now pre-seeds those guard-status fields as `false`/`[]`, so subscribers never have to special-case missing keys while waiting for the final summary. Those same bootstraps also set placeholders for `frames_processed`, `duration_seconds`, `overall_throughput_fps`, the `per_sequence_rows` roster plus its `per_sequence_rows_total` / `per_sequence_rows_included` / `per_sequence_rows_truncated` counters, the `method_extremes` block, the `aggregate_rows`/`aggregate_summary` placeholders, and the `console_report_lines` array so automation can bind to the final schema from the first manifest emit. The CLI normalizes these reason filters (case-insensitive, spaces/hyphens tolerated) and now errors early if you pass an unknown value so mis-typed guards can’t silently no-op—stick to `insufficient_frames`, `no_metrics`, or `unknown`. If you pass both `--fail-on-skip` and `--fail-on-skip-reasons`, the filters still narrow the guard so the run only exits when the listed reasons appear (handy for shared launch aliases that always include `--fail-on-skip`). The console skip-reason block mirrors the artifacts by printing up to five per-reason sequence entries (with attempted/planned/min thresholds) so you can triage directly from stdout, and it now adds both the per-reason planned-frame and available-frame impact so you know whether the misses were statistically meaningful across the plan and the raw footage. When payload size is a concern, pass `--limit-per-sequence-json N` (set `0` to omit rows) to cap how many per-sequence entries flow into the JSON artifacts.
```json
{
  "generated_at": "2024-05-20T12:34:56Z",
  "benchmark_started_at": "2024-05-20T12:34:10",
  "benchmark_completed_at": "2024-05-20T12:35:15",
  "duration_seconds": 65.2,
  "run_id": "modnet-latest",
  "notes": "smoke-test",
  "dataset": "datasets/video_benchmark_generated",
  "model": "cvpr/models/modnet.onnx",
  "backend": "modnet",
  "output_csv": "results/temporal.csv",
  "cpu_only": false,
  "fail_on_skip": true,
  "fail_on_skip_reasons": ["insufficient_frames"],
  "fail_on_skip_triggered": true,
  "fail_on_skip_triggered_reasons": ["insufficient_frames"],
  "providers": [
    "CUDAExecutionProvider",
    "CPUExecutionProvider"
  ],
  "allow_missing_alpha": false,
  "image_dir": "images",
  "alpha_dir": "alpha",
  "input_size": [512, 512],
  "max_frames": 50,
  "min_frames_required": 2,
  "requested_sequences": [],
  "versions": {
    "python": "3.10.12",
    "numpy": "1.26.4",
    "opencv": "4.9.0",
    "onnxruntime": "1.17.0",
    "torch": "2.1.2",
    "git_commit": "1a2b3c4d5e6f7890abcdef1234567890abcdef12",
    "git_branch": "main",
    "git_describe": "v1.4.0-3-g1a2b3c4",
    "git_dirty": false
  },
  "sequence_count": 3,
  "processed_sequences": 2,
  "skipped_sequence_count": 1,
  "processed_sequence_rate": 0.6666666666666666,
  "processed_sequence_rate_percent": 66.66666666666666,
  "skip_rate": 0.3333333333333333,
  "skip_rate_percent": 33.33333333333333,
  "processed_frame_rate": 1.0,
  "processed_frame_rate_percent": 100.0,
  "processed_available_frame_rate": 0.5,
  "processed_available_frame_rate_percent": 50.0,
  "skipped_frame_count": 1,
  "skipped_frame_rate": 0.009523809523809525,
  "skipped_frame_rate_percent": 0.9523809523809526,
  "skipped_available_frame_count": 1,
  "skipped_available_frame_rate": 0.004761904761904762,
  "skipped_available_frame_rate_percent": 0.47619047619047616,
  "skipped_planned_frame_count": 1,
  "skipped_planned_frame_rate": 0.009523809523809525,
  "skipped_planned_frame_rate_percent": 0.9523809523809526,
  "frame_limit": 50,
  "ema_decay": 0.9,
  "sample_count": 1,
  "sample_seed": 5,
  "total_available_frames": 210,
  "total_planned_frames": 105,
  "frames_processed": 105,
  "overall_throughput_fps": 1.61,
  "sequence_stats": [
    {"name": "desk_demo", "frame_count": 120, "planned_frames": 60},
    {"name": "walkthrough", "frame_count": 90, "planned_frames": 45},
    {"name": "single_frame_clip", "frame_count": 1, "planned_frames": 1}
  ],
  "sequence_runtimes": [
    {
      "sequence": "desk_demo",
      "sequence_started_at": "2024-05-20T12:34:11",
      "sequence_completed_at": "2024-05-20T12:34:45",
      "duration_seconds": 34.2,
      "frames_available": 120,
      "frames_planned": 60,
      "frames_processed": 60,
      "throughput_fps": 1.75,
      "skipped": false,
      "reason": null,
      "min_frames_required": 2
    },
    {
      "sequence": "walkthrough",
      "sequence_started_at": "2024-05-20T12:34:45",
      "sequence_completed_at": "2024-05-20T12:35:05",
      "duration_seconds": 20.4,
      "frames_available": 90,
      "frames_planned": 45,
      "frames_processed": 45,
      "throughput_fps": 2.21,
      "skipped": false,
      "reason": null,
      "min_frames_required": 2
    },
    {
      "sequence": "single_frame_clip",
      "sequence_started_at": "2024-05-20T12:35:05",
      "sequence_completed_at": "2024-05-20T12:35:06",
      "duration_seconds": 0.8,
      "frames_available": 1,
      "frames_planned": 1,
      "frames_processed": 1,
      "throughput_fps": null,
      "skipped": true,
      "reason": "insufficient_frames",
      "min_frames_required": 2
    }
  ],
  "per_sequence_rows_total": 6,
  "per_sequence_rows_included": 6,
  "per_sequence_rows_truncated": false,
  "per_sequence_rows": [
    {
      "run_id": "modnet-latest",
      "notes": "smoke-test",
      "backend": "modnet",
      "providers": "CUDAExecutionProvider",
      "dataset": "datasets/video_benchmark_generated",
      "sequence_count": 2,
      "frame_limit": 50,
      "ema_decay": 0.9,
      "sample_count": 1,
      "sample_seed": 5,
      "min_frames_required": 2,
      "sequence": "desk_demo",
      "method": "per_frame",
      "method_label": "Per-Frame",
      "FCD_mean": 0.015,
      "FCD_std": 0.004,
      "HFTE_mean": 0.042,
      "HFTE_std": 0.005,
      "frames": 60,
      "deltas": 59
    }
  ],
  "method_extremes": {
    "per_frame": {
      "lowest_fcd": {
        "sequence": "desk_demo",
        "method": "per_frame",
        "FCD_mean": 0.015,
        "HFTE_mean": 0.042,
        "frames": 60,
        "deltas": 59
      },
      "highest_fcd": {
        "sequence": "walkthrough",
        "method": "per_frame",
        "FCD_mean": 0.028,
        "HFTE_mean": 0.061,
        "frames": 45,
        "deltas": 44
      },
      "lowest_hfte": {
        "sequence": "desk_demo",
        "method": "per_frame",
        "FCD_mean": 0.015,
        "HFTE_mean": 0.042,
        "frames": 60,
        "deltas": 59
      },
      "highest_hfte": {
        "sequence": "walkthrough",
        "method": "per_frame",
        "FCD_mean": 0.028,
        "HFTE_mean": 0.061,
        "frames": 45,
        "deltas": 44
      }
    },
    "ema": {"...": "..."},
    "ectss": {"...": "..."}
  },
  "console_report_lines": [
    "=== BENCHMARK SUMMARY ===",
    "Run ID: modnet-latest",
    "Dataset: datasets/video_benchmark_generated",
    "... (per-method aggregates, extremes, and throughput lines omitted)"
  ],
  "aggregate_rows": [
    {
      "sequence": "ALL",
      "method": "ema",
      "min_frames_required": 2,
      "FCD_mean": 0.012,
      "HFTE_mean": 0.033,
      "providers": "CUDAExecutionProvider",
      "sequence_count": 2,
      "frame_limit": 50,
      "sample_count": 1,
      "sample_seed": 5,
      "frames": 105,
      "deltas": 104
    }
  ],
  "aggregate_summary": {
    "ema": {
      "method_label": "EMA-0.90",
      "FCD_mean": 0.012,
      "FCD_std": 0.002,
      "HFTE_mean": 0.033,
      "HFTE_std": 0.004,
      "frames": 105,
      "deltas": 104
    }
  },
  "skipped_sequences": [
    {
      "sequence": "single_frame_clip",
      "frames": 1,
      "frames_planned": 1,
      "frames_available": 1,
      "reason": "insufficient_frames",
      "min_frames_required": 2
    }
  ],
  "skip_reason_counts": {
    "insufficient_frames": 1
  },
  "skip_reason_rates": {
    "insufficient_frames": 0.3333333333333333
  },
  "skip_reason_rates_percent": {
    "insufficient_frames": 33.33333333333333
  },
  "skip_reason_skipped_sequence_rates": {
    "insufficient_frames": 1.0
  },
  "skip_reason_skipped_sequence_rates_percent": {
    "insufficient_frames": 100.0
  },
  "skip_reason_frame_counts": {
    "insufficient_frames": 1
  },
  "skip_reason_frame_rates": {
    "insufficient_frames": 0.009523809523809525
  },
  "skip_reason_frame_rates_percent": {
    "insufficient_frames": 0.9523809523809526
  },
  "skip_reason_available_frame_counts": {
    "insufficient_frames": 1
  },
  "skip_reason_available_frame_rates": {
    "insufficient_frames": 0.004761904761904762
  },
  "skip_reason_available_frame_rates_percent": {
    "insufficient_frames": 0.47619047619047616
  },
  "skip_reason_planned_frame_counts": {
    "insufficient_frames": 1
  },
  "skip_reason_planned_frame_rates": {
    "insufficient_frames": 0.009523809523809525
  },
  "skip_reason_planned_frame_rates_percent": {
    "insufficient_frames": 0.9523809523809526
  },
  "skip_reason_skipped_frame_rates": {
    "insufficient_frames": 1.0
  },
  "skip_reason_skipped_frame_rates_percent": {
    "insufficient_frames": 100.0
  },
  "skip_reason_skipped_available_frame_rates": {
    "insufficient_frames": 1.0
  },
  "skip_reason_skipped_available_frame_rates_percent": {
    "insufficient_frames": 100.0
  },
  "skip_reason_skipped_planned_frame_rates": {
    "insufficient_frames": 1.0
  },
  "skip_reason_skipped_planned_frame_rates_percent": {
    "insufficient_frames": 100.0
  },
  "skip_reason_sequences": {
    "insufficient_frames": ["single_frame_clip"]
  },
  "skip_reason_sequence_details": {
    "insufficient_frames": [
      {
        "sequence": "single_frame_clip",
        "frames_attempted": 1,
        "frames_planned": 1,
        "frames_available": 1,
        "min_frames_required": 2
      }
    ]
  },
      "skip_reason_breakdown": {
        "insufficient_frames": {
          "sequence_count": 1,
          "sequence_rate": 0.3333333333333333,
          "sequence_rate_percent": 33.33333333333333,
          "skipped_sequence_rate": 1.0,
          "skipped_sequence_rate_percent": 100.0,
          "frame_count": 1,
          "frame_rate": 0.009523809523809525,
          "frame_rate_percent": 0.9523809523809526,
          "skipped_frame_rate": 1.0,
          "skipped_frame_rate_percent": 100.0,
          "available_frame_count": 1,
          "available_frame_rate": 0.004761904761904762,
          "available_frame_rate_percent": 0.47619047619047616,
          "skipped_available_frame_rate": 1.0,
          "skipped_available_frame_rate_percent": 100.0,
          "planned_frame_count": 1,
          "planned_frame_rate": 0.009523809523809525,
          "planned_frame_rate_percent": 0.9523809523809526,
          "skipped_planned_frame_rate": 1.0,
          "skipped_planned_frame_rate_percent": 100.0,
          "sequences": ["single_frame_clip"],
          "sequence_details": [
            {
          "sequence": "single_frame_clip",
          "frames_attempted": 1,
          "frames_planned": 1,
          "frames_available": 1,
          "min_frames_required": 2
        }
      ]
    }
  }
}
```

#### Console log excerpt highlighting per-method extremes
The CLI now prints a compact metadata header before the aggregate/per-method stats so every saved console report stands alone (handy for Slack/email mirroring):
```
=== BENCHMARK SUMMARY ===
Run ID: modnet-latest
Dataset: datasets/video_benchmark_generated
Model: modnet (cvpr/models/modnet.onnx)
Providers: CUDAExecutionProvider
Sequences processed: 2/2 (skipped 0; skip rate: 0.0%)
Processed-sequence coverage: 100.0% of requested sequences
Frames processed: 105/105 planned (frame limit: 50)
Processed-frame coverage: 100.0% of planned frames executed
Processed-available coverage: 50.0% of available frames executed
Benchmark started at: 2024-05-20T12:34:10
Fail-on-skip guard: enabled for reasons: insufficient_frames
```

Right after that header you still get the full extremes section each run, so you can spot regressions without opening artifacts:
```
Per-method extremes (FCD/HFTE):
Per-Frame:
  Lowest FCD:  desk_demo (0.015120)
  Highest FCD: walkthrough (0.028341)
  Lowest HFTE: desk_demo (0.041882)
  Highest HFTE: walkthrough (0.060512)
EMA-0.90:
  Lowest FCD:  desk_demo (0.011904)
  Highest FCD: walkthrough (0.017733)
  Lowest HFTE: desk_demo (0.031557)
  Highest HFTE: walkthrough (0.038911)
EC-TSS:
  Lowest FCD:  desk_demo (0.009844)
  Highest FCD: walkthrough (0.013221)
  Lowest HFTE: desk_demo (0.026401)
  Highest HFTE: walkthrough (0.032774)
Skip reason counts:
- insufficient_frames: 1 sequence (33.3% of sequences); 100.0% of skipped sequences; 1 frame skipped (0.9% of planned frames); 1 planned frame impacted (0.9% of plan, 100.0% of skipped plan)
  sequences: single_frame_clip (attempted 1/1 planned; min 2)
```
If a method or sequence was skipped, the helper prints `n/a` so you can instantly tell that metric was unavailable.

Need to mirror that block into Slack/email? Add `--console-report-output path/to/console_summary.txt` to write the same metadata header, aggregate stats, per-method extremes, skipped-sequence reasons, and throughput line to disk after every run. Downstream automation can then ingest the text file directly (or pipe it into whatever notification system surfaces benchmark logs) without scraping stdout.

Add `--manifest-output results/temporal_manifest.json` to the commands above when you want the filtered roster plus the same `benchmark_started_at` / `benchmark_completed_at` / `duration_seconds` / `overall_throughput_fps` provenance, recorded library + git versions, the full per-sequence metric rows (`per_sequence_rows`, now including `method_label` and `min_frames_required`), and the per-method `method_extremes` block baked into a lightweight JSON manifest for automation. The manifest also mirrors the new `min_frames_required` threshold alongside the `per_sequence_rows_total` / `per_sequence_rows_included` / `per_sequence_rows_truncated` counters so downstream tooling can tell when `--limit-per-sequence-json` trimmed the payload, it mirrors the `skip_reason_counts` histogram plus the normalized `skip_reason_rates` map **and the per-reason frame totals via `skip_reason_frame_counts` plus the normalized `skip_reason_frame_rates` percentages, the new `skip_reason_available_frame_counts` map plus the normalized `skip_reason_available_frame_rates` / `skip_reason_skipped_available_frame_rates` entries so you can see how much actual footage each reason sidelined (and each reason’s share of the skipped-available budget), along with the new `skip_reason_planned_frame_counts` / `skip_reason_planned_frame_rates` / `skip_reason_skipped_planned_frame_rates` trio so you can quantify how each reason affected the planned budget, the new `skip_reason_skipped_sequence_rates` / `skip_reason_skipped_frame_rates` entries so you can see each reason’s share of skipped sequences and skipped frames immediately, the `skip_reason_sequences` roster so you can jump straight to the impacted clips for each reason without filtering manually, the `skip_reason_sequence_details` map so you get per-sequence attempted/planned/available frame counts + gate thresholds without rebuilding them yourself, and the consolidated `skip_reason_breakdown` map that bundles every count/rate/list/detail per reason into a single object for automation while mirroring `_percent` companions on every rate so ingestion can diff and alert without extra math** so ingestion can bucket and compare why clips were dropped without scanning the full list, **and each `skip_reason_*_rates` map now has a `_percent` companion (`skip_reason_rates_percent`, `skip_reason_frame_rates_percent`, `skip_reason_available_frame_rates_percent`, `skip_reason_planned_frame_rates_percent`, `skip_reason_skipped_sequence_rates_percent`, `skip_reason_skipped_frame_rates_percent`, `skip_reason_skipped_available_frame_rates_percent`, `skip_reason_skipped_planned_frame_rates_percent`) so CI systems can consume the exact 0–100 values shown in the console without multiplying**, plus `fail_on_skip`, the optional `fail_on_skip_reasons` filter, the `skip_rate` plus `skip_rate_percent`, the derived `processed_sequence_rate` plus `processed_sequence_rate_percent`, the derived `processed_frame_rate` plus `processed_frame_rate_percent`, the new `processed_available_frame_rate` plus `processed_available_frame_rate_percent`, the total `skipped_frame_count`, the derived `skipped_frame_rate` plus `skipped_frame_rate_percent`, the aggregate `skipped_planned_frame_count` / `skipped_planned_frame_rate` / `skipped_planned_frame_rate_percent`, the new `skipped_available_frame_count` / `skipped_available_frame_rate` / `skipped_available_frame_rate_percent`, and `fail_on_skip_triggered` & `fail_on_skip_triggered_reasons` so CI systems know exactly which skips (if any) caused a non-zero exit.** If you pass both `--fail-on-skip` and `--fail-on-skip-reasons`, the filter still narrows the guard just like in the summary payload, so shared launchers that always set `--fail-on-skip` won't suddenly fail on every skip. The combination lets ingestion jobs surface both the widest regression (extremes) and the exact per-sequence stats without touching the CSV. Prefer `--auto-manifest-output` when you want this payload stored next to the summary (or under results/<run_id>_manifest.json) without specifying --manifest-output manually.

---

## ⚡ QUICK BENCHMARK

Use `quick_benchmark.py` for sub-minute sanity checks on curated subsets before launching the full temporal runner. It shares the exact selector ergonomics and provenance fields, so you can transfer the same manifests/patterns/exclusions into CI or notebooks without translation.

### Curate, exclude, and sample (CPU smoke test)
```bash
python quick_benchmark.py \
    --dataset datasets/benchmark_minimal \
    --max-frames 3 \
    --sequence-patterns 'vid_test_*' 'desk_*' \
    --sequence-exclude 'vid_test_flaky*' \
    --sequence-sample-count 2 \
    --sequence-sample-seed 7 \
    --csv-out results/quick_benchmark_latest.csv \
    --csv-append \
    --notes "pattern + sampling demo" \
    --cpu-only
# Priority order matches the long runner: --all-sequences → manifest → patterns/names → index.
# Exclusions always run after selection; sampling trims the final roster deterministically (legacy --sample-* still work).
# The CSV now includes the shared frame_pairs column so downstream weighting stays consistent with run_temporal_benchmark.py.
```

### Capture provenance and manifest metadata
```bash
python quick_benchmark.py \
    --dataset datasets/benchmark_minimal \
    --all-sequences \
    --sequence-exclude 'vid_test_flaky*' \
    --sequence-sample-count 5 \
    --sequence-sample-seed 123 \
    --max-frames 10 \
    --csv-out results/quick_benchmark_provenance.csv \
    --summary-output results/quick_summary.json \
    --manifest-output results/quick_manifest.json
# Manifest entries now report native frames, planned frames, sampled-out names, and selector inputs (patterns, excludes, sample seed/count).
# Summary JSON mirrors the weighted/unweighted FCD/HFTE stats, planned vs processed frame totals, processed_fps, duration_seconds,
# and the fail-on-skip guard status so alerting can rely on the same payload as the long runner.
# Add --console-report-output results/quick_console.txt (or simply pass --auto-console-report-output to let the tool derive results/<run_id>_console.txt) to persist the captured console_report_lines transcript (list-mode writes the roster summary; benchmark-mode logs setup, sampling, per-sequence banners, and completion notes) without scraping stdout. The summary/manifest payloads now include "console_report_output" so sweeps can discover the transcript filename even when it was derived automatically, and --auto-manifest-output mirrors the manifest auto-path behavior from the long runner.
```

### Preview the roster without running metrics
```bash
python quick_benchmark.py \
    --dataset datasets/benchmark_minimal \
    --sequence-patterns 'vid_test_*' \
    --sequence-exclude 'vid_test_flaky*' \
    --sequence-sample-count 1 \
    --sequence-sample-seed 99 \
    --list-sequences \
    --manifest-output results/quick_manifest_list.json
# Prints the filtered roster with native/planned frame counts and exits before loading any model weights.
# The manifest's mode is recorded as "list" so automation can distinguish roster dry-runs from actual metric sweeps.
# Pair with --summary-output results/quick_list_summary.json and --auto-console-report-output when you also want the transcript/selector provenance written without hand-picking the console filename. Pass --auto-manifest-output too if you prefer the manifest file to be derived automatically (same naming rules as the temporal runner). The resulting JSON manifest/summary files expose the resolved "console_report_output" field as well.
```

### Audit analyzer guards + manifest exports
Feed any temporal CSV (plus optional summary JSON) into `scripts/analyze_temporal_metrics.py` to generate tamper-evident manifest gap ledgers and enforce that specific runs, datasets, sequences, and methods survived filtering:
```bash
python scripts/analyze_temporal_metrics.py \
    --input results/temporal_metrics_uid_demo.csv \
    --include-aggregate \
    --summary-json results/temporal_metrics_uid_demo_summary.json \
    --summary-digest results/temporal_metrics_uid_demo_summary.sha256 \
    --input-digests-json results/temporal_metrics_uid_demo_inputs.json \
    --input-digests-csv results/temporal_metrics_uid_demo_inputs.csv \
    --analyzer-digest results/temporal_metrics_uid_demo_analyzer.sha256 \
    --manifest-gap-json results/temporal_metrics_uid_demo_manifest_gaps.json \
    --manifest-gap-csv results/temporal_metrics_uid_demo_manifest_gaps.csv \
    --manifest-gap-reason-counts-json results/temporal_metrics_uid_demo_manifest_gap_reason_counts.json \
    --manifest-gap-reason-counts-csv results/temporal_metrics_uid_demo_manifest_gap_reason_counts.csv \
    --manifest-gap-digest results/temporal_metrics_uid_demo_manifest_gaps.sha256 \
    --filtered-rows-json results/temporal_metrics_uid_demo_filtered_rows.json \
    --filtered-rows-csv results/temporal_metrics_uid_demo_filtered_rows.csv \
    --filtered-rows-digest results/temporal_metrics_uid_demo_filtered_rows.sha256 \
    --require-no-filtered-rows \
    --forbid-filtered-reason method_exclude \
    --require-manifest-gap-free \
    --forbid-manifest-gap-reason include_manifest_meta \
    --require-manifest-metadata \
    --require-verified-manifests \
    --require-manifest-hash-checks \
    --require-run-id 20251110-023513 \
    --require-dataset /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo \
    --require-dataset-sequence /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo:vid_test_10s \
    --require-method ectss \
    --require-dataset-method /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo:ectss \
    --require-dataset-sequence-method /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo:vid_test_10s:ectss \
    --require-dataset-sequence-run /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo:vid_test_10s:20251110-023513 \
    --require-dataset-sequence-run-method /home/rajdeepmukherjee/CLAUDE/CVPR-claude/datasets/VideoMatting108_subset_uid_demo:vid_test_10s:20251110-023513:ectss \
    --coverage-ledger-json results/temporal_metrics_uid_demo_coverage_ledger.json \
    --coverage-ledger-csv results/temporal_metrics_uid_demo_coverage_ledger.csv \
    --coverage-ledger-digest results/temporal_metrics_uid_demo_coverage_ledger.sha256 \
    --provenance-digest results/temporal_metrics_uid_demo_provenance.sha256 \
    --provenance-attestation-json results/temporal_metrics_uid_demo_provenance_attestation.json \
    --provenance-attestation-digest results/temporal_metrics_uid_demo_provenance_attestation.sha256 \
    --require-summary-digest results/temporal_metrics_uid_demo_summary.sha256 \
    --require-filtered-rows-digest results/temporal_metrics_uid_demo_filtered_rows.sha256 \
    --require-manifest-gap-digest results/temporal_metrics_uid_demo_manifest_gaps.sha256 \
    --require-coverage-ledger-digest results/temporal_metrics_uid_demo_coverage_ledger.sha256 \
    --require-provenance-digest results/temporal_metrics_uid_demo_provenance.sha256 \
    --require-analyzer-digest results/temporal_metrics_uid_demo_analyzer.sha256 \
--require-provenance-attestation-digest results/temporal_metrics_uid_demo_provenance_attestation.sha256 \
--require-input-digest /home/rajdeepmukherjee/CLAUDE/CVPR-claude/results/temporal_metrics_uid_demo.csv=@results/temporal_metrics_uid_demo_input.sha256
# Any violation prints a preview banner (offending IDs + counts) and exits with status 1.
```
Need an automatic watchlist for hairline shimmer spikes? Add `--tail-alerts-json results/<uid>_tail_alerts.json`
when running the analyzer (optionally tuning `--tail-alert-fcd-threshold`, `--tail-alert-hfte-threshold`,
`--tail-alert-edgefcd-threshold`, `--tail-alert-edgehfte-threshold`, and `--tail-alert-burst-threshold`). The emitted JSON enumerates every dataset/sequence/run/method tuple whose
FCD_p95/HFTE_p95 deltas—or the new edge-weighted `EdgeFCD_p95`/`EdgeHFTE_p95` tails and burst ratios—punch above the cutoff, along with baseline
values, deltas, percent deltas, and frame counts so triage dashboards can jump straight to the worst offenders.
```bash
python scripts/analyze_temporal_metrics.py \
    --input results/temporal_metrics_uid_demo.csv \
    --include-aggregate \
    --tail-alerts-json results/temporal_metrics_uid_demo_tail_alerts.json \
    --tail-alert-fcd-threshold 0.0125 \
    --tail-alert-hfte-threshold 0.02 \
    --tail-alert-edgefcd-threshold 0.008 \
    --tail-alert-edgehfte-threshold 0.015 \
    --tail-alert-burst-threshold 1.4
# Set any threshold <= 0 to disable that guard; otherwise every alert lands in the JSON with the method label,
# baseline reference, raw metric value, delta, and %% delta so you can prove EC-TSS clamps the 95th-percentile
# shimmer spikes (both global and edge-weighted), not just the easy averages.
```
Run `run_temporal_benchmark.py` with `--output-digest results/<uid>_metrics.sha256` (and `--quick-csv-digest` when using `--quick-csv-output`) so the benchmark writes SHA256 fingerprints next to every CSV. Pass those digest files directly into the analyzer via `--require-input-digest /abs/path/to/temporal_metrics.csv=@results/<uid>_metrics.sha256` for tamper-evident guardrails in CI.
- `--manifest-gap-json/--manifest-gap-csv` capture every manifest rejection (dataset/sequence spans, reasons, run_ids). Pair them with `--manifest-gap-reason-counts-{json,csv}` when auditors just want a histogram of how many identifiers/rows each manifest policy trimmed.
- `--require-manifest-gap-free` and `--forbid-manifest-gap-reason` promote those manifests into enforcement switches that fail the run the moment a contested reason appears.
- `--filtered-rows-{json,csv}` plus `--filtered-rows-digest/--require-filtered-rows-digest` capture every dropped row, fingerprint the audit log, and replay an expected SHA256 so reviewers can prove the filtered-row evidence stayed untouched across handoffs.
- `--require-no-filtered-rows` and `--forbid-filtered-reason` reuse the filtered-row histogram, so you can block all row drops or outlaw specific rejection codes without redefining filters upstream.
- `--manifest-gap-digest` writes a SHA256 fingerprint for the manifest gap report, while `--require-manifest-gap-digest` replays an expected digest (inline or from disk) so pipelines can prove the manifest gap artifacts match the archived version bit-for-bit.
- `--require-manifest-metadata`, `--require-verified-manifests`, and `--require-manifest-hash-checks` ensure every surviving run_id carries the full manifest payload, verification proof, and hash coverage.
- `--require-run-id`, `--require-dataset`, `--require-dataset-sequence`, `--require-method`, `--require-dataset-method`, and `--require-dataset-sequence-method` guarantee contested capture shards and EC-TSS methods survived filtering. Layer `--require-dataset-sequence-run` to anchor those demands to a specific manifest, and `--require-dataset-sequence-run-method` when you need proof that a particular manifest shard still contains the contested method. Each flag deduplicates inputs, previews missing coverage, and aborts the analyzer with actionable guidance.
- `--coverage-ledger-{json,csv}` persist the surviving dataset/sequence/run tuples (including manifest metadata and method counts) so reviewers can audit capture coverage without rerunning the analyzer; the console report also mirrors the ledger summary for in-band provenance. Pair them with `--coverage-ledger-digest` when you need a SHA256 fingerprint that proves the ledger JSON/CSV stayed untouched across handoffs.
- `--require-coverage-ledger-digest` replays a previously recorded SHA256 fingerprint (either inline or read from a file). The analyzer exits immediately if the recomputed ledger hash differs, giving auditors a tamper-evident confirmation that the coverage ledger matches the archived artifact bit-for-bit.
- `--provenance-digest` emits a single SHA256 over the filtered-row, manifest gap, and coverage ledger digests, while `--require-provenance-digest` replays the combined fingerprint so auditors can assert the entire evidence bundle stayed intact without juggling three separate hashes.
- `--provenance-attestation-json/--provenance-attestation-digest` write a structured JSON snapshot (plus SHA256 fingerprint) that captures the digest bundle, row counts, and every guard flag enforced during the run. Pair it with `--require-provenance-attestation-digest` so downstream audits can confirm the attestation—and therefore the recorded guard posture—matches the archived fingerprint exactly.
- `--analyzer-digest/--require-analyzer-digest` capture and enforce a SHA256 fingerprint of `scripts/analyze_temporal_metrics.py` itself, giving auditors a tamper-evident proof that the console report, digests, and ledgers all came from the exact analyzer binary they reviewed.
- `--input-digests-{json,csv}` fingerprint every `--input` CSV (path, resolved path, bytes, mtime, SHA256) so the provenance bundle records exactly which raw metrics fed the analyzer. Stash one of those digests (for example, `jq -r '.[] | select(.name==\"temporal_metrics_uid_demo.csv\") | .sha256' results/temporal_metrics_uid_demo_inputs.json > results/temporal_metrics_uid_demo_input.sha256`) and replay it with `--require-input-digest /abs/path/to/temporal_metrics_uid_demo.csv=@results/temporal_metrics_uid_demo_input.sha256` to make the run fail the instant the source CSV drifts.
- Every analyzer console table, JSON summary, and CSV export now includes baseline deltas for the `FCD_p95`/`HFTE_p95` tails plus their burst ratios (absolute deltas plus percent changes where applicable), so auditors can prove EC-TSS suppressed 95th-percentile shimmer spikes instead of just improving averages.
- `--summary-json` writes the complete structured report (filters, manifests, per-method stats, digests), while `--summary-digest/--require-summary-digest` pin and replay a SHA256 fingerprint for that JSON so auditors can prove the published summary matches the analyzer's original output.

Layer these exports/guards whenever you need a tamper-evident paper trail that ties “capture manifest → manifest policy → filter rationale → surviving dataset/method coverage” together without scraping stdout.

---

## 📊 WHAT'S ENABLED BY DEFAULT

✅ **Multi-scale temporal fusion** (novel research contribution)
✅ **Optimized parameters** (better motion handling)
✅ **GPU auto-detection** (uses GPU if available)

**Current Performance**:
- CPU: 0.25 FPS (4s per frame)
- GPU: 2-3 FPS after CUDA install

---

## 📚 DOCUMENTATION

- **FINAL_STATUS.md** - Complete status report
- **IMPROVEMENTS_COMPLETED.md** - Technical documentation
- **GPU_SETUP_GUIDE.md** - Detailed GPU setup instructions
- **install_cuda.sh** - CUDA installation script

---

## ⚡ TIPS

1. **Use test clips** for faster iteration: `create_test_clip.py`
2. **Profile first** to identify bottlenecks: `profile_performance.py`
3. **GPU is essential** for reasonable speed (run `install_cuda.sh`)
4. **Matte cleaning is optional** - only 5-10% improvement, but can help
5. **Multi-scale fusion is automatic** - no need to enable, it's on by default
   (`--disable-multiscale` + optional `--multiscale-*` flags are available on
   every evaluator/benchmark if you need the legacy single-scale baseline)

---

## 🆘 TROUBLESHOOTING

### "libcublasLt.so.12: cannot open shared object file"
**Solution**: CUDA toolkit not installed. Run `bash install_cuda.sh`

### Slow processing (0.25 FPS)
**Solution**: Install CUDA toolkit for 10x speedup

### Out of memory
**Your GTX 1650 has 4GB VRAM** - should be fine for 512x512
If issues occur, reduce video resolution

### Background still noisy
**Root cause**: MODNet base quality limitations
**Solutions**:
1. Use `--clean-matte` flag (5-10% improvement)
2. Try different video (better lighting, less motion)
3. Future: Integrate better base model (RVM)

---

## 📁 FILE LOCATIONS

- **Input video**: `/home/rajdeepmukherjee/CLAUDE/CVPR-claude/vid.mp4`
- **Model**: `/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr/models/modnet.onnx`
- **Outputs**: `/home/rajdeepmukherjee/CLAUDE/CVPR-claude/output*.mp4`
- **Working directory**: `/home/rajdeepmukherjee/CLAUDE/CVPR-claude/cvpr`

---

**For full details, see FINAL_STATUS.md**
