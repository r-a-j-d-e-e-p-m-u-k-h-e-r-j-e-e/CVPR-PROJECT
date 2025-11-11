# Edge-Consistency Evidence Card
Source CSV: results/test_edge_metrics_regression.csv
Generated (UTC): 2025-11-10T21:10:52.842792Z

## Dataset Integrity

- Label: datasets/VideoMatting108
- Root: datasets/VideoMatting108
- Fingerprint: abc123fingerprint
- Summary JSON: /home/rajdeepmukherjee/CLAUDE/CVPR-claude/results/test_edge_metrics_summary.json

## Anchor Overview

- Anchor method: EC-TSS
- Edge metric column: EdgeConsistencyGain_percent
- Sequences evaluated: 2
- Comparable sequences: 2
- Improvement rate: 100.0%
- Regression rate: 0.0%
- Mean margin: 14.2
- Median margin: 14.2
- Vulnerable sequences (< threshold): 0
- Vulnerable rate: 0.0%
- Margin threshold: 0.5

## Anchor Competitor Distribution

```
best_competitor_method  sequences_contested
                   EMA                    2
```

## Method Leaderboard (EdgeConsistency)

```
method  EdgeConsistencyGain_percent  edge_rank
EC-TSS                         19.3          1
   EMA                          5.1          2
```

## Edge-Consistency Win Summary

```
method  edge_consistency_wins  edge_win_rate_percent
EC-TSS                      2                  100.0
```

## Edge Win Margins by Method

```
method  edge_margin_mean  edge_margin_median  decisive_edge_wins  sequences_covered
EC-TSS              14.2                14.2                   2                  2
```

## Per-Sequence Edge Win Margins

```
sequence method  EdgeConsistencyGain_percent  edge_win_margin
    seq1 EC-TSS                         18.5             13.2
    seq2 EC-TSS                         20.1             15.2
```

## Edge Margin Coverage

```
 margin_threshold  sequences_meeting_threshold  coverage_rate_percent
             0.00                            2                  100.0
             0.25                            2                  100.0
             0.50                            2                  100.0
             1.00                            2                  100.0
             2.00                            2                  100.0
```

## Edge vs FCD/HFTE Harmony

```
metric_label                  metric_column  lower_is_better  tolerance  sequences_compared  anchor_better_sequences  anchor_worse_sequences  within_tolerance_sequences  better_rate_percent  worse_rate_percent  within_tolerance_rate_percent  mean_delta  median_delta
         FCD         flow_compensated_delta             True       0.05                   2                        0                       2                           0                  0.0               100.0                            0.0      -0.100        -0.100
        HFTE high_frequency_temporal_energy             True       0.05                   2                        0                       2                           0                  0.0               100.0                            0.0      -0.085        -0.085
```

## Per-Sequence FCD/HFTE Deltas

```
sequence anchor_method best_competitor_method  anchor_value  competitor_value  delta metric_label  tolerance harmony_status
    seq1        EC-TSS                    EMA          0.30              0.20  -0.10          FCD       0.05   anchor_worse
    seq2        EC-TSS                    EMA          0.35              0.25  -0.10          FCD       0.05   anchor_worse
    seq1        EC-TSS                    EMA          0.60              0.50  -0.10         HFTE       0.05   anchor_worse
    seq2        EC-TSS                    EMA          0.62              0.55  -0.07         HFTE       0.05   anchor_worse
```

## Secondary Harmony Breaches

```
sequence  metrics_breaching  total_breaches  worst_delta
    seq1                  2               2         -0.1
    seq2                  2               2         -0.1
```

## Per-Sequence Secondary Breach Details

```
sequence anchor_method best_competitor_method  anchor_value  competitor_value  delta metric_label  tolerance harmony_status
    seq1        EC-TSS                    EMA          0.30              0.20  -0.10          FCD       0.05   anchor_worse
    seq2        EC-TSS                    EMA          0.35              0.25  -0.10          FCD       0.05   anchor_worse
    seq1        EC-TSS                    EMA          0.60              0.50  -0.10         HFTE       0.05   anchor_worse
    seq2        EC-TSS                    EMA          0.62              0.55  -0.07         HFTE       0.05   anchor_worse
```

## Joint Secondary Harmony Summary

```
            metric_set  tolerance metrics_available  sequences_evaluated  joint_dominance_sequences  joint_safe_sequences  joint_breach_sequences  joint_dominance_rate_percent  joint_safe_rate_percent  joint_breach_rate_percent
all_detected_secondary       0.05          FCD,HFTE                    2                          0                     0                       2                           0.0                      0.0                      100.0
```

## Per-Sequence Joint Secondary Harmony

```
sequence  metrics_evaluated  anchor_better_metrics  anchor_worse_metrics  within_tolerance_metrics  min_delta  max_delta  joint_all_better  joint_without_losses        joint_status metrics_present  tolerance
    seq1                  2                      0                     2                         0       -0.1      -0.10             False                 False anchor_joint_breach        FCD,HFTE       0.05
    seq2                  2                      0                     2                         0       -0.1      -0.07             False                 False anchor_joint_breach        FCD,HFTE       0.05
```

## Top Sequences by Edge Gain

```
sequence method  EdgeConsistencyGain_percent
    seq2 EC-TSS                         20.1
    seq1 EC-TSS                         18.5
    seq1    EMA                          5.3
    seq2    EMA                          4.9
```

## Edge-Consistency Champions

```
sequence method  EdgeConsistencyGain_percent
    seq1 EC-TSS                         18.5
    seq2 EC-TSS                         20.1
```
