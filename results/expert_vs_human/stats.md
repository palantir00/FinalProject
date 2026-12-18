# Expert vs human demonstrations: statistics

Written by `scripts/analyze_comparison.py` from `models.csv` and `episodes.csv`.
Every condition: 3 networks (training seeds) x the same 100 test scenes (seeds 100000-100099) = 300 episodes, time limit 30 s.
95% confidence intervals in brackets: bootstrap over the test scenes (10,000 resamples; the 3 networks of a scene stay together). Differences are paired: both conditions on the same resampled scenes. `*` = the interval of the difference excludes 0.

## Success rate

| Model | Demos from | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|---|
| mlp | expert | 29% [22, 36] | 80% [74, 86] | 100% [99, 100] | 100% [100, 100] |
| mlp | human | 12% [9, 16] | 22% [17, 28] | 46% [41, 52] | 46% [39, 52] |
| transformer | expert | 14% [9, 20] | 53% [46, 61] | 86% [81, 91] | 100% [99, 100] |
| transformer | human | 25% [19, 31] | 38% [32, 44] | 54% [47, 60] | 60% [54, 66] |

## Expert minus human (percentage points)

| Model | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|
| mlp | +17 [+9, +24] * | +58 [+50, +65] * | +53 [+47, +59] * | +54 [+48, +61] * |
| transformer | -10 [-17, -3] * | +15 [+7, +24] * | +33 [+25, +40] * | +40 [+34, +45] * |

## Transformer minus MLP (percentage points)

| Demos from | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|
| expert | -15 [-21, -8] * | -27 [-34, -20] * | -13 [-19, -8] * | +0 [-1, +0] |
| human | +12 [+6, +18] * | +16 [+8, +23] * | +7 [-1, +16] | +14 [+6, +22] * |

## More demonstrations of the same source (percentage points)

The next number of demonstrations minus the previous one, e.g. `100 - 50` = the networks trained on 100 demos minus those trained on 50 (paired on the scenes, like the differences above).

| Model | Demos from | 25 - 10 | 50 - 25 | 100 - 50 |
|---|---|---|---|---|
| mlp | expert | +51 [+44, +58] * | +19 [+13, +26] * | +0 [+0, +1] |
| mlp | human | +10 [+4, +16] * | +24 [+17, +31] * | -1 [-8, +7] |
| transformer | expert | +39 [+32, +46] * | +33 [+24, +42] * | +13 [+8, +19] * |
| transformer | human | +13 [+5, +22] * | +16 [+8, +23] * | +6 [-2, +14] |

## A shorter time limit: 25 s instead of 30 s

The main comparison keeps 30 s. The result for 25 s comes from the same episodes: a success counts if it came within 500 steps. This is exact: the policy does not see the time limit (it is not part of the observation), so the first steps of an episode are the same whatever the limit.

### Success rate within 25 s

| Model | Demos from | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|---|
| mlp | expert | 29% [22, 36] | 80% [74, 86] | 100% [99, 100] | 100% [100, 100] |
| mlp | human | 10% [7, 14] | 19% [14, 24] | 41% [35, 47] | 40% [34, 46] |
| transformer | expert | 14% [9, 20] | 53% [45, 61] | 86% [81, 91] | 100% [99, 100] |
| transformer | human | 22% [16, 27] | 34% [28, 40] | 50% [44, 56] | 55% [49, 61] |

### Expert minus human within 25 s (percentage points)

| Model | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|
| mlp | +18 [+11, +26] * | +61 [+54, +69] * | +59 [+53, +64] * | +60 [+54, +66] * |
| transformer | -8 [-14, -1] * | +19 [+10, +27] * | +36 [+29, +44] * | +44 [+38, +50] * |

## How the episodes end (number of the 300 episodes of a condition)

The environment ends an episode only on success or at the time limit, and every failed test episode lasted the full 30 s (600 steps, checked when the results are read). The failure columns say what had gone wrong by then: `missed_grasp` = never held the cube, `still_holding` = still holding it at the end, `not_placed` = grasped it, but the cube ended outside the target. The successes are split at 25 s: a success after 25 s is a failure with the shorter limit.

| Model | Demos from | Demos | success within 25 s | success after 25 s | missed_grasp | still_holding | not_placed |
|---|---|---|---|---|---|---|---|
| mlp | expert | 10 | 86 (29%) | 1 (<1%) | 114 (38%) | 27 (9%) | 72 (24%) |
| mlp | expert | 25 | 240 (80%) | 1 (<1%) | 30 (10%) | 6 (2%) | 23 (8%) |
| mlp | expert | 50 | 299 (100%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (<1%) |
| mlp | expert | 100 | 300 (100%) | 0 (0%) | 0 (0%) | 0 (0%) | 0 (0%) |
| mlp | human | 10 | 31 (10%) | 6 (2%) | 159 (53%) | 40 (13%) | 64 (21%) |
| mlp | human | 25 | 56 (19%) | 11 (4%) | 97 (32%) | 65 (22%) | 71 (24%) |
| mlp | human | 50 | 123 (41%) | 16 (5%) | 46 (15%) | 60 (20%) | 55 (18%) |
| mlp | human | 100 | 120 (40%) | 17 (6%) | 29 (10%) | 89 (30%) | 45 (15%) |
| transformer | expert | 10 | 42 (14%) | 1 (<1%) | 118 (39%) | 12 (4%) | 127 (42%) |
| transformer | expert | 25 | 159 (53%) | 1 (<1%) | 35 (12%) | 6 (2%) | 99 (33%) |
| transformer | expert | 50 | 259 (86%) | 0 (0%) | 0 (0%) | 5 (2%) | 36 (12%) |
| transformer | expert | 100 | 299 (100%) | 0 (0%) | 0 (0%) | 0 (0%) | 1 (<1%) |
| transformer | human | 10 | 65 (22%) | 9 (3%) | 132 (44%) | 31 (10%) | 63 (21%) |
| transformer | human | 25 | 103 (34%) | 11 (4%) | 86 (29%) | 38 (13%) | 62 (21%) |
| transformer | human | 50 | 150 (50%) | 11 (4%) | 27 (9%) | 64 (21%) | 48 (16%) |
| transformer | human | 100 | 166 (55%) | 14 (5%) | 24 (8%) | 47 (16%) | 49 (16%) |

## Duration of the successful test episodes (median, seconds)

| Model | Demos from | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|---|
| mlp | expert | 3.5 | 3.3 | 3.2 | 3.2 |
| mlp | human | 15.5 | 16.6 | 15.4 | 16.4 |
| transformer | expert | 3.4 | 3.4 | 3.2 | 3.2 |
| transformer | human | 16.2 | 14.5 | 13.4 | 13.0 |
