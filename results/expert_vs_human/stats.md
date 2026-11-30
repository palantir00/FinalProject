# Expert vs human demonstrations: statistics

Written by `scripts/analyze_comparison.py` from `models.csv` and `episodes.csv`.
Every condition: 3 networks (training seeds) x the same 100 test scenes (seeds 100000-100099) = 300 episodes.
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

## How the episodes end (% of the episodes of a condition)

Every failure is an episode that reached the 30 s time limit: `missed_grasp` = never held the cube, `still_holding` = still holding it at the end, `not_placed` = grasped it, but the cube ended outside the target.

| Model | Demos from | Demos | success | missed_grasp | still_holding | not_placed |
|---|---|---|---|---|---|---|
| mlp | expert | 10 | 29 | 38 | 9 | 24 |
| mlp | expert | 25 | 80 | 10 | 2 | 8 |
| mlp | expert | 50 | 100 | 0 | 0 | 0 |
| mlp | expert | 100 | 100 | 0 | 0 | 0 |
| mlp | human | 10 | 12 | 53 | 13 | 21 |
| mlp | human | 25 | 22 | 32 | 22 | 24 |
| mlp | human | 50 | 46 | 15 | 20 | 18 |
| mlp | human | 100 | 46 | 10 | 30 | 15 |
| transformer | expert | 10 | 14 | 39 | 4 | 42 |
| transformer | expert | 25 | 53 | 12 | 2 | 33 |
| transformer | expert | 50 | 86 | 0 | 2 | 12 |
| transformer | expert | 100 | 100 | 0 | 0 | 0 |
| transformer | human | 10 | 25 | 44 | 10 | 21 |
| transformer | human | 25 | 38 | 29 | 13 | 21 |
| transformer | human | 50 | 54 | 9 | 21 | 16 |
| transformer | human | 100 | 60 | 8 | 16 | 16 |

## Duration of the successful test episodes (median, seconds)

| Model | Demos from | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|---|
| mlp | expert | 3.5 | 3.3 | 3.2 | 3.2 |
| mlp | human | 15.5 | 16.6 | 15.4 | 16.4 |
| transformer | expert | 3.4 | 3.4 | 3.2 | 3.2 |
| transformer | human | 16.2 | 14.5 | 13.4 | 13.0 |
