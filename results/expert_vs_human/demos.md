# Demonstrations: how they were recorded, what they look like

Written by `scripts/analyze_comparison.py` from the two demonstration files.

## Recording the human demonstrations (`data/human_demos.hdf5`)

Every attempt is saved, a failed one too, and a failed scene is repeated until it succeeds (`scripts/record_demos.py`), so the successful demonstrations are on scenes 0-99, exactly the scenes of the expert's demonstrations.

- attempts: 110, successful: 100, failed: 10 ({'time_limit': 10})
- success rate of the attempts: 91%; scenes that needed more than one attempt: 9, at most 3 attempts for one scene
- recording sessions (a pause over 10 min starts a new one):
    - 2026-11-29 13:41-13:46: 12 attempts, 5 min
    - 2026-11-29 15:49-16:25: 98 attempts, 37 min
- total: 42 min of recording for 100 successful demonstrations (25 s per successful demonstration, including failed attempts and the time between attempts), of which 27 min of teleoperation itself (simulated time of all attempts)

## Expert vs human: the first 100 successful demonstrations of each

These are the demonstrations the networks with 100 demos learned from. Mean ± standard deviation over the demonstrations.

| | expert | human |
|---|---|---|
| samples (control steps) in total | 6680 | 26618 |
| duration [s] | 3.34 ± 0.27 | 13.31 ± 5.15 |
| gripper path length [m] | 0.78 ± 0.08 | 1.38 ± 0.69 |
| mean gripper speed [m/s] | 0.23 ± 0.01 | 0.10 ± 0.02 |
| share of steps without movement | 0.14 ± 0.01 | 0.13 ± 0.05 |
| gripper command changes | 2.00 ± 0.00 | 4.84 ± 4.07 |
| change of the movement action between steps | 0.20 ± 0.02 | 0.16 ± 0.02 |
| demos with exactly 2 gripper command changes | 100 of 100 | 45 of 100 |

Without movement: the movement part of the action is shorter than 0.1 (of the maximum 1), i.e. under 3 cm/s. Gripper command changes: 2 = close once, open once; more = the gripper was opened and closed again. Change of the movement action: mean length of the difference between two consecutive actions (x, y, z in [-1, 1]); larger = less smooth.
