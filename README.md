# Robot learning from hand-gesture demonstrations

Engineering thesis (work in progress): a simulated Franka Panda arm (MuJoCo) is teleoperated
with the hand, tracked by an ordinary RGB camera (MediaPipe). The demonstrations are recorded,
and a policy is trained on them with behavior cloning. **The main experiment compares the same
MLP policy learned from a scripted expert and from a human teleoperating with gestures**, with
the same number of demonstrations, on the same scenes, tested on the same 100 unseen scenes.
A Transformer with action chunking is an **extension**, added after the MLP comparison was
complete.

Status: the pipeline and the main experiment are complete (results below and in
`results/expert_vs_human/`); the written part of the thesis is in progress.

## Main result: expert vs human demonstrations (MLP)

Success rate on 100 unseen test scenes (seeds 100000-100099), mean ± std over 3 training seeds;
the scripted expert itself succeeds in 100%.

| MLP trained on | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|
| scripted expert | 29 ± 6% | 80 ± 2% | 100 ± 0% | 100 ± 0% |
| human (hand gestures) | 12 ± 0% | 22 ± 6% | 46 ± 8% | 46 ± 2% |

![Success rate vs number of demonstrations](results/expert_vs_human/success_vs_demos_en.png)

- With the same number of demonstrations, the human demos give a much weaker policy: at 100
  demos 46% vs 100%, a difference of 54 percentage points (95% confidence interval 48-61,
  paired bootstrap over the test scenes). The gap is significant for every number of demos
  (`results/expert_vs_human/stats.md`).
- The learned policy copies the demonstrator's tempo: successful test episodes take a median
  16.4 s after human demos vs 3.2 s after expert demos (the demos themselves: median 12.1 s vs
  3.3 s).
- An episode ends only on success or at the 30 s time limit, so every failure is an episode
  that ran out of time; what had gone wrong by then differs. After 100 human demos, the most
  common failure is "still holding the cube" (89 of 300 episodes, 30%), then "placed off target"
  (45, 15%) and "missed the grasp" (29, 10%) (`results/expert_vs_human/outcomes_en.png`).
- The 30 s limit does not decide the comparison. With a 25 s limit, computed from the same
  episodes (the policy does not see the limit, so the first 500 steps are the same), the MLP
  after 100 human demos drops from 46% to 40% while the expert's stays at 100%: the gap grows
  from 54 to 60 percentage points (95% CI 54-66). The slower human-trained networks lose 6-17
  successes of 300 per condition, the expert-trained ones at most 1.
- The networks do stop moving, in two ways (every test episode replayed,
  `results/expert_vs_human/motion.md`). A failed episode often ends with the robot standing still
  for its last 5 s or more, also after expert demos (e.g. 42% of the failures of the MLP after
  25 expert demos), so this is not specific to the human. Pausing for longer than the human ever
  did in a demonstration (1.1 s) and then moving on is specific to the human-trained networks: it
  happens in 39% of the successful episodes of the MLP after 100 human demos (Transformer: 20%)
  and in 1 of the 1,688 successful episodes after expert demos.

### How the human demonstrations differ (100 successful demos of each source)

| | expert | human |
|---|---|---|
| duration [s] | 3.3 ± 0.3 | 13.3 ± 5.2 |
| samples (control steps at 20 Hz), in total | 6,680 | 26,618 |
| gripper path length [m] | 0.78 ± 0.08 | 1.38 ± 0.69 |
| mean gripper speed [m/s] | 0.23 ± 0.01 | 0.10 ± 0.02 |
| share of steps without movement | 0.14 | 0.13 |
| gripper command changes (2 = one grasp, one release) | 2.0 ± 0.0 | 4.8 ± 4.1 |
| demos with exactly 2 gripper command changes | 100 of 100 | 45 of 100 |

The human does not pause more than the expert; the movements are slower, take a longer path and
are much more variable from one demonstration to the next. In 55 of the 100 human demos the
gripper command changes more than twice: a re-grasp, or a short flicker of the pinch gesture
(`results/expert_vs_human/demos.md`, `durations_en.png`).

### Recording the human demonstrations

`scripts/record_demos.py` connects hand teleoperation with recording: every control step stores
the observation and the action derived from the hand in an HDF5 file (`data/human_demos.hdf5`,
format in `src/gesture_bc/data/hdf5_io.py`), together with the scene seed, the result of the
attempt (`success`, `end_reason`), the attempt number and the time of recording. Scenes are
recorded in order (seed 0, 1, ...); a failed attempt is saved as well and the same scene is
repeated, so the first N successful human demos are on exactly the scenes of the expert's first N.

- 110 attempts: 100 successful (scenes 0-99), 10 failed (all reached the 30 s limit), i.e. 91%
  of the attempts succeeded; 9 scenes needed a second attempt, one a third.
- Recording time: 42 min in 2 sessions (5 + 37 min) for 100 successful demos, about 25 s per
  successful demo including failed attempts and preparing each scene; 27 min of that is the
  teleoperation itself.

### Training protocol

Every network is trained for a fixed number of gradient updates (MLP 40,000, Transformer 20,000;
the same for both data sources and every number of demos) and the network from the end of
training is tested. The budgets were chosen beforehand on 100 separate validation scenes (seeds
300000+, `budget_en.png`); early stopping on the validation loss was not used, because on human
demonstrations the validation loss rises while the success rate is still improving.

Side-by-side videos (MLP after 100 expert demos vs after 100 human demos, the first test scenes)
are made with `scripts/make_comparison_videos.py` (command below; videos are not committed).

![MLP after 100 expert demos (left) vs 100 human demos (right), test scene 100000](results/expert_vs_human/expert_vs_human_seed100000.png)

## Extension: Transformer with action chunking

A Transformer (142k parameters, about as many as the MLP's 138k) sees the last 0.5 s of
observations and predicts the next 1 s of actions; overlapping predictions are averaged (temporal
ensembling, as in ACT). Same data, same trainer, same evaluation:

| Transformer trained on | 10 demos | 25 demos | 50 demos | 100 demos |
|---|---|---|---|---|
| scripted expert | 14 ± 0% | 53 ± 7% | 86 ± 5% | 100 ± 0% |
| human (hand gestures) | 25 ± 7% | 38 ± 2% | 54 ± 3% | 60 ± 4% |

On human demos the Transformer is better than the MLP (+14 percentage points at 100 demos, 95%
interval 6-22); on the expert's demos it needs more of them to catch up (worse than the MLP at
10-50 demos). It narrows the gap to the expert but does not close it.

## Repository layout

| Folder | Contents |
|---|---|
| `src/gesture_bc/` | the Python package: simulation, expert, teleoperation, data, models, training, evaluation |
| `configs/` | YAML parameters of the environment, expert, teleoperation and training |
| `scripts/` | command-line entry points (see below) |
| `tests/` | pytest suite (runs in CI without GPU or display) |
| `results/` | small result files and plots committed for reference |

The previous topic of this repository (Gesture-to-Geometry, a browser app) is preserved at the
git tag `v1-gesture-to-geometry`.

## Setup (Windows, PowerShell)

Requires Python 3.11 or 3.12 and, for GPU training, an NVIDIA driver supporting CUDA 13.0.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip

# PyTorch with CUDA comes from PyTorch's own package index
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130

# Exact versions used in the experiments, then this project in editable mode
pip install -r requirements-lock.txt
pip install -e . --no-deps

# Download the Franka Panda model (~36 MB) and MediaPipe's hand model (~7.8 MB);
# neither is stored in this repository
python scripts/fetch_assets.py

# Check the environment: versions, GPU, MuJoCo viewer, camera
python scripts/check_setup.py

# Drive the robot with the keyboard (arrows: left/right/up/down, W/S: away/towards,
# SPACE: gripper, V: record video)
python scripts/view_env.py

# Scripted-expert demonstrations (100 episodes, DART noise 0.3; --noise-std 0 for clean data)
python scripts/collect_expert.py --videos 3
python scripts/collect_expert.py --noise-std 0
python scripts/inspect_dataset.py data/expert_100_noise0.3.hdf5 --replay 10

# Feasibility experiment: train MLPs on the GPU, evaluate on 100 unseen scenes, plot, videos
python scripts/run_feasibility.py
python scripts/plot_feasibility.py
python scripts/make_comparison_videos.py

# Train one policy and evaluate it on 100 unseen scenes: the reactive MLP, or the Transformer
# with observation history and action chunking (same trainer, same evaluation). Without
# --num-updates: early stopping, best.pt; with it: fixed training length, last.pt.
python scripts/train.py --config configs/train/mlp.yaml --run-dir runs/mlp
python scripts/train.py --config configs/train/transformer.yaml --dataset data/human_demos.hdf5 --num-updates 20000 --run-dir runs/transformer
python scripts/evaluate.py --checkpoint runs/transformer/last.pt --episodes 100

# Main experiment: expert vs human demos x MLP (and the Transformer extension) x 10/25/50/100
# demos x 3 seeds (48 networks, about 3 hours on an RTX 3050). Ctrl+C stops it, the same
# command resumes it.
python scripts/run_comparison.py --quick
python scripts/run_comparison.py

# Analysis of the main experiment (seconds): confidence intervals, demonstration statistics,
# charts in results/expert_vs_human/; side-by-side videos of the two MLPs in results/videos/
python scripts/analyze_comparison.py --lang en
# Do the networks stop moving? Replays every test episode once (about half an hour), then seconds
python scripts/analyze_motion.py
python scripts/make_comparison_videos.py --name expert_vs_human --left-checkpoint runs/expert_vs_human/mlp_expert_n100_seed0/last.pt --left-label "MLP, 100 expert demos" --checkpoint runs/expert_vs_human/mlp_human_n100_seed0/last.pt --label "MLP, 100 human demos" --still-dir results/expert_vs_human --seeds 100000 100001 100002 100003 100004

# Live demo: the trained network solves new random scenes
python scripts/demo.py

# Hand teleoperation preview (webcam; nothing is recorded): C calibrates, pinch closes the gripper
python scripts/teleop_hand.py --max-steps 0

# Record human demonstrations on the expert's scenes (seeds 0, 1, ...); resumable, every
# attempt is saved. SPACE starts an attempt, R aborts it, ESC quits.
python scripts/record_demos.py --demos 10
python scripts/inspect_dataset.py data/human_demos.hdf5 --replay 10

# Lint, formatting and tests
ruff check .
ruff format --check .
pytest
```

**Laptops with two GPUs (Intel + NVIDIA):** Windows may run Python's OpenGL on the integrated
GPU, where a frame takes ~60 ms instead of ~2 ms and the windows become unusable.
`check_setup.py` detects this. Fix: *Settings > System > Display > Graphics > Add desktop app*,
choose the base `python.exe` of Python 3.12 (`check_setup.py` prints its path), then
*Options > High performance*.

**`ImportError: initialization failed` when importing MuJoCo:** Windows 11 *Smart App Control*
blocks MuJoCo's unsigned libraries (the underlying error reads "An Application Control policy has
blocked this file"). It can only be turned off as a whole: *Windows Security > App & browser
control > Smart App Control settings > Off*.

## Third-party assets

- **Franka Emika Panda model**: from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie/tree/62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35/franka_emika_panda)
  (commit `62ab00f`), developed by Franka Emika and derived from the
  [franka_ros](https://github.com/frankaemika/franka_ros) description. Licensed under the
  [Apache License 2.0](https://github.com/google-deepmind/mujoco_menagerie/blob/62ab00f2bc44f6f20c1c9b7a13f3fb1dd41a4e35/franka_emika_panda/LICENSE).
  The model is not redistributed here: `scripts/fetch_assets.py` downloads it, together with its
  license file, from the pinned commit.
- **MediaPipe Hand Landmarker model** (`hand_landmarker.task`, float16, version 1) by Google,
  licensed under the Apache License 2.0 according to its
  [model card](https://storage.googleapis.com/mediapipe-assets/Model%20Card%20Hand%20Tracking%20(Lite_Full)%20with%20Fairness%20Oct%202021.pdf).
  Not redistributed here: `scripts/fetch_assets.py` downloads it from
  [MediaPipe's model storage](https://ai.google.dev/edge/mediapipe/solutions/vision/hand_landmarker)
  and checks its SHA-256.
