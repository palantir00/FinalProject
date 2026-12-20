"""Do the networks stop moving? Standstills in the test episodes, compared with the demonstrations.

When the demonstrations show two different ways of acting in the same situation, a network
trained with the mean squared error predicts their average. If the two ways point in opposite
directions, the average is close to zero and the robot stands still (notes, Phase 8: this was
the symptom that would justify a CVAE). This script measures how much the networks stand still.
Standing still has another possible cause: in a state the demonstrations never showed, the
network can predict a movement close to zero (notes, lesson 12). That is why the networks
trained on the expert's deterministic demonstrations, which show only one way, are measured too.

It replays every test episode of run_comparison.py: the same networks (last.pt), the same scenes
and the same code (evaluate_policy), so the outcome and the length of every replayed episode
must equal the recorded ones; it stops otherwise. A step counts as standing still with the same
rule as in the demonstrations (gesture_bc.data.demo_stats.standing_still).

Usage (repository root, .venv activated):
    python scripts/analyze_motion.py              # first run: replays 4800 episodes (~30 min)
    python scripts/analyze_motion.py --workers 4  # fewer simulations at the same time

Reads:
    results/expert_vs_human/models.csv, episodes.csv   the networks and the recorded outcomes
    runs/expert_vs_human/<name>/last.pt                the networks
    data/expert_100_noise0.0.hdf5, data/human_demos.hdf5
Writes:
    runs/expert_vs_human/<name>/motion.npz   the movement action of every step; a cache: a
                                             network whose file exists is not replayed again
    results/expert_vs_human/motion.md        standstills of the networks and of the demos
"""

import argparse
import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch

from gesture_bc.data.demo_stats import run_lengths, standing_still
from gesture_bc.data.hdf5_io import read_demos
from gesture_bc.eval.evaluate import evaluate_policy
from gesture_bc.models.policy import load_policy
from gesture_bc.sim.pick_place_env import PickPlaceConfig, PickPlaceEnv
from gesture_bc.utils.config import load_config
from gesture_bc.utils.power import disable_power_throttling

RESULTS_DIR = Path("results/expert_vs_human")
RUNS_DIR = Path("runs/expert_vs_human")
DATASETS = {  # the same files as in run_comparison.py
    "expert": Path("data/expert_100_noise0.0.hdf5"),
    "human": Path("data/human_demos.hdf5"),
}
ENV_CONFIG = Path("configs/env/pick_place.yaml")
EXPERT_NAME = "scripted_expert"
MODEL_NAMES = {"mlp": "MLP", "transformer": "Transformer"}
FAILURES = ["missed_grasp", "still_holding", "not_placed"]
DEMOS_COMPARED = 100  # the demonstrations of the networks with the most data
# Stuck = standing still during the whole end of an episode, at least this long: much longer
# than any pause in the demonstrations, a sixth of the 30 s limit. Almost always a failed
# episode, but not only: the threshold of standing still lets the robot creep (under 3 cm/s),
# and the gripper is not part of the movement, so a network can still place the cube.
STUCK_S = 5.0


class RecordingPolicy:
    """Passes everything to the network and keeps the movement part of every action."""

    def __init__(self, policy):
        self.policy = policy
        self.moves: list[np.ndarray] = []

    def reset(self) -> None:
        self.policy.reset()

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        action = np.asarray(self.policy.act(obs), dtype=np.float32)
        self.moves.append(action[:3])
        return action


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


# ----------------------------------------------------------------------------- replay
def replay(name: str, recorded: list[dict]) -> str:
    """Replay the test episodes of one network and save the movement of every step."""
    torch.set_num_threads(1)  # one observation at a time, as in run_comparison.py
    policy = RecordingPolicy(load_policy(RUNS_DIR / name / "last.pt", "cpu"))
    env = PickPlaceEnv(load_config(ENV_CONFIG, PickPlaceConfig))
    seeds = [int(row["seed"]) for row in recorded]
    results = evaluate_policy(env, policy, seeds)
    for result, row in zip(results, recorded, strict=True):
        if (result.outcome, result.steps) != (row["outcome"], int(row["steps"])):
            raise RuntimeError(
                f"{name}, scene {result.seed}: replayed {result.outcome} in {result.steps} "
                f"steps, recorded {row['outcome']} in {row['steps']}"
            )
    np.savez_compressed(
        RUNS_DIR / name / "motion.npz",
        seeds=np.array(seeds),
        steps=np.array([result.steps for result in results]),
        move=np.array(policy.moves, dtype=np.float32),  # (steps of all episodes, 3)
    )
    return name


def replay_missing(networks: list[dict], episodes: list[dict], workers: int) -> None:
    names = [row["name"] for row in networks]
    missing = [name for name in names if not (RUNS_DIR / name / "motion.npz").exists()]
    if not missing:
        return
    print(f"replaying the test episodes of {len(missing)} networks ({workers} at a time)")
    recorded = {name: [row for row in episodes if row["name"] == name] for name in missing}
    with ProcessPoolExecutor(workers, initializer=disable_power_throttling) as pool:
        futures = [pool.submit(replay, name, recorded[name]) for name in missing]
        for done, future in enumerate(futures, start=1):
            print(f"  {done}/{len(missing)} {future.result()}")


# ----------------------------------------------------------------------------- measures
def standstills_s(move: np.ndarray, hz: float) -> tuple[np.ndarray, np.ndarray]:
    """For one episode: which steps stand still, and how long every standstill lasted [s]."""
    still = standing_still(move)
    return still, np.array(run_lengths(still)) / hz


def demo_longest_standstills(path: Path, hz: float) -> tuple[list[float], list[float]]:
    """Share of steps standing still and the longest standstill [s] of every demonstration."""
    demos = [episode for episode in read_demos(path) if episode.success][:DEMOS_COMPARED]
    shares, longest = [], []
    for episode in demos:
        still, lengths = standstills_s(episode.actions[:, :3], hz)
        shares.append(still.mean())
        longest.append(lengths.max(initial=0.0))
    return shares, longest


def network_episodes(row: dict, outcomes: dict, hz: float, long_s: float) -> list[dict]:
    """One row per test episode of a network: its outcome and how it stood still."""
    data = np.load(RUNS_DIR / row["name"] / "motion.npz")
    moves = np.split(data["move"], np.cumsum(data["steps"])[:-1])
    rows = []
    for seed, move in zip(data["seeds"], moves, strict=True):
        still, lengths = standstills_s(move, hz)
        rows.append(
            {
                "condition": (row["model"], row["source"], int(row["demos"])),
                "outcome": outcomes[(row["name"], int(seed))],
                "still_share": still.mean(),
                "long_standstills": int(np.sum(lengths > long_s)),
                "stuck": bool(still[-1]) and lengths[-1] >= STUCK_S,
            }
        )
    return rows


# ----------------------------------------------------------------------------- report
def percent(value: float) -> str:
    return f"{value * 100:.0f}%"


def count_share(count: int, total: int) -> str:
    return f"{count} ({percent(count / total)})"


def group_cells(group: list[dict]) -> str:
    with_long = sum(r["long_standstills"] > 0 for r in group)
    stuck = sum(r["stuck"] for r in group)
    return (
        f"| {percent(np.mean([r['still_share'] for r in group]))} "
        f"| {np.mean([r['long_standstills'] for r in group]):.1f} "
        f"| {count_share(with_long, len(group))} | {count_share(stuck, len(group))} |"
    )


MEASURES_HEAD = (
    "| share of steps standing still | long standstills per episode "
    "| episodes with a long standstill | stuck at the end |"
)


def motion_markdown(rows: list[dict], demos: dict, long_s: float) -> str:
    lines = [
        "# Do the networks stop moving?",
        "",
        "Generated by `scripts/analyze_motion.py`. Every test episode of the main experiment was "
        "replayed (same networks, scenes and code; every outcome and length matched the recorded "
        "one). A step counts as standing still when the movement part of the action is shorter "
        "than 0.1 (1.5 mm per step, 3 cm/s), the same rule as for the demonstrations in "
        "`demos.md`.",
        "",
        f"## The demonstrations ({DEMOS_COMPARED} successful of each source)",
        "",
        "| Demos from | share of steps standing still | longest standstill: median | max |",
        "|---|---:|---:|---:|",
    ]
    for source, (shares, longest) in demos.items():
        lines.append(
            f"| {source} | {percent(np.mean(shares))} | {np.median(longest):.1f} s "
            f"| {max(longest):.1f} s |"
        )
    lines += [
        "",
        "## The networks",
        "",
        f"*Long standstill* = longer than {long_s:.1f} s, the longest standstill in any human "
        "demonstration: the network did not copy it from its data. *Stuck at the end* = stood "
        f"still during the whole last {STUCK_S:.0f} s or more of the episode. Almost always a "
        "failed episode, but a successful one can end so too: standing still includes creeping "
        "under 3 cm/s, and opening the gripper is not a movement.",
        "",
        f"| Model | Demos from | Demos | episodes {MEASURES_HEAD}",
        "|---|---|---:|---|---:|---:|---:|---:|",
    ]
    for condition in sorted({r["condition"] for r in rows}):
        model, source, num_demos = condition
        for label, failed in [("successful", False), ("failed", True)]:
            group = [
                r
                for r in rows
                if r["condition"] == condition and (r["outcome"] != "success") == failed
            ]
            first = f"| {MODEL_NAMES[model]} | {source} | {num_demos} | {label}: {len(group)} "
            lines.append(first + (group_cells(group) if group else "| | | | |"))
    lines += [
        "",
        "## Failed episodes by how they ended (all numbers of demos together)",
        "",
        f"| Model | Demos from | ending | episodes {MEASURES_HEAD}",
        "|---|---|---|---:|---:|---:|---:|---:|",
    ]
    for model in MODEL_NAMES:
        for source in DATASETS:
            for outcome in FAILURES:
                group = [
                    r
                    for r in rows
                    if r["condition"][:2] == (model, source) and r["outcome"] == outcome
                ]
                lines.append(
                    f"| {MODEL_NAMES[model]} | {source} | {outcome} | {len(group)} "
                    + group_cells(group)
                )
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description="Standstills of the networks vs the demos.")
    parser.add_argument("--workers", type=int, default=6, help="simulations at the same time")
    args = parser.parse_args()

    disable_power_throttling()
    hz = load_config(ENV_CONFIG, PickPlaceConfig).control_hz
    networks = [r for r in read_csv(RESULTS_DIR / "models.csv") if r["name"] != EXPERT_NAME]
    episodes = read_csv(RESULTS_DIR / "episodes.csv")
    replay_missing(networks, episodes, args.workers)

    demos = {source: demo_longest_standstills(path, hz) for source, path in DATASETS.items()}
    long_s = max(demos["human"][1])  # the longest standstill in any human demonstration
    outcomes = {(e["name"], int(e["seed"])): e["outcome"] for e in episodes}
    rows = [r for row in networks for r in network_episodes(row, outcomes, hz, long_s)]
    path = RESULTS_DIR / "motion.md"
    path.write_text(motion_markdown(rows, demos, long_s), encoding="utf-8")
    print(f"written {path}")


if __name__ == "__main__":
    main()
