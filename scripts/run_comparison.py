"""Main experiment: learning from the scripted expert vs from a human teleoperating with the hand.

One network per condition = data source x model x number of demos x training seed:
    data source  expert: the scripted expert without noise (data/expert_100_noise0.0.hdf5)
                 human:  hand teleoperation, Phase 6 (data/human_demos.hdf5)
                 The first N successful demos of both files are on the same scenes (seeds 0..N-1).
    model        mlp: current observation -> action
                 transformer: observation history -> chunk of actions
    demos        10, 25, 50, 100
    seed         0, 1, 2 (network initialization and batch order)
2 x 2 x 4 x 3 = 48 networks. Each is trained for a fixed number of gradient updates (NUM_UPDATES)
and the network from the END of training is evaluated on the same 100 test scenes
(seeds 100000-100099). No early stopping: on human demonstrations the validation loss rises almost
from the start while the success rate keeps improving (notes, Phase 7).

Usage (repository root, .venv activated):
    python scripts/run_comparison.py               # everything: several hours, can be resumed
    python scripts/run_comparison.py --quick       # smoke test: 4 short trainings, 5 episodes
    python scripts/run_comparison.py --workers 3   # fewer networks trained at the same time

Ctrl+C stops it; the same command continues. A network is finished once its result.json exists;
finished networks are skipped, an interrupted one is trained again from the start.

Outputs:
    runs/expert_vs_human/<name>/          checkpoints, training log, results of every network
    results/expert_vs_human/models.csv    one row per network
    results/expert_vs_human/episodes.csv  one row per test episode (for the error analysis)
    results/expert_vs_human/table.md      success rate, mean ± std over the training seeds
"""

import argparse
import csv
import dataclasses
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import torch

from gesture_bc.data.hdf5_io import read_demo_attributes
from gesture_bc.eval.evaluate import EVAL_SEED_START, evaluate_policy, summarize, write_results_csv
from gesture_bc.expert.scripted_expert import ExpertConfig, ScriptedExpert
from gesture_bc.models.policy import load_policy
from gesture_bc.sim.pick_place_env import PickPlaceConfig, PickPlaceEnv
from gesture_bc.train.trainer import TrainConfig, train
from gesture_bc.utils.config import load_config
from gesture_bc.utils.power import disable_power_throttling
from gesture_bc.utils.provenance import git_commit

DATASETS = {
    "expert": "data/expert_100_noise0.0.hdf5",
    "human": "data/human_demos.hdf5",
}
MODELS = {
    "mlp": "configs/train/mlp.yaml",
    "transformer": "configs/train/transformer.yaml",
}
# Gradient updates per network: per model, the same for every data source and number of demos.
# Chosen once, before this experiment, on 100 VALIDATION scenes (seeds 300000-300099, never used
# for testing): networks trained on 100 human demos (seed 0) were saved after different training
# times and evaluated there (notes, Phase 7). The success rate stops growing after ~14k updates
# for the Transformer (54-57%) and ~28k for the MLP (40-44%); both budgets lie on these plateaus
# with a margin.
NUM_UPDATES = {"mlp": 40_000, "transformer": 20_000}
DEMOS = [10, 25, 50, 100]
SEEDS = [0, 1, 2]
ENV_CONFIG = Path("configs/env/pick_place.yaml")
EXPERT_NAME = "scripted_expert"


def plan(quick: bool) -> list[dict]:
    """Every network to train. Seed 0 of every condition comes first, so that partial results are
    already a complete comparison; within a seed the Transformers first, they take longest."""
    seeds, demos = ([0], [10]) if quick else (SEEDS, DEMOS)
    return [
        {"source": source, "model": model, "demos": num_demos, "train_seed": seed}
        for seed in seeds
        for model in ["transformer", "mlp"]
        for source in DATASETS
        for num_demos in demos
    ]


def run_name(job: dict) -> str:
    return f"{job['model']}_{job['source']}_n{job['demos']}_seed{job['train_seed']}"


def check_same_scenes(num_demos: int) -> None:
    """The comparison is fair only if both sources demonstrate the task on the same scenes."""
    scenes = {}
    for source, path in DATASETS.items():
        successful = [attrs["seed"] for attrs in read_demo_attributes(path) if attrs["success"]]
        if len(successful) < num_demos:
            raise SystemExit(f"{path}: {len(successful)} successful demos, {num_demos} needed")
        scenes[source] = successful[:num_demos]
    if scenes["expert"] != scenes["human"]:
        raise SystemExit("the expert's and the human's demos are not on the same scenes")


def evaluate_and_save(policy, run_dir: Path, labels: dict, details: dict, episodes: int) -> dict:
    """Evaluate on the test scenes, write episodes.csv and then result.json (= finished)."""
    torch.set_num_threads(1)  # one observation at a time: more threads only add overhead
    start = time.perf_counter()
    env = PickPlaceEnv(load_config(ENV_CONFIG, PickPlaceConfig))
    results = evaluate_policy(env, policy, range(EVAL_SEED_START, EVAL_SEED_START + episodes))
    write_results_csv(run_dir / "episodes.csv", results, labels)
    row = {
        **labels,
        **summarize(results),
        **details,
        "eval_seconds": round(time.perf_counter() - start, 1),
    }
    (run_dir / "result.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    return row


def train_and_evaluate(job: dict, run_dir: Path, num_updates: int, episodes: int) -> dict:
    """One network, in its own worker process: trained on the GPU, evaluated on the CPU."""
    config = dataclasses.replace(
        load_config(Path(MODELS[job["model"]]), TrainConfig),
        dataset=DATASETS[job["source"]],
        max_demos=job["demos"],
        seed=job["train_seed"],
        num_updates=num_updates,
    )
    result = train(config, run_dir)
    details = {
        "num_updates": result.num_updates,
        "epochs": result.epochs_run,
        "final_val_loss": round(result.final_val_loss, 5),
        "parameters": result.num_parameters,
        "train_samples": result.num_train_samples,
        "train_seconds": round(result.seconds, 1),
        "git_commit": git_commit(),
    }
    policy = load_policy(result.checkpoint, "cpu")
    return evaluate_and_save(policy, run_dir, {"name": run_dir.name, **job}, details, episodes)


def check_protocol(run_dir: Path, num_updates: int, episodes: int) -> None:
    """A finished network is reused only if it was trained and tested the same way."""
    row = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if row.get("num_updates") != num_updates or row["episodes"] != episodes:
        raise SystemExit(
            f"{run_dir} was made with {row.get('num_updates')} updates and {row['episodes']} "
            f"episodes, now {num_updates} and {episodes}: move that folder away to redo it"
        )


def write_csv(path: Path, rows: list[dict]) -> None:
    """Rows may have different keys (the expert has no training columns): use all of them."""
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with open(path, "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns, restval="")
        writer.writeheader()
        writer.writerows(rows)


def success_table(rows: list[dict], episodes: int) -> str:
    """Markdown: success rate on the test scenes, mean ± std over training seeds."""
    rates = {}
    for row in rows:
        if row["name"] != EXPERT_NAME:
            key = (row["model"], row["source"], row["demos"])
            rates.setdefault(key, []).append(row["success_rate"])
    demos = sorted({num_demos for _, _, num_demos in rates})
    lines = [
        "| Model | Demos from | " + " | ".join(f"{n} demos" for n in demos) + " |",
        "|---|---|" + "---|" * len(demos),
    ]
    for model in MODELS:
        for source in DATASETS:
            cells = []
            for num_demos in demos:
                values = rates.get((model, source, num_demos))
                cells.append(
                    f"{np.mean(values) * 100:.0f} ± {np.std(values) * 100:.0f}% ({len(values)})"
                    if values
                    else "-"
                )
            lines.append(f"| {model} | {source} | " + " | ".join(cells) + " |")
    lines.append("")
    lines.append(
        f"Success rate on {episodes} test scenes, mean ± std over training seeds "
        "(number of seeds in brackets)."
    )
    expert = [row for row in rows if row["name"] == EXPERT_NAME]
    if expert:
        lines.append(f"The scripted expert itself: {expert[0]['success_rate'] * 100:.0f}%.")
    return "\n".join(lines) + "\n"


def write_results(runs_dir: Path, names: list[str], results_dir: Path, episodes: int) -> None:
    """Collect every finished network into models.csv, episodes.csv and table.md."""
    finished = [runs_dir / name for name in names if (runs_dir / name / "result.json").is_file()]
    rows = [json.loads((run / "result.json").read_text(encoding="utf-8")) for run in finished]
    episode_rows = []
    for run in finished:
        with open(run / "episodes.csv", encoding="utf-8") as file:
            episode_rows += list(csv.DictReader(file))
    results_dir.mkdir(parents=True, exist_ok=True)
    write_csv(results_dir / "models.csv", rows)
    write_csv(results_dir / "episodes.csv", episode_rows)
    table = success_table(rows, episodes)
    (results_dir / "table.md").write_text(table, encoding="utf-8")
    print("\n" + table)
    print(f"Results of {len(finished)} of {len(names)} runs in {results_dir}/")


def main() -> None:
    parser = argparse.ArgumentParser(description="Expert vs human demos, MLP vs Transformer.")
    parser.add_argument("--quick", action="store_true", help="smoke test, about 2 minutes")
    parser.add_argument(
        "--workers", type=int, default=4, help="networks trained at the same time (one GPU)"
    )
    args = parser.parse_args()

    episodes = 5 if args.quick else 100
    budgets = {model: 200 for model in MODELS} if args.quick else NUM_UPDATES
    runs_dir = Path("runs/expert_vs_human_quick" if args.quick else "runs/expert_vs_human")
    results_dir = runs_dir / "results" if args.quick else Path("results/expert_vs_human")
    jobs = plan(args.quick)
    check_same_scenes(max(job["demos"] for job in jobs))
    disable_power_throttling()  # this process and (initializer) every worker: all CPU cores
    start = time.perf_counter()

    # 1) The scripted expert itself on the test scenes: the reference.
    expert_dir = runs_dir / EXPERT_NAME
    if not (expert_dir / "result.json").is_file():
        expert_dir.mkdir(parents=True, exist_ok=True)
        max_step_m = load_config(ENV_CONFIG, PickPlaceConfig).max_step_m
        expert = ScriptedExpert(ExpertConfig(), max_step_m)
        row = evaluate_and_save(expert, expert_dir, {"name": EXPERT_NAME}, {}, episodes)
        print(f"scripted expert: success {row['success_rate']:.0%}", flush=True)

    # 2) Train and evaluate every network that is not finished yet, `workers` at a time.
    todo = []
    for job in jobs:
        run_dir = runs_dir / run_name(job)
        if (run_dir / "result.json").is_file():
            check_protocol(run_dir, budgets[job["model"]], episodes)
        else:
            todo.append((job, run_dir))
    print(f"{len(jobs) - len(todo)} of {len(jobs)} networks already finished, {len(todo)} to go")
    with ProcessPoolExecutor(args.workers, initializer=disable_power_throttling) as pool:
        futures = [
            pool.submit(train_and_evaluate, job, run_dir, budgets[job["model"]], episodes)
            for job, run_dir in todo
        ]
        for done, future in enumerate(as_completed(futures), start=1):
            row = future.result()
            print(
                f"[{done}/{len(todo)}] {row['name']}: success {row['success_rate']:.0%}  "
                f"(trained {row['train_seconds'] / 60:.0f} min)  "
                f"[{(time.perf_counter() - start) / 60:.0f} min total]",
                flush=True,
            )

    # 3) Everything finished so far, in one place.
    names = [EXPERT_NAME] + [run_name(job) for job in jobs]
    write_results(runs_dir, names, results_dir, episodes)


if __name__ == "__main__":
    main()
