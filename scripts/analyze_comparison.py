"""Analysis of the main experiment: statistics, the demonstrations themselves, charts.

Reads what run_comparison.py wrote and the two demonstration files; trains and simulates
nothing, so it takes seconds and gives the same numbers every time.

Usage (repository root, .venv activated):
    python scripts/analyze_comparison.py            # Polish chart labels (thesis, notes)
    python scripts/analyze_comparison.py --lang en  # English chart labels (README)

Reads:
    results/expert_vs_human/models.csv, episodes.csv   one row per network / per test episode
    results/expert_vs_human/budget_validation.csv      the choice of the training length:
        networks trained on 100 human demos (seed 0), saved after different numbers of
        epochs (train.py snapshot_epochs) and evaluated on 100 validation scenes (seeds
        300000-300099), before the main experiment (notes, Phase 7)
    data/expert_100_noise0.0.hdf5, data/human_demos.hdf5
    configs/env/pick_place.yaml                         the time limit of the test episodes
Writes to results/expert_vs_human/:
    stats.md   success rates with 95% confidence intervals, paired differences (expert vs
               human, Transformer vs MLP, more vs fewer demos), the result for a shorter
               time limit, how the episodes end
    demos.md   how the human demonstrations were recorded; expert vs human demonstrations
    success_vs_demos, outcomes, durations, budget [_en].png
"""

import argparse
import csv
from collections import Counter
from pathlib import Path

import numpy as np

from gesture_bc.data.demo_stats import (
    IDLE_ACTION,
    SESSION_GAP,
    DemoStats,
    demo_stats,
    recording_sessions,
)
from gesture_bc.data.hdf5_io import read_demo_attributes, read_demos, read_metadata
from gesture_bc.eval.evaluate import OUTCOMES
from gesture_bc.eval.statistics import NUM_RESAMPLES, bootstrap_mean_ci, success_per_scene
from gesture_bc.sim.pick_place_env import PickPlaceConfig
from gesture_bc.utils.config import load_config
from gesture_bc.utils.plot_style import (
    AQUA,
    BLUE,
    INK,
    INK_2,
    MUTED,
    ORANGE,
    SURFACE,
    YELLOW,
    plt,
    style,
)

RESULTS_DIR = Path("results/expert_vs_human")
DATASETS = {  # the same files as in run_comparison.py
    "expert": Path("data/expert_100_noise0.0.hdf5"),
    "human": Path("data/human_demos.hdf5"),
}
SOURCES = list(DATASETS)
MODELS = ["mlp", "transformer"]
EXPERT_NAME = "scripted_expert"
ENV_CONFIG = Path("configs/env/pick_place.yaml")  # the environment of the test episodes
# The main comparison keeps the 30 s limit of ENV_CONFIG. The networks trained on human demos
# are slower, so a shorter limit could widen the gap; the result for this limit is computed
# from the same episodes (success_per_scene, max_steps).
SHORT_LIMIT_S = 25

# Color = where the demonstrations come from, line style = model; the same in every chart.
SOURCE_COLORS = {"expert": BLUE, "human": ORANGE}
MODEL_LINES = {"mlp": "-", "transformer": "--"}
OUTCOME_COLORS = dict(zip(OUTCOMES, [BLUE, ORANGE, AQUA, YELLOW], strict=True))

TEXT = {
    "pl": {
        "expert": "ekspert (skrypt)",
        "human": "człowiek (gesty)",
        "expert_short": "E",
        "human_short": "C",
        "mlp": "MLP",
        "transformer": "Transformer",
        "title_mlp": "MLP: główne porównanie",
        "title_transformer": "Transformer: rozszerzenie",
        "success_title": "Skuteczność na 100 scenach testowych",
        "success": "Skuteczność (%)",
        "demos": "Liczba demonstracji treningowych",
        "success_note": "kropki: 3 sieci (seedy treningowe), linia: średnia; "
        "skrypt eksperta sam osiąga 100%",
        "outcomes_title": "Jak kończą się epizody testowe",
        "share": "Udział epizodów (%)",
        "outcomes_xlabel": "Liczba demonstracji (E: ekspert, C: człowiek)",
        "outcomes_note": "każdy słupek: 300 epizodów (3 sieci × 100 scen); "
        "porażka = koniec limitu 30 s",
        "success_outcome": "sukces",
        "missed_grasp": "nie chwycił",
        "still_holding": "trzyma kostkę",
        "not_placed": "odłożył obok",
        "durations_title": "Czas wykonania zadania",
        "durations_demos": "Demonstracje (100 udanych)",
        "durations_policy": "MLP po 100 demonstracjach: udane testy",
        "seconds": "Czas (s)",
        "count": "Liczba epizodów",
        "median": "mediana",
        "budget_title": "Wybór długości treningu (100 demonstracji człowieka)",
        "updates": "Kroki optymalizacji (tys.)",
        "val_success": "Skuteczność na scenach walidacyjnych (%)",
        "chosen": "wybrano",
        "budget_note": "100 scen walidacyjnych (seedy 300000+), rozłącznych ze scenami testowymi",
    },
    "en": {
        "expert": "expert (script)",
        "human": "human (gestures)",
        "expert_short": "E",
        "human_short": "H",
        "mlp": "MLP",
        "transformer": "Transformer",
        "title_mlp": "MLP: main comparison",
        "title_transformer": "Transformer: extension",
        "success_title": "Success rate on 100 test scenes",
        "success": "Success rate (%)",
        "demos": "Number of training demonstrations",
        "success_note": "dots: 3 networks (training seeds), line: mean; "
        "the scripted expert itself reaches 100%",
        "outcomes_title": "How the test episodes end",
        "share": "Share of episodes (%)",
        "outcomes_xlabel": "Number of demonstrations (E: expert, H: human)",
        "outcomes_note": "each bar: 300 episodes (3 networks × 100 scenes); "
        "failure = the 30 s time limit ran out",
        "success_outcome": "success",
        "missed_grasp": "missed the grasp",
        "still_holding": "still holding",
        "not_placed": "placed off target",
        "durations_title": "Time to complete the task",
        "durations_demos": "Demonstrations (100 successful)",
        "durations_policy": "MLP after 100 demos: successful tests",
        "seconds": "Time (s)",
        "count": "Number of episodes",
        "median": "median",
        "budget_title": "Choosing the training length (100 human demonstrations)",
        "updates": "Gradient updates (thousands)",
        "val_success": "Success rate on validation scenes (%)",
        "chosen": "chosen",
        "budget_note": "100 validation scenes (seeds 300000+), disjoint from the test scenes",
    },
}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as file:
        return list(csv.DictReader(file))


def save(fig, name: str, suffix: str) -> Path:
    path = RESULTS_DIR / f"{name}{suffix}.png"
    fig.savefig(path)
    plt.close(fig)
    return path


# ----------------------------------------------------------------------------- data
class Experiment:
    """The results of run_comparison.py, grouped by condition = (model, source, demos)."""

    def __init__(self, models: list[dict], episodes: list[dict], env: PickPlaceConfig):
        self.networks = [row for row in models if row["name"] != EXPERT_NAME]
        self.demos = sorted({int(row["demos"]) for row in self.networks})
        self.budgets = {row["model"]: int(row["num_updates"]) for row in self.networks}
        self.hz = env.control_hz
        self.limit_steps = env.max_episode_steps
        self.limit_s = self.limit_steps / self.hz
        self.short_steps = round(SHORT_LIMIT_S * self.hz)
        self.episodes: dict[tuple, list[dict]] = {}
        for row in episodes:
            if row["name"] != EXPERT_NAME:
                key = (row["model"], row["source"], int(row["demos"]))
                self.episodes.setdefault(key, []).append(row)
        # The environment ends an episode only on success or at the time limit, so every
        # failure should have lasted the full limit; the description of the failures relies on it.
        early = [
            row
            for rows in self.episodes.values()
            for row in rows
            if row["outcome"] != "success" and int(row["steps"]) != self.limit_steps
        ]
        if early:
            raise ValueError(f"{len(early)} failed episodes ended before the time limit")
        self.scenes = sorted({int(row["seed"]) for rows in self.episodes.values() for row in rows})
        self.per_scene = {
            key: success_per_scene(rows, self.scenes) for key, rows in self.episodes.items()
        }
        self.per_scene_short = {
            key: success_per_scene(rows, self.scenes, self.short_steps)
            for key, rows in self.episodes.items()
        }

    def seed_rates(self, model: str, source: str, demos: int) -> list[float]:
        """Success rate of each of the networks (training seeds) of one condition, in %."""
        return [
            float(row["success_rate"]) * 100
            for row in self.networks
            if (row["model"], row["source"], int(row["demos"])) == (model, source, demos)
        ]

    def outcomes(self, model: str, source: str, demos: int) -> Counter:
        rows = self.episodes[(model, source, demos)]
        return Counter(row["outcome"] for row in rows)

    def endings(self, model: str, source: str, demos: int) -> Counter:
        """Like outcomes(), but a success is split: within the short limit or after it."""
        counts = Counter()
        for row in self.episodes[(model, source, demos)]:
            if row["outcome"] != "success":
                counts[row["outcome"]] += 1
            elif int(row["steps"]) <= self.short_steps:
                counts["success_short"] += 1
            else:
                counts["success_late"] += 1
        return counts

    def successful_seconds(self, model: str, source: str, demos: int) -> np.ndarray:
        rows = self.episodes[(model, source, demos)]
        steps = [int(row["steps"]) for row in rows if row["outcome"] == "success"]
        return np.array(steps) / self.hz


def first_successful(path: Path, count: int):
    """The demonstrations the networks learned from: the first `count` successful ones."""
    return [episode for episode in read_demos(path) if episode.success][:count]


# ----------------------------------------------------------------------------- stats.md
def percent_ci(values: np.ndarray) -> str:
    low, high = bootstrap_mean_ci(values)
    return f"{values.mean() * 100:.0f}% [{low * 100:.0f}, {high * 100:.0f}]"


def difference_ci(a: np.ndarray, b: np.ndarray) -> str:
    """Paired on the scenes: a - b in percentage points; * = the interval excludes 0."""
    difference = a - b
    low, high = bootstrap_mean_ci(difference)
    mark = " *" if low > 0 or high < 0 else ""
    mean, low, high = (round(value * 100) for value in (difference.mean(), low, high))
    return f"{mean:+d} [{low:+d}, {high:+d}]{mark}"


def share(count: int, total: int) -> str:
    """count / total in whole percent; "<1%" rather than "0%" for a few episodes."""
    percent = count / total * 100
    return "<1%" if 0 < percent < 0.5 else f"{percent:.0f}%"


def table_head(first_columns: list[str], exp: Experiment) -> list[str]:
    """Header of a table with one column per number of demonstrations."""
    columns = first_columns + [f"{n} demos" for n in exp.demos]
    return ["| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]


def success_table(exp: Experiment, per_scene: dict) -> list[str]:
    lines = table_head(["Model", "Demos from"], exp)
    for model in MODELS:
        for source in SOURCES:
            cells = [percent_ci(per_scene[(model, source, n)]) for n in exp.demos]
            lines.append(f"| {model} | {source} | " + " | ".join(cells) + " |")
    return lines


def expert_minus_human_table(exp: Experiment, per_scene: dict) -> list[str]:
    lines = table_head(["Model"], exp)
    for model in MODELS:
        cells = [
            difference_ci(per_scene[(model, "expert", n)], per_scene[(model, "human", n)])
            for n in exp.demos
        ]
        lines.append(f"| {model} | " + " | ".join(cells) + " |")
    return lines


def more_demos_table(exp: Experiment, per_scene: dict) -> list[str]:
    """Does the next number of demonstrations help? Paired, e.g. 100 demos minus 50 demos."""
    pairs = list(zip(exp.demos[1:], exp.demos[:-1], strict=True))  # (more, fewer)
    columns = ["Model", "Demos from"] + [f"{more} - {fewer}" for more, fewer in pairs]
    lines = ["| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]
    for model in MODELS:
        for source in SOURCES:
            cells = [
                difference_ci(per_scene[(model, source, more)], per_scene[(model, source, fewer)])
                for more, fewer in pairs
            ]
            lines.append(f"| {model} | {source} | " + " | ".join(cells) + " |")
    return lines


def stats_markdown(exp: Experiment) -> str:
    limit, short = f"{exp.limit_s:.0f} s", f"{SHORT_LIMIT_S} s"
    lines = [
        "# Expert vs human demonstrations: statistics",
        "",
        "Written by `scripts/analyze_comparison.py` from `models.csv` and `episodes.csv`.",
        f"Every condition: 3 networks (training seeds) x the same {len(exp.scenes)} test scenes "
        f"(seeds {exp.scenes[0]}-{exp.scenes[-1]}) = {3 * len(exp.scenes)} episodes, "
        f"time limit {limit}.",
        f"95% confidence intervals in brackets: bootstrap over the test scenes ({NUM_RESAMPLES:,} "
        "resamples; the 3 networks of a scene stay together). Differences are paired: both "
        "conditions on the same resampled scenes. `*` = the interval of the difference excludes 0.",
        "",
        "## Success rate",
        "",
        *success_table(exp, exp.per_scene),
        "",
        "## Expert minus human (percentage points)",
        "",
        *expert_minus_human_table(exp, exp.per_scene),
        "",
        "## Transformer minus MLP (percentage points)",
        "",
        *table_head(["Demos from"], exp),
    ]
    for source in SOURCES:
        cells = [
            difference_ci(
                exp.per_scene[("transformer", source, n)], exp.per_scene[("mlp", source, n)]
            )
            for n in exp.demos
        ]
        lines.append(f"| {source} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## More demonstrations of the same source (percentage points)",
        "",
        "The next number of demonstrations minus the previous one, e.g. `100 - 50` = the "
        "networks trained on 100 demos minus those trained on 50 (paired on the scenes, like "
        "the differences above).",
        "",
        *more_demos_table(exp, exp.per_scene),
        "",
        f"## A shorter time limit: {short} instead of {limit}",
        "",
        f"The main comparison keeps {limit}. The result for {short} comes from the same "
        f"episodes: a success counts if it came within {exp.short_steps} steps. This is exact: "
        "the policy does not see the time limit (it is not part of the observation), so the "
        "first steps of an episode are the same whatever the limit.",
        "",
        f"### Success rate within {short}",
        "",
        *success_table(exp, exp.per_scene_short),
        "",
        f"### Expert minus human within {short} (percentage points)",
        "",
        *expert_minus_human_table(exp, exp.per_scene_short),
    ]
    endings = ["success_short", "success_late", *OUTCOMES[1:]]
    names = [f"success within {short}", f"success after {short}", *OUTCOMES[1:]]
    lines += [
        "",
        f"## How the episodes end (number of the {3 * len(exp.scenes)} episodes of a condition)",
        "",
        "The environment ends an episode only on success or at the time limit, and every failed "
        f"test episode lasted the full {limit} ({exp.limit_steps} steps, checked when the "
        "results are read). The failure columns say what had gone wrong by then: "
        "`missed_grasp` = never held the cube, `still_holding` = still holding it at the end, "
        "`not_placed` = grasped it, but the cube ended outside the target. The successes are "
        f"split at {short}: a success after {short} is a failure with the shorter limit.",
        "",
        "| Model | Demos from | Demos | " + " | ".join(names) + " |",
        "|---|---|---" + "|---" * len(names) + "|",
    ]
    for model in MODELS:
        for source in SOURCES:
            for n in exp.demos:
                counts = exp.endings(model, source, n)
                total = sum(counts.values())
                cells = [f"{counts[e]} ({share(counts[e], total)})" for e in endings]
                lines.append(f"| {model} | {source} | {n} | " + " | ".join(cells) + " |")
    lines += [
        "",
        "## Duration of the successful test episodes (median, seconds)",
        "",
        *table_head(["Model", "Demos from"], exp),
    ]
    for model in MODELS:
        for source in SOURCES:
            cells = []
            for n in exp.demos:
                seconds = exp.successful_seconds(model, source, n)
                cells.append(f"{np.median(seconds):.1f}" if len(seconds) else "-")
            lines.append(f"| {model} | {source} | " + " | ".join(cells) + " |")
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- demos.md
def mean_std(values) -> str:
    values = np.asarray(values, dtype=float)
    return f"{values.mean():.2f} ± {values.std():.2f}"


# Rows of the expert-vs-human table: what is shown, and how it is computed from DemoStats.
DEMO_ROWS = [
    ("duration [s]", lambda d: d.duration_s),
    ("gripper path length [m]", lambda d: d.path_length_m),
    ("mean gripper speed [m/s]", lambda d: d.path_length_m / d.duration_s),
    ("share of steps without movement", lambda d: d.idle_fraction),
    ("gripper command changes", lambda d: d.gripper_switches),
    ("change of the movement action between steps", lambda d: d.action_change),
]


def demos_markdown(stats: dict[str, list[DemoStats]], hz: float, count: int) -> str:
    attempts = read_demo_attributes(DATASETS["human"])
    failed = [a for a in attempts if not a["success"]]
    per_scene = Counter(a["seed"] for a in attempts)
    sessions = recording_sessions(attempts, hz)
    teleop_minutes = sum(a["num_steps"] for a in attempts) / hz / 60
    session_minutes = sum(s.minutes for s in sessions)
    successful = len(attempts) - len(failed)
    lines = [
        "# Demonstrations: how they were recorded, what they look like",
        "",
        "Written by `scripts/analyze_comparison.py` from the two demonstration files.",
        "",
        "## Recording the human demonstrations (`data/human_demos.hdf5`)",
        "",
        "Every attempt is saved, a failed one too, and a failed scene is repeated until it "
        "succeeds (`scripts/record_demos.py`), so the successful demonstrations are on scenes "
        f"0-{successful - 1}, exactly the scenes of the expert's demonstrations.",
        "",
        f"- attempts: {len(attempts)}, successful: {successful}, failed: {len(failed)} "
        f"({dict(Counter(a['end_reason'] for a in failed))})",
        f"- success rate of the attempts: {successful / len(attempts):.0%}; scenes that needed "
        f"more than one attempt: {sum(1 for c in per_scene.values() if c > 1)}, "
        f"at most {max(per_scene.values())} attempts for one scene",
        f"- recording sessions (a pause over {SESSION_GAP.seconds // 60} min starts a new one):",
    ]
    for s in sessions:
        lines.append(
            f"    - {s.start:%Y-%m-%d %H:%M}-{s.end:%H:%M}: {s.attempts} attempts, "
            f"{s.minutes:.0f} min"
        )
    lines += [
        f"- total: {session_minutes:.0f} min of recording for {successful} successful "
        f"demonstrations ({session_minutes * 60 / successful:.0f} s per successful "
        f"demonstration, including failed attempts and the time between attempts), of which "
        f"{teleop_minutes:.0f} min of teleoperation itself (simulated time of all attempts)",
        "",
        f"## Expert vs human: the first {count} successful demonstrations of each",
        "",
        "These are the demonstrations the networks with 100 demos learned from. Mean ± standard "
        "deviation over the demonstrations.",
        "",
        "| | expert | human |",
        "|---|---|---|",
        "| samples (control steps) in total | "
        + " | ".join(str(sum(round(d.duration_s * hz) for d in stats[src])) for src in SOURCES)
        + " |",
    ]
    for label, value in DEMO_ROWS:
        cells = [mean_std([value(d) for d in stats[src]]) for src in SOURCES]
        lines.append(f"| {label} | " + " | ".join(cells) + " |")
    clean = [sum(d.gripper_switches == 2 for d in stats[src]) for src in SOURCES]
    lines.append(
        "| demos with exactly 2 gripper command changes | "
        + " | ".join(f"{n} of {len(stats[src])}" for n, src in zip(clean, SOURCES, strict=True))
        + " |"
    )
    lines += [
        "",
        f"Without movement: the movement part of the action is shorter than {IDLE_ACTION} "
        "(of the maximum 1), i.e. under 3 cm/s. Gripper command changes: 2 = close once, open "
        "once; more = the gripper was opened and closed again. Change of the movement action: "
        "mean length of the difference between two consecutive actions (x, y, z in [-1, 1]); "
        "larger = less smooth.",
    ]
    return "\n".join(lines) + "\n"


# ----------------------------------------------------------------------------- charts
def plot_success_vs_demos(exp: Experiment, t: dict, suffix: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.6), sharey=True)
    for ax, model in zip(axes, MODELS, strict=True):
        for source in SOURCES:
            color = SOURCE_COLORS[source]
            rates = [exp.seed_rates(model, source, n) for n in exp.demos]
            for n, values in zip(exp.demos, rates, strict=True):
                ax.scatter([n] * len(values), values, s=16, color=color, alpha=0.35, linewidth=0)
            means = [float(np.mean(values)) for values in rates]
            ax.plot(
                exp.demos,
                means,
                color=color,
                linestyle=MODEL_LINES[model],
                marker="o",
                markersize=6,
                markeredgecolor=SURFACE,
                markeredgewidth=1.5,
                label=t[source],
                zorder=3,
            )
            ax.annotate(
                f"{means[-1]:.0f}%",
                (exp.demos[-1], means[-1]),
                xytext=(9, 0),
                textcoords="offset points",
                va="center",
                color=INK,
                fontsize=9.5,
            )
        ax.set_xscale("log")
        ax.set_xticks(exp.demos, [str(n) for n in exp.demos])
        ax.minorticks_off()
        ax.set_xlim(8, 150)
        ax.set_ylim(0, 106)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(t["demos"])
        ax.set_title(t[f"title_{model}"], loc="left")
    axes[0].set_ylabel(t["success"])
    axes[0].legend(loc="lower right", frameon=False, labelcolor=INK_2, handlelength=3.2)
    fig.suptitle(t["success_title"], x=0.01, y=1.04, ha="left", fontweight="bold", color=INK)
    fig.text(0.01, -0.04, t["success_note"], color=MUTED, fontsize=8.5)
    return save(fig, "success_vs_demos", suffix)


def plot_outcomes(exp: Experiment, t: dict, suffix: str) -> Path:
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.9), sharey=True)
    width, offset = 0.34, 0.19
    for ax, model in zip(axes, MODELS, strict=True):
        positions, labels = [], []
        for i, n in enumerate(exp.demos):
            for source, shift in zip(SOURCES, [-offset, offset], strict=True):
                counts = exp.outcomes(model, source, n)
                total = sum(counts.values())
                bottom = 0.0
                for outcome in OUTCOMES:
                    share = counts[outcome] / total * 100
                    ax.bar(
                        i + shift,
                        share,
                        width=width,
                        bottom=bottom,
                        color=OUTCOME_COLORS[outcome],
                        edgecolor=SURFACE,
                        linewidth=1.0,
                    )
                    bottom += share
                positions.append(i + shift)
                labels.append(t[f"{source}_short"])
            ax.text(
                i,
                -0.085,
                str(n),
                transform=ax.get_xaxis_transform(),
                ha="center",
                va="top",
                color=INK,
                fontsize=10,
            )
        ax.set_xticks(positions, labels, fontsize=8.5)
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="x", visible=False)
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_xlabel(t["outcomes_xlabel"], labelpad=24)
        ax.set_title(t[f"title_{model}"], loc="left")
    axes[0].set_ylabel(t["share"])
    names = {"success": t["success_outcome"]} | {o: t[o] for o in OUTCOMES if o != "success"}
    handles = [plt.Rectangle((0, 0), 1, 1, color=OUTCOME_COLORS[o]) for o in OUTCOMES]
    fig.legend(
        handles,
        [names[o] for o in OUTCOMES],
        ncol=4,
        loc="lower left",
        bbox_to_anchor=(0.01, 0.95),
        frameon=False,
        labelcolor=INK_2,
    )
    fig.suptitle(t["outcomes_title"], x=0.01, y=1.08, ha="left", fontweight="bold", color=INK)
    fig.text(0.01, -0.12, t["outcomes_note"], color=MUTED, fontsize=8.5)
    return save(fig, "outcomes", suffix)


def plot_durations(
    exp: Experiment, stats: dict[str, list[DemoStats]], t: dict, suffix: str
) -> Path:
    limit_s = exp.limit_s
    bins = np.arange(0, limit_s + 1, 1)
    demos = max(exp.demos)
    panels = [
        (t["durations_demos"], {s: [d.duration_s for d in stats[s]] for s in SOURCES}),
        (t["durations_policy"], {s: exp.successful_seconds("mlp", s, demos) for s in SOURCES}),
    ]
    fig, axes = plt.subplots(1, 2, figsize=(8.8, 3.4), sharex=True)
    for ax, (title, seconds) in zip(axes, panels, strict=True):
        for source in SOURCES:
            values = np.asarray(seconds[source])
            label = f"{t[source]}: {t['median']} {np.median(values):.1f} s"
            ax.hist(
                values,
                bins=bins,
                color=SOURCE_COLORS[source],
                alpha=0.85,
                label=label,
                edgecolor=SURFACE,
                linewidth=0.8,
            )
        ax.set_xlim(0, limit_s)
        ax.set_xlabel(t["seconds"])
        ax.set_title(title, loc="left")
        ax.legend(frameon=False, labelcolor=INK_2, fontsize=9)
    axes[0].set_ylabel(t["count"])
    fig.suptitle(t["durations_title"], x=0.01, y=1.04, ha="left", fontweight="bold", color=INK)
    return save(fig, "durations", suffix)


def plot_budget(budget: list[dict], exp: Experiment, t: dict, suffix: str) -> Path:
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    for model in MODELS:
        rows = sorted((r for r in budget if r["model"] == model), key=lambda r: int(r["updates"]))
        updates = [int(r["updates"]) / 1000 for r in rows]
        success = [float(r["success_rate"]) * 100 for r in rows]
        ax.plot(
            updates,
            success,
            color=ORANGE,
            linestyle=MODEL_LINES[model],
            marker="o",
            markersize=5,
            markeredgecolor=SURFACE,
            markeredgewidth=1.2,
            label=t[model],
        )
        chosen = exp.budgets[model] / 1000
        ax.axvline(chosen, color=MUTED, linewidth=1.0, linestyle=":", zorder=1)
        ax.text(
            chosen + 0.6,
            66,
            f"{t['chosen']}: {t[model]} {chosen:.0f}k",
            color=INK_2,
            fontsize=8.5,
            va="center",
        )
    ax.set_ylim(0, 70)
    ax.set_xlim(0, 58)
    ax.set_xlabel(t["updates"])
    ax.set_ylabel(t["val_success"])
    ax.legend(loc="upper left", frameon=False, labelcolor=INK_2, handlelength=3.2)
    ax.set_title(t["budget_title"], loc="left")
    ax.text(0, -0.25, t["budget_note"], transform=ax.transAxes, color=MUTED, fontsize=8.5)
    return save(fig, "budget", suffix)


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze the expert-vs-human comparison.")
    parser.add_argument("--lang", choices=["pl", "en"], default="pl")
    args = parser.parse_args()
    style()
    t = TEXT[args.lang]
    suffix = "" if args.lang == "pl" else "_en"

    exp = Experiment(
        read_csv(RESULTS_DIR / "models.csv"),
        read_csv(RESULTS_DIR / "episodes.csv"),
        load_config(ENV_CONFIG, PickPlaceConfig),
    )
    hz = read_metadata(DATASETS["human"])["env_config"]["control_hz"]  # of the recordings
    count = max(exp.demos)
    stats = {
        source: [demo_stats(episode, hz) for episode in first_successful(path, count)]
        for source, path in DATASETS.items()
    }

    (RESULTS_DIR / "stats.md").write_text(stats_markdown(exp), encoding="utf-8")
    (RESULTS_DIR / "demos.md").write_text(demos_markdown(stats, hz, count), encoding="utf-8")
    budget = read_csv(RESULTS_DIR / "budget_validation.csv")
    for path in [
        RESULTS_DIR / "stats.md",
        RESULTS_DIR / "demos.md",
        plot_success_vs_demos(exp, t, suffix),
        plot_outcomes(exp, t, suffix),
        plot_durations(exp, stats, t, suffix),
        plot_budget(budget, exp, t, suffix),
    ]:
        print(path)


if __name__ == "__main__":
    main()
