"""How sure we are about a success rate measured on a limited number of test scenes.

A success rate measured on 100 test scenes is an estimate: 100 other scenes would give a
slightly different number. The bootstrap estimates how much it could differ, using only the
results we already have:
    1. draw 100 scenes WITH replacement from the 100 test scenes (some scenes come twice,
       some not at all) and compute the success rate on this new set;
    2. repeat 10,000 times;
    3. the middle 95% of these 10,000 rates is the 95% confidence interval.

The unit that is resampled is a SCENE, not an episode: the 3 networks of one condition (3
training seeds) are tested on the same scene, so their 3 results stay together.

Two conditions tested on the same scenes (e.g. expert vs human demos) are compared PAIRED:
every resample draws the same scenes for both, and the interval is computed for the
difference directly. A hard scene then counts against both sides, which removes the
scene-to-scene variation from the comparison. If the interval of the difference excludes 0,
the difference is not explained by the choice of test scenes.
"""

import numpy as np

NUM_RESAMPLES = 10_000
LEVEL = 0.95


def bootstrap_mean_ci(
    values, num_resamples: int = NUM_RESAMPLES, level: float = LEVEL, seed: int = 0
) -> tuple[float, float]:
    """Confidence interval of the mean of one value per scene, by resampling the scenes.

    values: e.g. the success rate of every scene (mean over training seeds) or, for a paired
    comparison, the difference between two conditions on every scene.
    seed fixes the random draws, so the interval is the same every time the analysis runs.
    """
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or len(values) == 0:
        raise ValueError("expected a non-empty 1-D array, one value per scene")
    rng = np.random.default_rng(seed)
    resampled = rng.integers(0, len(values), size=(num_resamples, len(values)))
    means = values[resampled].mean(axis=1)
    tail = (1.0 - level) / 2.0
    low, high = np.quantile(means, [tail, 1.0 - tail])
    return float(low), float(high)


def success_per_scene(
    episodes: list[dict], scenes: list[int], max_steps: int | None = None
) -> np.ndarray:
    """Success rate of every scene (in the order of ``scenes``), averaged over the networks.

    episodes: rows of episodes.csv of ONE condition, i.e. every network trained the same way;
    each row has "seed" (the test scene) and "success". Every scene must appear equally often,
    otherwise the conditions would not have been tested the same way.
    max_steps: the result for a SHORTER time limit, from the same episodes: a success counts
    only if it came within max_steps steps (rows then also need "steps"). This is exact: an
    episode ends at the step of its success, and the policy does not see the time limit, so
    the first max_steps steps of an episode are the same whatever the limit. (A longer limit
    cannot be computed this way: a failed episode was stopped, what comes next is unknown.)
    """
    results: dict[int, list[float]] = {scene: [] for scene in scenes}
    for row in episodes:
        success = str(row["success"]) in ("True", "1", "1.0")
        if max_steps is not None:
            success = success and int(row["steps"]) <= max_steps
        results[int(row["seed"])].append(float(success))
    counts = {len(values) for values in results.values()}
    if len(counts) != 1 or 0 in counts:
        raise ValueError(f"scenes tested unequally often: {sorted(counts)}")
    return np.array([np.mean(results[scene]) for scene in scenes])
