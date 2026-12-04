import numpy as np
import pytest

from gesture_bc.eval.statistics import bootstrap_mean_ci, success_per_scene


def test_identical_scenes_give_a_zero_width_interval():
    # Every scene has the same value: resampling the scenes cannot change the mean.
    assert bootstrap_mean_ci(np.full(100, 0.4)) == pytest.approx((0.4, 0.4))


def test_interval_contains_the_mean_and_is_reproducible():
    values = np.random.default_rng(1).uniform(size=100)
    low, high = bootstrap_mean_ci(values)
    assert low < values.mean() < high
    assert bootstrap_mean_ci(values) == (low, high)  # the same draws every time


def width(values) -> float:
    low, high = bootstrap_mean_ci(values)
    return high - low


def test_interval_shrinks_with_more_scenes():
    rng = np.random.default_rng(2)
    few = rng.integers(0, 2, size=25).astype(float)
    many = np.tile(few, 16)  # the same mix of successes, 16x more scenes
    assert width(many) < width(few) / 2  # 16x more scenes -> about 4x narrower


def test_interval_matches_the_binomial_spread():
    # 100 scenes, 50% success: the textbook 95% interval is about +-1.96 * 5% = +-9.8 pp.
    values = np.array([1.0, 0.0] * 50)
    low, high = bootstrap_mean_ci(values)
    assert low == pytest.approx(0.40, abs=0.02)
    assert high == pytest.approx(0.60, abs=0.02)


def test_success_per_scene_averages_the_networks():
    rows = [
        {"seed": "7", "success": "True"},
        {"seed": "7", "success": "False"},
        {"seed": "3", "success": "True"},
        {"seed": "3", "success": "True"},
    ]
    assert success_per_scene(rows, [3, 7]).tolist() == [1.0, 0.5]


def test_success_per_scene_with_a_shorter_time_limit():
    rows = [
        {"seed": "3", "success": "True", "steps": "400"},
        {"seed": "3", "success": "True", "steps": "550"},  # succeeded only after step 500
        {"seed": "7", "success": "True", "steps": "500"},  # exactly at the limit still counts
        {"seed": "7", "success": "False", "steps": "600"},
    ]
    assert success_per_scene(rows, [3, 7]).tolist() == [1.0, 0.5]
    assert success_per_scene(rows, [3, 7], max_steps=500).tolist() == [0.5, 0.5]


def test_success_per_scene_rejects_unequal_testing():
    rows = [{"seed": "3", "success": "True"}, {"seed": "3", "success": "True"},
            {"seed": "7", "success": "True"}]  # fmt: skip
    with pytest.raises(ValueError, match="unequally"):
        success_per_scene(rows, [3, 7])
