import numpy as np
import pytest

from gesture_bc.data.demo_stats import (
    demo_stats,
    recording_sessions,
    run_lengths,
    standing_still,
)
from gesture_bc.data.episode import Episode


def make_episode(actions: np.ndarray, tcp_pos: np.ndarray) -> Episode:
    steps = len(actions)
    return Episode(
        obs={"tcp_pos": tcp_pos.astype(np.float32)},
        actions=actions.astype(np.float32),
        executed_actions=actions.astype(np.float32),
        tcp_targets=tcp_pos.astype(np.float32),
        qpos=np.zeros((steps, 16)),
        qvel=np.zeros((steps, 15)),
        seed=0,
        success=True,
    )


def test_demo_stats_of_a_hand_made_episode():
    # 4 steps: move +x, stand still, stand still with the gripper closing, move +x again.
    actions = np.array([[1.0, 0, 0, -1], [0.0, 0, 0, -1], [0.0, 0, 0, 1], [1.0, 0, 0, 1]])
    tcp_pos = np.array([[0.0, 0, 0], [0.01, 0, 0], [0.01, 0, 0], [0.01, 0.02, 0]])
    stats = demo_stats(make_episode(actions, tcp_pos), control_hz=20)
    assert stats.duration_s == pytest.approx(0.2)
    assert stats.path_length_m == pytest.approx(0.03)
    assert stats.idle_fraction == pytest.approx(0.5)
    assert stats.gripper_switches == 1
    # Movement changes between steps: 1, 0, 1 -> mean 2/3.
    assert stats.action_change == pytest.approx(2 / 3)


def test_standing_still_uses_the_length_of_the_movement():
    move = np.array([[0.0, 0, 0], [0.06, 0.06, 0], [0.08, 0.08, 0], [0, 0, -1.0]])
    # Lengths 0, 0.085, 0.113, 1: only the first two are below the threshold 0.1.
    assert standing_still(move).tolist() == [True, True, False, False]


def test_run_lengths_of_true_values():
    assert run_lengths(np.array([], dtype=bool)) == []
    assert run_lengths(np.array([False, False])) == []
    assert run_lengths(np.array([True, True, False, True, True, True, False])) == [2, 3]
    assert run_lengths(np.array([False, True, False, True, True])) == [1, 2]  # one at the end


def test_attempts_are_grouped_into_sessions_by_long_pauses():
    attempts = [  # recorded_at = end of the attempt; 200 steps = 10 s at 20 Hz
        {"recorded_at": "2026-11-29T13:00:30", "num_steps": 200},
        {"recorded_at": "2026-11-29T13:01:00", "num_steps": 200},
        {"recorded_at": "2026-11-29T15:00:20", "num_steps": 400},  # 2 hours later
    ]
    sessions = recording_sessions(list(reversed(attempts)), control_hz=20)  # any order
    assert [s.attempts for s in sessions] == [2, 1]
    assert sessions[0].minutes == pytest.approx(40 / 60)  # 13:00:20 (start) to 13:01:00
    assert sessions[1].minutes == pytest.approx(20 / 60)
