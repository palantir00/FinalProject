"""Numbers that describe HOW a demonstration was performed, and how it was recorded.

Used to compare the scripted expert's demonstrations with the human's (Phase 8): a network
learns to imitate exactly what is in the data, so differences here explain differences in
what the networks learn.
"""

from dataclasses import dataclass
from datetime import datetime, timedelta

import numpy as np

from gesture_bc.data.episode import Episode

# An action whose movement part (x, y, z, each in [-1, 1]) is shorter than this counts as
# standing still: below 0.1 * max_step_m = 1.5 mm per step = 3 cm/s at 20 Hz.
IDLE_ACTION = 0.1
# A pause between two recorded attempts longer than this starts a new recording session.
SESSION_GAP = timedelta(minutes=10)


@dataclass
class DemoStats:
    duration_s: float  # length of the demonstration
    path_length_m: float  # distance travelled by the gripper (TCP)
    idle_fraction: float  # share of steps in which the demonstrator did not move the gripper
    gripper_switches: int  # how often the gripper command changed (open <-> close)
    action_change: float  # mean size of the change of the movement action between steps


def standing_still(move: np.ndarray) -> np.ndarray:
    """For every step (row of x, y, z movement actions): True if it counts as standing still."""
    return np.linalg.norm(move, axis=1) < IDLE_ACTION


def run_lengths(flags: np.ndarray) -> list[int]:
    """Lengths of the runs of consecutive True values, in order: e.g. of every standstill."""
    lengths, current = [], 0
    for flag in flags:
        if flag:
            current += 1
        elif current:
            lengths.append(current)
            current = 0
    if current:
        lengths.append(current)
    return lengths


def demo_stats(episode: Episode, control_hz: float) -> DemoStats:
    move = episode.actions[:, :3]
    closed = episode.actions[:, 3] > 0  # the environment closes the gripper for action > 0
    tcp = episode.obs["tcp_pos"]
    return DemoStats(
        duration_s=episode.num_steps / control_hz,
        path_length_m=float(np.linalg.norm(np.diff(tcp, axis=0), axis=1).sum()),
        idle_fraction=float(np.mean(standing_still(move))),
        gripper_switches=int(np.count_nonzero(closed[1:] != closed[:-1])),
        action_change=float(np.linalg.norm(np.diff(move, axis=0), axis=1).mean()),
    )


@dataclass
class Session:
    start: datetime
    end: datetime
    attempts: int

    @property
    def minutes(self) -> float:
        return (self.end - self.start).total_seconds() / 60


def recording_sessions(attempts: list[dict], control_hz: float) -> list[Session]:
    """Group recorded attempts into sessions by the pauses between them.

    attempts: attributes of every recorded attempt (read_demo_attributes), each with
    "recorded_at" (when the attempt ended and was saved, ISO text) and "num_steps". The
    recording runs in real time, so an attempt started num_steps / control_hz earlier.
    A session lasts from the start of its first attempt to the end of its last one, so it
    includes everything around the attempts: reading the scene, placing the hand, saving.
    """
    sessions: list[Session] = []
    for attrs in sorted(attempts, key=lambda a: a["recorded_at"]):
        end = datetime.fromisoformat(attrs["recorded_at"])
        start = end - timedelta(seconds=attrs["num_steps"] / control_hz)
        if sessions and start - sessions[-1].end <= SESSION_GAP:
            sessions[-1].end = end
            sessions[-1].attempts += 1
        else:
            sessions.append(Session(start, end, 1))
    return sessions
