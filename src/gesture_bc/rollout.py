"""Record episodes: every demonstrator and every policy is recorded in exactly the same way.

EpisodeRecorder   steps the environment and keeps everything the data file stores; used
                  by run_episode and by live hand teleoperation (scripts/record_demos.py)
run_episode       one complete episode of a policy (scripted expert, neural network)
replay_episode    re-simulate a recorded episode and check that nothing differs
"""

from collections.abc import Callable
from typing import Protocol

import numpy as np

from gesture_bc.data.episode import Episode
from gesture_bc.sim.pick_place_env import PickPlaceEnv

# Second number of the noise generator's seed. Seeding the noise with the episode seed
# alone would give exactly the same random stream as the environment's generator
# (both are numpy PCG64 seeded with the same number), so noise and spawn positions would be
# correlated. A pair (seed, 1) gives an independent stream that is still reproducible.
NOISE_STREAM = 1


class Policy(Protocol):
    """Anything that can act in the environment: scripted expert, human, neural network."""

    def reset(self) -> None: ...

    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray: ...


# Called after reset and after every step, e.g. to render video frames.
Observer = Callable[[PickPlaceEnv, dict[str, np.ndarray], dict], None]


class EpisodeRecorder:
    """Steps the environment and records each step; ``episode()`` returns the result.

    Create it right after ``env.reset(seed=seed)``: a replay starts from that reset, so no
    step may happen between the reset and the first recorded step.
    """

    def __init__(self, env: PickPlaceEnv, seed: int):
        self.env = env
        self.seed = seed
        self._obs: dict[str, list[np.ndarray]] = {}
        self._actions, self._executed, self._tcp_targets = [], [], []
        self._qpos, self._qvel = [], []
        self._success = False

    @property
    def num_steps(self) -> int:
        return len(self._actions)

    def step(
        self,
        obs: dict[str, np.ndarray],
        action: np.ndarray,
        executed: np.ndarray | None = None,
    ) -> tuple[dict[str, np.ndarray], bool, bool, dict]:
        """Execute one action and record it.

        obs = the observation the demonstrator acted on, action = what it chose (what a
        policy learns), executed = what is sent to the environment (default: the action).
        Returns (next observation, terminated, truncated, info).
        """
        # float32 = the precision stored in the file; the environment executes exactly the
        # stored numbers, so a replay from the file is bit-for-bit identical.
        action = np.asarray(action, dtype=np.float32)
        executed = action.copy() if executed is None else np.asarray(executed, dtype=np.float32)
        state_qpos, state_qvel = self.env.data.qpos.copy(), self.env.data.qvel.copy()
        next_obs, _, terminated, truncated, info = self.env.step(executed)

        for key, value in obs.items():
            self._obs.setdefault(key, []).append(value)
        self._actions.append(action)
        self._executed.append(executed)
        self._tcp_targets.append(info["tcp_target"])
        self._qpos.append(state_qpos)
        self._qvel.append(state_qvel)
        self._success = bool(info["is_success"])
        return next_obs, terminated, truncated, info

    def episode(self) -> Episode:
        return Episode(
            obs={key: np.array(values, dtype=np.float32) for key, values in self._obs.items()},
            actions=np.array(self._actions, dtype=np.float32),
            executed_actions=np.array(self._executed, dtype=np.float32),
            tcp_targets=np.array(self._tcp_targets, dtype=np.float32),
            qpos=np.array(self._qpos),
            qvel=np.array(self._qvel),
            seed=self.seed,
            success=self._success,
        )


def run_episode(
    env: PickPlaceEnv,
    policy: Policy,
    seed: int,
    noise_std: float = 0.0,
    observer: Observer | None = None,
) -> Episode:
    """Reset the environment with ``seed`` and let ``policy`` act until the episode ends.

    noise_std > 0 adds Gaussian noise to the executed movement (not to the recorded action):
    the demonstrator then also shows how to recover from small deviations (DART, Laskey et
    al. 2017), which makes behavior cloning more robust.
    """
    obs, info = env.reset(seed=seed)
    policy.reset()
    noise_rng = np.random.default_rng((seed, NOISE_STREAM))
    if observer is not None:
        observer(env, obs, info)

    recorder = EpisodeRecorder(env, seed)
    while True:
        action = np.asarray(policy.act(obs), dtype=np.float32)
        executed = action.copy()
        if noise_std > 0:
            noisy = executed[:3] + noise_rng.normal(0.0, noise_std, 3)
            executed[:3] = np.clip(noisy, -1.0, 1.0)
        obs, terminated, truncated, info = recorder.step(obs, action, executed)
        if observer is not None:
            observer(env, obs, info)
        if terminated or truncated:
            break
    return recorder.episode()


def replay_episode(env: PickPlaceEnv, episode: Episode) -> float:
    """Re-simulate an episode from its seed and executed actions.

    Returns the largest difference between the recorded and the re-simulated observations.
    The simulation is deterministic, so this should be 0: a check that the data file really
    describes what happened (and that nothing in the pipeline adds hidden randomness).
    """
    obs, _ = env.reset(seed=episode.seed)
    largest_difference = 0.0
    for t, action in enumerate(episode.executed_actions):
        for key, values in episode.obs.items():
            difference = np.max(np.abs(obs[key] - values[t]))
            largest_difference = max(largest_difference, float(difference))
        obs, *_ = env.step(action)
    return largest_difference
