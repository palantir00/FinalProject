"""Turn recorded episodes into training arrays for behavior cloning."""

from dataclasses import dataclass

import numpy as np

from gesture_bc.data.episode import Episode


@dataclass
class BCArrays:
    """Samples for supervised learning: one row = one control step of one episode."""

    obs: np.ndarray  # (N, obs_dim) float32, entries concatenated in obs_keys order
    actions: np.ndarray  # (N, 4) float32, the demonstrator's actions
    episode_index: np.ndarray  # (N,) which episode a row came from

    def __len__(self) -> int:
        return len(self.actions)


def episodes_to_arrays(episodes: list[Episode], obs_keys: list[str]) -> BCArrays:
    obs = [np.concatenate([episode.obs[key] for key in obs_keys], axis=1) for episode in episodes]
    actions = [episode.actions for episode in episodes]
    index = [np.full(episode.num_steps, i) for i, episode in enumerate(episodes)]
    return BCArrays(
        obs=np.concatenate(obs).astype(np.float32),
        actions=np.concatenate(actions).astype(np.float32),
        episode_index=np.concatenate(index),
    )


@dataclass
class WindowArrays:
    """Samples for a policy with memory and action chunks: one row = one control step t.

    obs[i]      the last `history` observations, ending with the one at step t
    actions[i]  the next `chunk` actions, starting with the one at step t
    valid[i]    False for chunk steps after the end of the episode (padding, not learned)
    """

    obs: np.ndarray  # (N, history, obs_dim) float32
    actions: np.ndarray  # (N, chunk, 4) float32
    valid: np.ndarray  # (N, chunk) bool
    episode_index: np.ndarray  # (N,)

    def __len__(self) -> int:
        return len(self.actions)


def episodes_to_windows(
    episodes: list[Episode], obs_keys: list[str], history: int, chunk: int
) -> WindowArrays:
    """Observation histories and action chunks of every step.

    At the start of an episode the history is padded with the first observation (the policy
    does the same when it runs); at the end, missing actions are padded with the last one and
    marked invalid, so they do not enter the loss.
    """
    obs_windows, action_chunks, valids, indices = [], [], [], []
    for i, episode in enumerate(episodes):
        obs = np.concatenate([episode.obs[key] for key in obs_keys], axis=1)
        steps = np.arange(episode.num_steps)
        # Row t: steps t-history+1 .. t (clipped at 0) and t .. t+chunk-1 (clipped at the end).
        history_steps = np.clip(steps[:, None] + np.arange(1 - history, 1), 0, None)
        chunk_steps = steps[:, None] + np.arange(chunk)
        valids.append(chunk_steps < episode.num_steps)
        obs_windows.append(obs[history_steps])
        action_chunks.append(episode.actions[np.minimum(chunk_steps, episode.num_steps - 1)])
        indices.append(np.full(episode.num_steps, i))
    return WindowArrays(
        obs=np.concatenate(obs_windows).astype(np.float32),
        actions=np.concatenate(action_chunks).astype(np.float32),
        valid=np.concatenate(valids),
        episode_index=np.concatenate(indices),
    )


def split_episodes(
    episodes: list[Episode], val_fraction: float, seed: int
) -> tuple[list[Episode], list[Episode]]:
    """Random split into training and validation episodes.

    The split is by EPISODE, not by step: consecutive steps of one episode are nearly
    identical, so splitting steps would put near-copies of training samples into the
    validation set and make the validation loss look better than it really is.
    """
    order = np.random.default_rng(seed).permutation(len(episodes))
    num_val = max(1, round(len(episodes) * val_fraction))
    val_ids = set(order[:num_val].tolist())
    train = [episode for i, episode in enumerate(episodes) if i not in val_ids]
    val = [episode for i, episode in enumerate(episodes) if i in val_ids]
    return train, val
