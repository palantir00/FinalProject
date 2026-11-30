"""Trained networks wrapped as a Policy (reset / act), plus checkpoint files.

NeuralPolicy    MLP: current observation -> one action
ChunkingPolicy  Transformer: observation history -> a chunk of future actions, executed
                with temporal ensembling
"""

from collections import deque
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from gesture_bc.data.normalization import Normalizer
from gesture_bc.models.mlp import MLP, MOVE_DIM
from gesture_bc.models.transformer import ChunkTransformer
from gesture_bc.sim.pick_place_env import flatten_observation
from gesture_bc.utils.device import resolve_device


def build_model(config: dict[str, Any]) -> nn.Module:
    """Create an untrained network from its description (stored in every checkpoint)."""
    if config["type"] == "mlp":
        return MLP(config["obs_dim"], tuple(config["hidden_sizes"]), config["dropout"])
    if config["type"] == "transformer":
        return ChunkTransformer(
            config["obs_dim"],
            config["history"],
            config["chunk"],
            config["d_model"],
            config["num_layers"],
            config["num_heads"],
            config["ff_dim"],
            config["dropout"],
        )
    raise ValueError(f"unknown model type {config['type']!r}")


class NeuralPolicy:
    """Runs the network on one observation at a time, like the expert did.

    observation dict -> flat vector -> normalize -> network -> denormalize movement,
    clip to [-1, 1], gripper = close if logit > 0.
    """

    def __init__(
        self,
        model: MLP,
        obs_keys: list[str],
        obs_normalizer: Normalizer,
        move_normalizer: Normalizer,
        device: torch.device,
    ):
        self.model = model.to(device).eval()  # eval(): dropout off
        self.obs_keys = obs_keys
        self.obs_normalizer = obs_normalizer
        self.move_normalizer = move_normalizer
        self.device = device

    def reset(self) -> None:
        pass  # the MLP has no memory between steps

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        x = self.obs_normalizer.normalize(flatten_observation(obs, self.obs_keys))
        output = self.model(torch.from_numpy(x).unsqueeze(0).to(self.device))[0].cpu().numpy()
        move = np.clip(self.move_normalizer.denormalize(output[:MOVE_DIM]), -1.0, 1.0)
        gripper = 1.0 if output[MOVE_DIM] > 0 else -1.0
        return np.append(move, gripper).astype(np.float32)


class ChunkingPolicy:
    """Runs the Transformer at every step and blends its overlapping action chunks.

    Every step the network predicts actions for steps t .. t+chunk-1, so for the current step
    there are up to `chunk` predictions, made at different times. Temporal ensembling (ACT)
    executes their weighted average, with weight exp(-ensemble_decay * i) for the i-th
    prediction counted from the oldest. Averaging overlapping plans makes the motion smooth
    while every step still uses the newest observation.
    """

    def __init__(
        self,
        model: ChunkTransformer,
        obs_keys: list[str],
        obs_normalizer: Normalizer,
        move_normalizer: Normalizer,
        device: torch.device,
        history: int,
        chunk: int,
        ensemble_decay: float = 0.01,
    ):
        self.model = model.to(device).eval()
        self.obs_keys = obs_keys
        self.obs_normalizer = obs_normalizer
        self.move_normalizer = move_normalizer
        self.device = device
        self.history = history
        self.chunk = chunk
        self.ensemble_decay = ensemble_decay
        self.reset()

    def reset(self) -> None:
        self._observations: deque[np.ndarray] = deque(maxlen=self.history)
        self._plans: deque[tuple[int, np.ndarray, np.ndarray]] = deque()  # (step, moves, logits)
        self._step = 0

    @torch.no_grad()
    def act(self, obs: dict[str, np.ndarray]) -> np.ndarray:
        x = self.obs_normalizer.normalize(flatten_observation(obs, self.obs_keys))
        if not self._observations:  # start of an episode: pad the history, as in training
            self._observations.extend([x] * self.history)
        self._observations.append(x)
        window = torch.from_numpy(np.stack(self._observations)).unsqueeze(0).to(self.device)
        output = self.model(window)[0].cpu().numpy()  # (chunk, 4)
        moves = self.move_normalizer.denormalize(output[:, :MOVE_DIM])
        self._plans.append((self._step, moves, output[:, MOVE_DIM]))
        while self._step - self._plans[0][0] >= self.chunk:  # plans that no longer reach now
            self._plans.popleft()

        # Each plan's entry for the current step; oldest plan first.
        offsets = [self._step - start for start, _, _ in self._plans]
        weights = np.exp(-self.ensemble_decay * np.arange(len(self._plans)))
        weights /= weights.sum()
        move = sum(w * plan[1][k] for w, plan, k in zip(weights, self._plans, offsets, strict=True))
        logit = sum(
            w * plan[2][k] for w, plan, k in zip(weights, self._plans, offsets, strict=True)
        )
        self._step += 1
        gripper = 1.0 if logit > 0 else -1.0
        return np.append(np.clip(move, -1.0, 1.0), gripper).astype(np.float32)


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    model_config: dict[str, Any],
    obs_keys: list[str],
    obs_normalizer: Normalizer,
    move_normalizer: Normalizer,
    metadata: dict[str, Any],
) -> None:
    """Everything needed to run the policy later: weights, architecture, normalization."""
    torch.save(
        {
            "model_state": model.state_dict(),
            "model_config": model_config,
            "obs_keys": obs_keys,
            "obs_normalizer": obs_normalizer.to_dict(),
            "move_normalizer": move_normalizer.to_dict(),
            "metadata": metadata,
        },
        path,
    )


def load_checkpoint(path: str | Path) -> dict[str, Any]:
    # weights_only=True: only tensors and plain Python values are loaded, never arbitrary code.
    return torch.load(path, map_location="cpu", weights_only=True)


def load_policy(path: str | Path, device: str = "cpu") -> NeuralPolicy | ChunkingPolicy:
    checkpoint = load_checkpoint(path)
    config = checkpoint["model_config"]
    model = build_model(config)
    model.load_state_dict(checkpoint["model_state"])
    common = (
        model,
        checkpoint["obs_keys"],
        Normalizer.from_dict(checkpoint["obs_normalizer"]),
        Normalizer.from_dict(checkpoint["move_normalizer"]),
        resolve_device(device),
    )
    if config["type"] == "transformer":
        return ChunkingPolicy(*common, history=config["history"], chunk=config["chunk"])
    return NeuralPolicy(*common)
