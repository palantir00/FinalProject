"""Behavior cloning: supervised training of a policy network on demonstrations.

Loss per predicted action:
    MSE(predicted movement, expert movement)                [3 numbers, normalized]
  + gripper_loss_weight * BCE(gripper logit, expert closed?) [binary decision]

The gripper is a yes/no decision, so it is learned as classification (binary cross-entropy)
instead of regressing the numbers -1 / +1.

Two models share this trainer, so they are trained and compared in exactly the same way:
    mlp          one sample = the current observation -> the action at this step
    transformer  one sample = the last `history` observations -> the next `chunk` actions;
                 chunk steps after the end of an episode are padding and do not count
"""

import csv
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
import yaml
from torch import nn

from gesture_bc.data.dataset import episodes_to_arrays, episodes_to_windows, split_episodes
from gesture_bc.data.hdf5_io import read_demos, read_metadata
from gesture_bc.data.normalization import Normalizer
from gesture_bc.models.mlp import MOVE_DIM, count_parameters
from gesture_bc.models.policy import build_model, save_checkpoint
from gesture_bc.utils.config import config_to_dict
from gesture_bc.utils.device import resolve_device
from gesture_bc.utils.provenance import git_commit
from gesture_bc.utils.seeding import seed_everything


@dataclass
class TrainConfig:
    """configs/train/mlp.yaml or configs/train/transformer.yaml can override every value."""

    dataset: str = "data/expert_100_noise0.3.hdf5"
    max_demos: int = 0  # use only the first N successful demos (0 = all), for data-size studies
    val_fraction: float = 0.1  # share of EPISODES used for validation
    split_seed: int = 0  # same train/val split for every training seed
    model: str = "mlp"  # "mlp" or "transformer"
    dropout: float = 0.1
    # MLP only
    hidden_sizes: tuple[int, ...] = (256, 256, 256)
    # Transformer only: observations seen and actions predicted [control steps of 50 ms]
    history: int = 10
    chunk: int = 20
    d_model: int = 64
    num_layers: int = 3
    num_heads: int = 4
    ff_dim: int = 224
    learning_rate: float = 1e-3
    weight_decay: float = 1e-4  # AdamW: pulls weights towards 0 (regularization)
    batch_size: int = 256
    # How long to train and which network to keep:
    #   num_updates = 0  up to max_epochs with early stopping; keep the best validation loss
    #   num_updates > 0  exactly this many gradient updates, whatever the dataset size; keep
    #                    the network from the end (the validation loss of human demonstrations
    #                    does not predict the success rate, see the notes, Phase 7)
    num_updates: int = 0
    max_epochs: int = 400
    patience: int = 40  # early stopping: stop after this many epochs without improvement (0 = off)
    # Also save the network after these epochs (epoch_0050.pt, ...), e.g. to measure how the
    # success rate changes with training time.
    snapshot_epochs: tuple[int, ...] = ()
    gripper_loss_weight: float = 1.0
    device: str = "auto"
    seed: int = 0  # training seed: network initialization and batch order


@dataclass
class TrainResult:
    run_dir: Path
    checkpoint: Path  # the network to evaluate: best.pt (early stopping) or last.pt (fixed budget)
    num_updates: int  # gradient updates done
    best_epoch: int
    best_val_loss: float
    final_val_loss: float  # of the network from the end of training (last.pt)
    epochs_run: int
    num_parameters: int
    num_train_samples: int
    seconds: float


def _losses(model, obs, move, closed, valid, gripper_weight):
    """Loss and metrics of one batch.

    valid = None: one action per sample (MLP), plain means. Otherwise a (batch, chunk) mask:
    averages only over real chunk steps, the padding after an episode's end is ignored.
    """
    output = model(obs)
    predicted_move, logit = output[..., :MOVE_DIM], output[..., MOVE_DIM]
    correct = ((logit > 0).float() == closed).float()
    if valid is None:
        move_loss = nn.functional.mse_loss(predicted_move, move)
        gripper_loss = nn.functional.binary_cross_entropy_with_logits(logit, closed)
        gripper_accuracy = correct.mean()
    else:
        weight = valid.float()
        count = weight.sum()
        move_loss = (((predicted_move - move) ** 2).mean(dim=-1) * weight).sum() / count
        bce = nn.functional.binary_cross_entropy_with_logits(logit, closed, reduction="none")
        gripper_loss = (bce * weight).sum() / count
        gripper_accuracy = (correct * weight).sum() / count
    return move_loss + gripper_weight * gripper_loss, move_loss, gripper_loss, gripper_accuracy


def model_config_for(config: TrainConfig, obs_dim: int) -> dict:
    """The architecture description stored in the checkpoint (see build_model)."""
    if config.model == "mlp":
        return {
            "type": "mlp",
            "obs_dim": obs_dim,
            "hidden_sizes": list(config.hidden_sizes),
            "dropout": config.dropout,
        }
    if config.model == "transformer":
        return {
            "type": "transformer",
            "obs_dim": obs_dim,
            "history": config.history,
            "chunk": config.chunk,
            "d_model": config.d_model,
            "num_layers": config.num_layers,
            "num_heads": config.num_heads,
            "ff_dim": config.ff_dim,
            "dropout": config.dropout,
        }
    raise ValueError(f"unknown model {config.model!r} (use 'mlp' or 'transformer')")


def train(config: TrainConfig, run_dir: str | Path) -> TrainResult:
    """Train one policy; writes config.yaml, metrics.csv, best.pt and summary.json to run_dir."""
    start = time.perf_counter()
    run_dir = Path(run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed)
    device = resolve_device(config.device)

    # 1) Data: successful demos only, split by episode, normalization from the train split.
    metadata = read_metadata(config.dataset)
    obs_keys = metadata["obs_keys"]
    episodes = [episode for episode in read_demos(config.dataset) if episode.success]
    if config.max_demos:
        episodes = episodes[: config.max_demos]
    train_episodes, val_episodes = split_episodes(episodes, config.val_fraction, config.split_seed)
    # Normalization statistics always come from the individual steps of the training split.
    train_steps = episodes_to_arrays(train_episodes, obs_keys)
    obs_normalizer = Normalizer.fit(train_steps.obs)
    move_normalizer = Normalizer.fit(train_steps.actions[:, :MOVE_DIM])
    model_config = model_config_for(config, obs_dim=train_steps.obs.shape[1])
    if config.model == "mlp":
        train_data, val_data = train_steps, episodes_to_arrays(val_episodes, obs_keys)
    else:
        windows = (obs_keys, config.history, config.chunk)
        train_data = episodes_to_windows(train_episodes, *windows)
        val_data = episodes_to_windows(val_episodes, *windows)

    def to_tensors(data):
        obs = torch.from_numpy(obs_normalizer.normalize(data.obs)).to(device)
        move = torch.from_numpy(move_normalizer.normalize(data.actions[..., :MOVE_DIM])).to(device)
        closed = torch.from_numpy((data.actions[..., MOVE_DIM] > 0).astype(np.float32)).to(device)
        valid = getattr(data, "valid", None)  # only windows have padding to mask
        valid = None if valid is None else torch.from_numpy(valid).to(device)
        return obs, move, closed, valid

    # The whole dataset is a few MB: keep it on the GPU and draw batches there directly.
    train_obs, train_move, train_closed, train_valid = to_tensors(train_data)
    val_obs, val_move, val_closed, val_valid = to_tensors(val_data)

    # 2) Model and optimizer.
    model = build_model(model_config).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay
    )
    checkpoint_metadata = {
        "git_commit": git_commit(),
        "dataset": config.dataset,
        "dataset_git_commit": metadata.get("git_commit"),
        "train_config": config_to_dict(config),
        "num_train_episodes": len(train_episodes),
        "num_val_episodes": len(val_episodes),
    }
    with open(run_dir / "config.yaml", "w", encoding="utf-8") as file:
        yaml.safe_dump(config_to_dict(config), file, sort_keys=False)

    def save(name: str, epoch: int, val_loss: float) -> None:
        save_checkpoint(
            run_dir / name,
            model,
            model_config,
            obs_keys,
            obs_normalizer,
            move_normalizer,
            {**checkpoint_metadata, "epoch": epoch, "val_loss": val_loss},
        )

    # 3) Training loop: early stopping on the validation loss, or a fixed number of updates.
    best_val, best_epoch, epochs_without_improvement = float("inf"), -1, 0
    num_train = len(train_obs)
    fixed_budget = config.num_updates > 0
    max_epochs = config.max_epochs
    if fixed_budget:  # enough epochs for the budget; the last one may stop halfway
        max_epochs = math.ceil(config.num_updates / math.ceil(num_train / config.batch_size))
    updates = 0
    columns = [
        "epoch",
        "train_loss",
        "val_loss",
        "val_move_mse",
        "val_gripper_bce",
        "val_gripper_acc",
    ]
    with open(run_dir / "metrics.csv", "w", newline="", encoding="utf-8") as metrics_file:
        writer = csv.DictWriter(metrics_file, fieldnames=columns)
        writer.writeheader()
        for epoch in range(max_epochs):
            model.train()  # dropout on
            order = torch.randperm(num_train, device=device)
            epoch_loss, epoch_samples = 0.0, 0
            for first in range(0, num_train, config.batch_size):
                if fixed_budget and updates == config.num_updates:
                    break
                batch = order[first : first + config.batch_size]
                loss, *_ = _losses(
                    model,
                    train_obs[batch],
                    train_move[batch],
                    train_closed[batch],
                    None if train_valid is None else train_valid[batch],
                    config.gripper_loss_weight,
                )
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                updates += 1
                epoch_loss += loss.item() * len(batch)
                epoch_samples += len(batch)

            model.eval()  # dropout off
            with torch.no_grad():
                val_loss, move_mse, gripper_bce, gripper_acc = _losses(
                    model, val_obs, val_move, val_closed, val_valid, config.gripper_loss_weight
                )
            writer.writerow(
                {
                    "epoch": epoch,
                    "train_loss": round(epoch_loss / epoch_samples, 6),
                    "val_loss": round(val_loss.item(), 6),
                    "val_move_mse": round(move_mse.item(), 6),
                    "val_gripper_bce": round(gripper_bce.item(), 6),
                    "val_gripper_acc": round(gripper_acc.item(), 6),
                }
            )

            if epoch + 1 in config.snapshot_epochs:
                save(f"epoch_{epoch + 1:04d}.pt", epoch, val_loss.item())
            if val_loss.item() < best_val:
                best_val, best_epoch, epochs_without_improvement = val_loss.item(), epoch, 0
                save("best.pt", epoch, best_val)
            else:
                epochs_without_improvement += 1
                if (
                    not fixed_budget
                    and config.patience
                    and epochs_without_improvement >= config.patience
                ):
                    break
        save("last.pt", epoch, val_loss.item())  # the network at the end of training

    result = TrainResult(
        run_dir=run_dir,
        checkpoint=run_dir / ("last.pt" if fixed_budget else "best.pt"),
        num_updates=updates,
        best_epoch=best_epoch,
        best_val_loss=best_val,
        final_val_loss=val_loss.item(),
        epochs_run=epoch + 1,
        num_parameters=count_parameters(model),
        num_train_samples=num_train,
        seconds=time.perf_counter() - start,
    )
    summary = {
        **result.__dict__,
        "run_dir": str(run_dir),
        "checkpoint": str(result.checkpoint),
        "device": str(device),
    }
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return result
