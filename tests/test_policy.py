import numpy as np
import pytest
import torch

from gesture_bc.data.normalization import Normalizer
from gesture_bc.models.mlp import MLP, count_parameters
from gesture_bc.models.policy import (
    ChunkingPolicy,
    NeuralPolicy,
    build_model,
    load_policy,
    save_checkpoint,
)
from gesture_bc.models.transformer import ChunkTransformer
from gesture_bc.sim.pick_place_env import PickPlaceEnv


@pytest.fixture(scope="module")
def env() -> PickPlaceEnv:
    return PickPlaceEnv()


def identity_normalizer(size: int) -> Normalizer:
    return Normalizer(np.zeros(size, np.float32), np.ones(size, np.float32))


def test_mlp_shapes_and_size():
    model = MLP(obs_dim=19)
    assert model(torch.zeros(5, 19)).shape == (5, 4)  # 3 movement numbers + gripper logit
    # 19*256+256 + 2*(256*256+256) + 256*4+4: the size reported in the thesis
    assert count_parameters(model) == 137_732


def test_policy_returns_a_valid_action(env):
    torch.manual_seed(0)
    obs, _ = env.reset(seed=0)
    policy = NeuralPolicy(
        MLP(19), env.obs_keys, identity_normalizer(19), identity_normalizer(3), torch.device("cpu")
    )
    action = policy.act(obs)
    assert action.shape == (4,) and action.dtype == np.float32
    assert np.all(np.abs(action[:3]) <= 1.0)
    assert action[3] in (-1.0, 1.0)


def test_checkpoint_round_trip_gives_identical_actions(env, tmp_path):
    torch.manual_seed(1)
    model = MLP(19, hidden_sizes=(32, 32), dropout=0.0)
    obs_norm = Normalizer.fit(np.random.default_rng(0).normal(size=(50, 19)).astype(np.float32))
    move_norm = Normalizer.fit(np.random.default_rng(1).normal(size=(50, 3)).astype(np.float32))
    original = NeuralPolicy(model, env.obs_keys, obs_norm, move_norm, torch.device("cpu"))
    path = tmp_path / "policy.pt"
    config = {"type": "mlp", "obs_dim": 19, "hidden_sizes": [32, 32], "dropout": 0.0}
    save_checkpoint(path, model, config, env.obs_keys, obs_norm, move_norm, {"note": "test"})

    restored = load_policy(path, "cpu")
    obs, _ = env.reset(seed=3)
    np.testing.assert_array_equal(original.act(obs), restored.act(obs))


# --- Transformer with history and action chunks ------------------------------------------------


def test_transformer_shapes_and_size_comparable_to_the_mlp():
    model = ChunkTransformer(obs_dim=19, history=10, chunk=20)
    assert model(torch.zeros(5, 10, 19)).shape == (5, 20, 4)  # 20 future actions per sample
    # A fair comparison needs networks of similar size: within 5 % of the MLP's 137,732.
    assert abs(count_parameters(model) / 137_732 - 1) < 0.05


class FixedPlans(torch.nn.Module):
    """A fake chunk model: at its n-th call it plans the movement n for every chunk step."""

    def __init__(self, chunk: int):
        super().__init__()
        self.chunk, self.calls = chunk, 0

    def forward(self, obs):
        self.calls += 1
        output = torch.full((1, self.chunk, 4), 0.1 * self.calls)
        output[..., 3] = -1.0  # gripper logit: open
        return output


def test_temporal_ensembling_averages_the_overlapping_plans(env):
    policy = ChunkingPolicy(
        FixedPlans(chunk=3),
        env.obs_keys,
        identity_normalizer(19),
        identity_normalizer(3),
        torch.device("cpu"),
        history=2,
        chunk=3,
        ensemble_decay=0.0,  # equal weights: a plain average
    )
    obs, _ = env.reset(seed=0)
    moves = [policy.act(obs)[0] for _ in range(5)]
    # Step t is covered by the plans made at steps max(0, t-2) .. t (plan n moves 0.1 * n).
    np.testing.assert_allclose(moves, [0.1, 0.15, 0.2, 0.3, 0.4], atol=1e-6)
    policy.reset()  # a new episode forgets the old plans and the history
    np.testing.assert_allclose(policy.act(obs)[0], 0.6, atol=1e-6)


def test_transformer_checkpoint_round_trip_gives_identical_actions(env, tmp_path):
    torch.manual_seed(2)
    config = {
        "type": "transformer",
        "obs_dim": 19,
        "history": 4,
        "chunk": 5,
        "d_model": 16,
        "num_layers": 1,
        "num_heads": 2,
        "ff_dim": 32,
        "dropout": 0.0,
    }
    model = build_model(config)
    norm_obs, norm_move = identity_normalizer(19), identity_normalizer(3)
    original = ChunkingPolicy(
        model, env.obs_keys, norm_obs, norm_move, torch.device("cpu"), history=4, chunk=5
    )
    path = tmp_path / "transformer.pt"
    save_checkpoint(path, model, config, env.obs_keys, norm_obs, norm_move, {"note": "test"})

    restored = load_policy(path, "cpu")
    assert isinstance(restored, ChunkingPolicy)
    obs, _ = env.reset(seed=3)
    for _ in range(3):  # several steps: the history and the plans must behave the same
        np.testing.assert_array_equal(original.act(obs), restored.act(obs))
