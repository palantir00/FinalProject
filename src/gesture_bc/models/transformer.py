"""Transformer policy with observation history and action chunking (ACT-style, without CVAE).

Zhao et al., "Learning Fine-Grained Bimanual Manipulation with Low-Cost Hardware" (ACT), 2023.
Like ACT, the network sees the recent past and predicts a whole chunk of future actions.
Unlike ACT it has no CVAE (latent variable): first the plain version is measured; a CVAE is
added only if the results show it is needed.

Tokens (all of size d_model):
    history obs tokens   one per past observation, t-history+1 .. t   (linear embedding)
    chunk query tokens   one per future action, t .. t+chunk-1         (learned vectors)
A Transformer encoder lets every token attend to every other one; the output at query token k
is turned into action t+k. Learned position vectors tell the network which token is which.
"""

import torch
from torch import nn

from gesture_bc.models.mlp import OUTPUT_DIM


class ChunkTransformer(nn.Module):
    """Input: (batch, history, obs_dim) normalized observations.
    Output: (batch, chunk, 4) normalized movements (3) and gripper logits (1)."""

    def __init__(
        self,
        obs_dim: int,
        history: int,
        chunk: int,
        d_model: int = 64,
        num_layers: int = 3,
        num_heads: int = 4,
        ff_dim: int = 224,
        dropout: float = 0.1,
    ):
        super().__init__()
        self.history = history
        self.obs_embedding = nn.Linear(obs_dim, d_model)
        self.queries = nn.Parameter(torch.randn(chunk, d_model) * 0.02)
        self.positions = nn.Parameter(torch.randn(history + chunk, d_model) * 0.02)
        layer = nn.TransformerEncoderLayer(
            d_model,
            num_heads,
            ff_dim,
            dropout,
            batch_first=True,  # tensors are (batch, tokens, features)
            norm_first=True,  # layer normalization before attention: more stable training
        )
        self.encoder = nn.TransformerEncoder(layer, num_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, OUTPUT_DIM)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        queries = self.queries.expand(obs.shape[0], -1, -1)
        tokens = torch.cat([self.obs_embedding(obs), queries], dim=1) + self.positions
        encoded = self.encoder(tokens)[:, self.history :]  # keep the query tokens
        return self.head(self.norm(encoded))
