"""Self-contained SB3 policy + feature-extractor classes used by the bundled
checkpoint. Importing this module is enough for `PPO.load(...)` to unpickle
the policy without pulling in the original `sim.*` package.
"""
from __future__ import annotations

import torch as th
import torch.nn as nn
from gymnasium import spaces

from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor


class TransformerExtractor(BaseFeaturesExtractor):
    """Self-attention over a COSMOS token sequence, then mean-pool + project."""

    def __init__(
        self,
        observation_space: spaces.Space,
        features_dim: int = 256,
        n_heads: int = 8,
        n_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__(observation_space, features_dim)
        obs_shape = observation_space.shape
        if obs_shape is None or len(obs_shape) not in (2, 3):
            raise ValueError(
                f"TransformerExtractor expects (seq_len, hidden_dim) or "
                f"(frames, seq_len, hidden_dim), got shape {obs_shape}."
            )
        hidden_dim = obs_shape[-1]
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=n_heads,
            dim_feedforward=hidden_dim,
            dropout=dropout,
            batch_first=True,
        )
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=n_layers)
        self.proj = nn.Linear(hidden_dim, features_dim)

    def forward(self, obs: th.Tensor) -> th.Tensor:
        if obs.ndim == 4:
            b, f, s, h = obs.shape
            obs = obs.reshape(b, f * s, h)
        out = self.transformer(obs)
        pooled = out.mean(dim=1)
        return self.proj(pooled)


class EmbeddingTransformerPPOPolicy(ActorCriticPolicy):
    """PPO policy that attends over the full COSMOS token sequence."""

    def __init__(self, observation_space, action_space, lr_schedule, **kwargs):
        kwargs.setdefault("features_extractor_class", TransformerExtractor)
        kwargs.setdefault(
            "features_extractor_kwargs",
            {"features_dim": 256, "n_heads": 8, "n_layers": 2},
        )
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)
