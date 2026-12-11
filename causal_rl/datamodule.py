"""Supervised data from causal environments."""

from pathlib import Path

import lightning as L
import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset

from causal_rl import utils
from causal_rl.configurable import configurable
from causal_rl.environments.causal_env import CausalEnv


def transitions(states: np.ndarray, graphs: np.ndarray) -> tuple[torch.Tensor, ...]:
    """Flatten rollouts into (state, graph, next_state), never pairing across rollouts."""
    arrays = (states[:, :-1], graphs[:, :-1], states[:, 1:])
    return tuple(
        torch.as_tensor(array, dtype=torch.float32).flatten(0, 1) for array in arrays
    )


@configurable
class CausalDataModule(L.LightningDataModule):
    """Serves (state, graph, next_state) batches from sampled or cached rollouts.

    With `from_cache`, all stored rollouts are used and the last `num_val` are held out.
    """

    def __init__(
        self,
        env: CausalEnv,
        length: int,
        num_train: int = 8,
        num_val: int = 2,
        batch_size: int = 64,
        normalize: bool = True,
        from_cache: Path | None = None,
    ):
        super().__init__()
        self.from_cache = from_cache
        self.env = env
        self.length = length
        self.num_train = num_train
        self.num_val = num_val
        self.batch_size = batch_size
        self.normalize = normalize
        self.train_data: TensorDataset | None = None
        self.val_data: TensorDataset | None = None

    def rollouts(self) -> tuple[np.ndarray, np.ndarray]:
        """Load the cached rollouts, or sample new ones."""
        if self.from_cache is None:
            num_rollouts = self.num_train + self.num_val
            return utils.sample_rollouts(self.env, self.length, num_rollouts)
        with np.load(self.from_cache) as stored:
            return stored["states"], stored["graphs"]

    def setup(self, stage: str | None = None):
        if self.train_data is not None:
            return
        states, graphs = self.rollouts()
        assert len(states) > self.num_val
        train = transitions(states[: -self.num_val], graphs[: -self.num_val])
        val = transitions(states[-self.num_val :], graphs[-self.num_val :])
        if self.normalize:
            self.mean = train[0].mean(dim=(0, 1))
            self.std = train[0].std(dim=(0, 1)).clamp_min(1e-8)
            train = self.scale(*train)
            val = self.scale(*val)
        self.train_data = TensorDataset(*train)
        self.val_data = TensorDataset(*val)

    def scale(self, state, graph, next_state) -> tuple[torch.Tensor, ...]:
        """Standardize states with the training statistics."""
        return (
            (state - self.mean) / self.std,
            graph,
            (next_state - self.mean) / self.std,
        )

    def train_dataloader(self) -> DataLoader:
        assert self.train_data is not None
        return DataLoader(self.train_data, batch_size=self.batch_size, shuffle=True)

    def val_dataloader(self) -> DataLoader:
        assert self.val_data is not None
        return DataLoader(self.val_data, batch_size=self.batch_size)
