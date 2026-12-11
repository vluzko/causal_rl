"""Supervised training of graph and next-state predictors."""

import lightning as L
import torch
from torch import nn
from torch.nn import functional as F

from causal_rl.configurable import configurable


class Supervised(L.LightningModule):
    """Shared optimization and logging for supervised predictor training."""

    def __init__(self, model: nn.Module, lr: float = 1e-3):
        super().__init__()
        self.model = model
        self.lr = lr

    def losses(self, batch) -> dict[str, torch.Tensor]:
        """Return named losses, including the optimized `loss`."""
        raise NotImplementedError

    def training_step(self, batch, batch_idx):
        losses = self.losses(batch)
        self.log_dict({f"train/{name}": value for name, value in losses.items()})
        return losses["loss"]

    def validation_step(self, batch, batch_idx):
        losses = self.losses(batch)
        self.log_dict({f"val/{name}": value for name, value in losses.items()})

    def configure_optimizers(self):
        return torch.optim.Adam(self.model.parameters(), lr=self.lr)


@configurable
class GraphAndNextState(Supervised):
    """Trains a model mapping state to (graph probabilities, next state) on next state alone.

    The graph is only L1-regularized; the true graph is used for scoring, never for gradients.
    """

    def __init__(self, model: nn.Module, lr: float = 1e-3, reg_param: float = 0.1):
        super().__init__(model, lr)
        self.reg_param = reg_param

    def losses(self, batch) -> dict[str, torch.Tensor]:
        state, graph, next_state = batch
        predicted_graph, predicted_state = self.model(state)
        state_loss = F.mse_loss(predicted_state, next_state)
        graph_l1 = predicted_graph.abs().mean()
        return {
            "loss": state_loss + self.reg_param * graph_l1,
            "state_loss": state_loss,
            "graph_l1": graph_l1,
            "graph_bce": F.binary_cross_entropy(predicted_graph.detach(), graph),
        }


@configurable
class NextState(Supervised):
    """Trains a model mapping (state, true graph) to next state."""

    def losses(self, batch) -> dict[str, torch.Tensor]:
        state, graph, next_state = batch
        return {"loss": F.mse_loss(self.model(state, graph), next_state)}
