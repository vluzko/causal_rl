"""Train supervised predictors on a causal environment."""

from enum import Enum
from pathlib import Path
from tempfile import mkdtemp

import lightning as L
import typer
from lightning.pytorch.loggers import WandbLogger

from causal_rl.datamodule import CausalDataModule
from causal_rl.environments import env_map
from causal_rl.graph_predictor import DenseNetNoDiag
from causal_rl.model import GraphThenState
from causal_rl.state_predictor import WeightedPredictor
from causal_rl.supervised import GraphAndNextState, NextState


class Env(str, Enum):
    hard_spheres = "hard_spheres"
    dense = "dense"


class Loop(str, Enum):
    graph_and_next_state = "graph_and_next_state"
    next_state = "next_state"


def main(
    env: Env,
    loop: Loop = Loop.graph_and_next_state,
    num_obj: int = 5,
    length: int = 1000,
    num_train: int = 8,
    num_val: int = 2,
    batch_size: int = 64,
    lr: float = 1e-3,
    reg_param: float = 0.1,
    hidden_dim: int = 128,
    num_layers: int = 4,
    max_epochs: int = 10,
    seed: int = 0,
    from_cache: Path | None = None,
    wandb: bool = True,
    project: str = "causal_rl",
):
    """Train a supervised predictor on the named environment."""
    logger = (
        WandbLogger(project=project, save_dir=mkdtemp(), config=locals())
        if wandb
        else True
    )
    L.seed_everything(seed)
    environment = env_map[env.value](num_obj=num_obj)
    data = CausalDataModule(
        environment, length, num_train, num_val, batch_size, from_cache=from_cache
    )
    state_predictor = WeightedPredictor(num_obj, environment.obj_dim)
    if loop is Loop.next_state:
        module = NextState(state_predictor, lr)
    else:
        graph_predictor = DenseNetNoDiag(
            num_obj, environment.obj_dim, hidden_dim, num_layers
        )
        model = GraphThenState(graph_predictor, state_predictor)
        module = GraphAndNextState(model, lr, reg_param)
    L.Trainer(max_epochs=max_epochs, logger=logger).fit(module, data)


if __name__ == "__main__":
    typer.run(main)
