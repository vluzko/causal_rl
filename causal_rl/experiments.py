"""Experiments on supervised predictor training."""

from tempfile import mkdtemp
from typing import Any

import typer
from lightning.pytorch.loggers import WandbLogger

from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import HardSpheres
from causal_rl.model import GraphAndMessages
from causal_rl.supervised import GraphAndNextState
from causal_rl.train_graph import (
    EXTRA_ARGUMENTS,
    TrainGraph,
    main,
    parse_overrides,
)


def shared() -> tuple[TrainGraph, list[dict[str, Any]]]:
    """The shared-parameter network on hard spheres at three sizes."""
    batch_size = 32
    env = HardSpheres(num_obj=5, width=100)
    data = CausalDataModule(
        env, length=1001, num_train=1, num_val=1, batch_size=batch_size
    )
    module = GraphAndNextState(GraphAndMessages(5, env.obj_dim), lr=0.1)
    sizes = [
        {
            "data.env.width": width,
            "data.env.num_obj": num_obj,
            "module.model.num_obj": num_obj,
            "module.reg_param": 1.0 * batch_size * num_obj**2,
        }
        for width, num_obj in ((100, 5), (250, 15), (500, 25))
    ]
    return TrainGraph(data, module, max_epochs=1), sizes


EXPERIMENTS = {"shared": shared}


app = typer.Typer()


@app.command(context_settings=EXTRA_ARGUMENTS)
def run(
    context: typer.Context,
    experiment: str,
    accelerator: str = "auto",
    project: str = "causal_rl",
):
    """Train the named experiment's config once per set of overrides, logging to wandb.

    Any other `--key value` is a further override applied to every run.
    """
    config, sweep = EXPERIMENTS[experiment]()
    for overrides in sweep:
        logger = WandbLogger(project=project, save_dir=mkdtemp())
        main(config, accelerator, logger, overrides | parse_overrides(context.args))
        logger.experiment.finish()


if __name__ == "__main__":
    app()
