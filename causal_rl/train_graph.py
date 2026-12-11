"""Train supervised predictors on a causal environment."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import mkdtemp
from typing import Any

import lightning as L
import typer
import yaml
from lightning.pytorch.loggers import Logger, WandbLogger

from causal_rl.callbacks import default_callbacks
from causal_rl.configurable import Config, configurable
from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import DenseEnv, HardSpheres
from causal_rl.graph_predictor import DenseNetNoDiag
from causal_rl.model import GraphAndMessages, GraphThenState
from causal_rl.state_predictor import WeightedPredictor
from causal_rl.supervised import GraphAndNextState, NextState, Supervised


@configurable
class TrainGraph(Config):
    """Everything that defines one supervised training run.

    Logs and checkpoints go to `save_dir`, or to a new temporary directory without one,
    unless the logger has a directory of its own.
    """

    classes = (
        CausalDataModule,
        GraphAndNextState,
        NextState,
        GraphThenState,
        GraphAndMessages,
        DenseNetNoDiag,
        WeightedPredictor,
        HardSpheres,
        DenseEnv,
    )

    def __init__(
        self,
        data: CausalDataModule,
        module: Supervised,
        max_epochs: int = 10,
        seed: int = 0,
        save_dir: Path | None = None,
    ):
        self.save_dir = save_dir
        self.data = data
        self.module = module
        self.max_epochs = max_epochs
        self.seed = seed


def main(
    config: TrainGraph,
    accelerator: str = "auto",
    logger: Logger | Iterable[Logger] | bool | None = True,
    overrides: dict[str, Any] | None = None,
) -> TrainGraph:
    """Apply overrides, seed, rebuild every object in the config, and train.

    Returns the rebuilt config, and logs its description to every logger.
    """
    config = config.override(overrides or {})
    description = config.description()
    L.seed_everything(config.seed)
    config = config.construct(description)
    trainer = L.Trainer(
        max_epochs=config.max_epochs,
        accelerator=accelerator,
        default_root_dir=config.save_dir or Path(mkdtemp()),
        logger=logger,
        callbacks=list(default_callbacks(config)),
        profiler="simple",
    )
    for run_logger in trainer.loggers:
        run_logger.log_hyperparams(description)
    trainer.fit(config.module, config.data)
    return config


def parse_overrides(arguments: list[str]) -> dict[str, Any]:
    """Read `--key value` and `--key=value` pairs, parsing each value as YAML."""
    overrides = {}
    remaining = iter(arguments)
    for argument in remaining:
        if not argument.startswith("--"):
            raise ValueError(f"expected --key, got {argument}")
        key, separator, value = argument[2:].partition("=")
        overrides[key] = yaml.safe_load(value if separator else next(remaining))
    return overrides


EXTRA_ARGUMENTS = {"allow_extra_args": True, "ignore_unknown_options": True}
app = typer.Typer()


@app.command(context_settings=EXTRA_ARGUMENTS)
def run(
    context: typer.Context,
    config: Path,
    accelerator: str = "auto",
    project: str = "causal_rl",
):
    """Train the config in a YAML file, logging to wandb.

    Any other `--key value` overrides that keyword argument of the config, with dotted
    keys reaching into nested objects, such as `--module.lr 0.01`.
    """
    logger = WandbLogger(project=project, save_dir=mkdtemp())
    overrides = parse_overrides(context.args)
    main(TrainGraph.load(config), accelerator, logger, overrides)
    logger.experiment.finish()


if __name__ == "__main__":
    app()
