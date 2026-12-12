"""Train supervised predictors on a causal environment."""

from collections.abc import Iterable
from pathlib import Path
from tempfile import mkdtemp
from typing import Any, Mapping, TypedDict

import lightning as L
import typer
import yaml
from lightning.pytorch.loggers import Logger, WandbLogger
from lightning.pytorch.profilers import SimpleProfiler

from causal_rl.callbacks import default_callbacks
from causal_rl.configurable import Config, Value, with_names
from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import DenseEnv, HardSpheres
from causal_rl.graph_predictor import DenseNetNoDiag
from causal_rl.model import GraphAndMessages, GraphThenState
from causal_rl.state_predictor import WeightedPredictor
from causal_rl.supervised import GraphAndNextState, NextState

PROFILE = "profile"
REGISTRY: Mapping[str, type] = {
    "CausalDataModule": CausalDataModule,
    "GraphAndNextState": GraphAndNextState,
    "NextState": NextState,
    "GraphThenState": GraphThenState,
    "GraphAndMessages": GraphAndMessages,
    "DenseNetNoDiag": DenseNetNoDiag,
    "WeightedPredictor": WeightedPredictor,
    "HardSpheres": HardSpheres,
    "DenseEnv": DenseEnv,
}


class TrainGraphDict(TypedDict):
    """The keys of a supervised training run's config."""

    data: Mapping[str, Value]
    module: Mapping[str, Value]
    max_epochs: int
    seed: int
    save_dir: str | None


class TrainGraph(Config):
    """Everything that defines one supervised training run.

    Logs and checkpoints go to `save_dir`, or to a new temporary directory without one,
    unless the logger has a directory of its own.
    """

    config: TrainGraphDict


def main(
    config: TrainGraph,
    accelerator: str = "auto",
    logger: Logger | Iterable[Logger] | bool | None = True,
    overrides: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Apply overrides, seed, build every object in the config, and train.

    Returns the built config, and logs the config with targets by name to every logger.
    """
    config = config.override(overrides or {})
    named = with_names(config.config, REGISTRY)
    L.seed_everything(config.config["seed"])
    built = config.construct()
    trainer = L.Trainer(
        max_epochs=built["max_epochs"],
        accelerator=accelerator,
        default_root_dir=built["save_dir"] or mkdtemp(),
        logger=logger,
        callbacks=list(default_callbacks(named)),
        profiler=SimpleProfiler(filename=PROFILE),
    )
    for run_logger in trainer.loggers:
        run_logger.log_hyperparams(named)
    trainer.fit(built["module"], built["data"])
    return built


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


app = typer.Typer()


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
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
    main(TrainGraph.load(config, REGISTRY), accelerator, logger, overrides)
    logger.experiment.finish()


if __name__ == "__main__":
    app()
