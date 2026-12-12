"""Sweep the shared-parameter network over hard spheres sizes."""

import optuna

from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import HardSpheres
from causal_rl.model import GraphAndMessages
from causal_rl.supervised import GraphAndNextState
from causal_rl.train_graph import TrainGraph
from causal_rl.train_graph import main as train

TRIALS = 3
CONFIG = TrainGraph(
    {
        "data": {
            "_target_": CausalDataModule,
            "env": {"_target_": HardSpheres, "num_obj": 5, "width": 100},
            "length": 1001,
            "num_train": 1,
            "num_val": 1,
            "batch_size": 32,
        },
        "module": {
            "_target_": GraphAndNextState,
            "model": {
                "_target_": GraphAndMessages,
                "num_obj": "$data.env.num_obj",
                "obj_dim": 4,
            },
            "lr": 0.1,
            "reg_param": 1.0,
        },
        "max_epochs": 50,
        "seed": 0,
        "save_dir": None,
    }
)


def objective(trial: optuna.Trial) -> float:
    """Train at a suggested size and return its validation loss."""
    overrides = {
        "data.env.width": trial.suggest_int("data.env.width", 100, 500),
        "data.env.num_obj": trial.suggest_int("data.env.num_obj", 5, 25),
    }
    module = train(CONFIG, logger=False, overrides=overrides)["module"]
    return module.trainer.callback_metrics["val/loss"].item()


def main():
    optuna.create_study(direction="minimize").optimize(objective, n_trials=TRIALS)


if __name__ == "__main__":
    main()
