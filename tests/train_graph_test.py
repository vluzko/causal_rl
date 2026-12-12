from pathlib import Path

import torch

from causal_rl.callbacks import CONFIG
from causal_rl.configurable import with_classes
from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import DenseEnv
from causal_rl.model import GraphAndMessages
from causal_rl.supervised import GraphAndNextState
from causal_rl.train_graph import REGISTRY, TrainGraph, main


def test_checkpoint_restores_final_model(tmp_path: Path):
    config = TrainGraph(
        {
            "data": {
                "_target_": CausalDataModule,
                "env": {"_target_": DenseEnv, "num_obj": 3},
                "length": 33,
                "num_train": 1,
                "num_val": 1,
                "batch_size": 16,
            },
            "module": {
                "_target_": GraphAndNextState,
                "model": {
                    "_target_": GraphAndMessages,
                    "num_obj": "$data.env.num_obj",
                    "obj_dim": 4,
                    "layer_widths": [8, 8],
                    "final_widths": [8],
                },
            },
            "max_epochs": 1,
            "seed": 0,
            "save_dir": str(tmp_path),
        }
    )

    final = main(config, accelerator="cpu")["module"]

    (path,) = tmp_path.rglob("*.ckpt")
    checkpoint = torch.load(path)
    restored = TrainGraph(with_classes(checkpoint[CONFIG], REGISTRY))
    module = restored.construct()["module"]
    module.load_state_dict(checkpoint["state_dict"])

    expected = final.state_dict()
    actual = module.state_dict()
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        assert torch.equal(value, actual[name]), name
