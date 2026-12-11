from pathlib import Path

import torch

from causal_rl.callbacks import CONFIG
from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import DenseEnv
from causal_rl.model import GraphAndMessages
from causal_rl.supervised import GraphAndNextState
from causal_rl.train_graph import TrainGraph, main


def test_checkpoint_restores_final_model(tmp_path: Path):
    num_obj = 3
    data = CausalDataModule(
        DenseEnv(num_obj), length=33, num_train=1, num_val=1, batch_size=16
    )
    model = GraphAndMessages(num_obj, 4, layer_widths=(8, 8), final_widths=(8,))
    config = TrainGraph(
        data,
        GraphAndNextState(model),
        max_epochs=1,
        save_dir=tmp_path,
    )

    final = main(config, accelerator="cpu").module

    (path,) = tmp_path.rglob("*.ckpt")
    checkpoint = torch.load(path)
    restored = TrainGraph.construct(checkpoint[CONFIG]).module
    restored.load_state_dict(checkpoint["state_dict"])

    expected = final.state_dict()
    actual = restored.state_dict()
    assert expected.keys() == actual.keys()
    for name, value in expected.items():
        assert torch.equal(value, actual[name]), name
