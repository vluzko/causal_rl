import lightning as L
import torch

from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import DenseEnv, HardSpheres
from causal_rl.graph_predictor import DenseNetNoDiag
from causal_rl.model import GraphThenState
from causal_rl.state_predictor import WeightedPredictor
from causal_rl.supervised import GraphAndNextState, NextState

NUM_OBJ = 4


def val_loss_before_and_after(module: L.LightningModule) -> tuple[float, float]:
    L.seed_everything(0)
    data = CausalDataModule(DenseEnv(NUM_OBJ), length=200, num_train=4, num_val=1)
    trainer = L.Trainer(
        max_epochs=1,
        limit_train_batches=5,
        accelerator="cpu",
        logger=False,
        enable_checkpointing=False,
        enable_progress_bar=False,
        enable_model_summary=False,
    )
    before = trainer.validate(module, data, verbose=False)[0]["val/loss"]
    trainer.fit(module, data)
    return before, trainer.callback_metrics["val/loss"].item()


def test_data_module():
    length, num_train, num_val, batch_size = 20, 3, 2, 8
    data = CausalDataModule(
        HardSpheres(NUM_OBJ), length, num_train, num_val, batch_size=batch_size
    )
    data.setup()
    assert len(data.train_data) == num_train * (length - 1)
    assert len(data.val_data) == num_val * (length - 1)
    state, graph, next_state = next(iter(data.train_dataloader()))
    assert state.shape == next_state.shape == (batch_size, NUM_OBJ, 4)
    assert graph.shape == (batch_size, NUM_OBJ, NUM_OBJ)
    assert set(graph.unique().tolist()) <= {0.0, 1.0}
    states, _, next_states = data.train_data.tensors
    per_rollout = length - 1
    assert torch.equal(states[1:per_rollout], next_states[: per_rollout - 1])
    assert torch.allclose(states.mean(dim=(0, 1)), torch.zeros(4), atol=1e-4)


def test_graph_and_next_state():
    model = GraphThenState(
        DenseNetNoDiag(NUM_OBJ, 4, hidden_dim=32, num_layers=2),
        WeightedPredictor(NUM_OBJ, 4),
    )
    before, after = val_loss_before_and_after(GraphAndNextState(model))
    assert after < before


def test_next_state():
    before, after = val_loss_before_and_after(NextState(WeightedPredictor(NUM_OBJ, 4)))
    assert after < before
