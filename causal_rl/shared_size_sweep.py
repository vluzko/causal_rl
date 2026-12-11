"""Train the shared-parameter network on hard spheres at three sizes."""

from tempfile import mkdtemp

from lightning.pytorch.loggers import WandbLogger

from causal_rl.datamodule import CausalDataModule
from causal_rl.environments.nri_envs import HardSpheres
from causal_rl.model import GraphAndMessages
from causal_rl.supervised import GraphAndNextState
from causal_rl.train_graph import TrainGraph
from causal_rl.train_graph import main as train


def main():
    """Train one config once per size, logging each run to wandb."""
    batch_size = 32
    env = HardSpheres(num_obj=5, width=100)
    data = CausalDataModule(
        env, length=1001, num_train=1, num_val=1, batch_size=batch_size
    )
    module = GraphAndNextState(GraphAndMessages(5, env.obj_dim), lr=0.1)
    config = TrainGraph(data, module, max_epochs=1)
    for width, num_obj in ((100, 5), (250, 15), (500, 25)):
        overrides = {
            "data.env.width": width,
            "data.env.num_obj": num_obj,
            "module.model.num_obj": num_obj,
            "module.reg_param": 1.0 * batch_size * num_obj**2,
        }
        logger = WandbLogger(project="causal_rl", save_dir=mkdtemp())
        train(config, logger=logger, overrides=overrides)
        logger.experiment.finish()


if __name__ == "__main__":
    main()
