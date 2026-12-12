from pathlib import Path

import pytest
import yaml
from torch import nn

from causal_rl.configurable import Config


class Encoder:
    def __init__(self, width: int, depths: list[int]):
        self.width = width
        self.depths = depths


REGISTRY = {"Encoder": Encoder}


def config() -> Config:
    return Config(
        {
            "encoder": {"_target_": Encoder, "width": 8, "depths": [1, 2]},
            "head": {
                "_target_": nn.Linear,
                "in_features": "$encoder.width",
                "out_features": 4,
            },
            "twin": "$encoder",
            "lr": 1e-3,
        }
    )


def test_round_trip_through_file(tmp_path: Path):
    path = tmp_path / "config.yaml"
    config().dump(path, REGISTRY)
    loaded = Config.load(path, REGISTRY)

    assert loaded.config == config().config
    stored = yaml.safe_load(path.read_text())
    assert stored["encoder"]["_target_"] == "Encoder"
    assert stored["head"]["_target_"] == "torch.nn.modules.linear.Linear"
    built = loaded.construct()
    assert (built["encoder"].width, built["encoder"].depths) == (8, [1, 2])
    assert (built["head"].in_features, built["head"].out_features) == (8, 4)
    assert built["twin"] is built["encoder"]
    assert built["lr"] == 1e-3


def test_override():
    original = config()
    built = original.override({"encoder.width": 2, "lr": 0.5}).construct()

    assert (built["encoder"].width, built["head"].in_features) == (2, 2)
    assert built["lr"] == 0.5
    assert original.config["encoder"]["width"] == 8
    with pytest.raises(KeyError, match="encoder.missing"):
        original.override({"encoder.missing": 1})
