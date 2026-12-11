import json
from pathlib import Path

import pytest
import torch
from torch import nn

from causal_rl.configurable import (
    ARGS,
    COMMIT,
    CONFIG,
    IMPORT,
    KWARGS,
    TYPE,
    Registry,
    build,
    commit_hash,
    config_of,
    configurable,
    construct,
    dump,
    load,
)


@configurable
class Encoder:
    def __init__(self, width: int, depths: tuple[int, ...] = (1, 2)):
        self.width = width
        self.depths = depths


@configurable
class Residual(Encoder):
    def __init__(self, width: int, scale: float = 0.5, **options: float):
        super().__init__(width, depths=(3,))
        self.scale = scale
        self.options = options


@configurable
class Experiment:
    def __init__(
        self,
        encoder: Encoder,
        twin: Encoder,
        head: nn.Module,
        /,
        settings: dict,
        lr: float = 1e-3,
    ):
        self.encoder = encoder
        self.twin = twin
        self.head = head
        self.settings = settings
        self.lr = lr


REGISTRY = Registry(Encoder, Residual, Experiment)


def test_round_trip_through_file(tmp_path: Path):
    encoder = Residual(8, dropout=0.1)
    head = build(nn.Sequential, build(nn.Linear, 8, 4), build(nn.ReLU))
    settings = {"sizes": (1, 2), "root": Path("runs"), "tags": ["a", None]}
    experiment = Experiment(encoder, encoder, head, settings=settings)
    settings["tags"].append("mutated after construction")

    path = tmp_path / "config.json"
    dump(experiment, path)
    loaded = load(path, REGISTRY)

    stored = json.loads(path.read_text())
    assert config_of(loaded) == config_of(experiment) == stored[CONFIG]
    assert stored[COMMIT] == commit_hash("HEAD")
    assert type(loaded.encoder) is Residual
    assert loaded.encoder is loaded.twin
    assert (loaded.encoder.width, loaded.encoder.depths) == (8, (3,))
    assert loaded.settings == {
        "sizes": (1, 2),
        "root": Path("runs"),
        "tags": ["a", None],
    }
    assert loaded.lr == 1e-3
    assert isinstance(loaded.head[0], nn.Linear) and loaded.head[0].out_features == 4

    config = config_of(experiment)
    encoder_node, _, head_node = config[ARGS]
    assert config[KWARGS]["lr"] == 1e-3
    assert encoder_node[TYPE] == "Residual"
    assert encoder_node[KWARGS] == {"width": 8, "scale": 0.5, "dropout": 0.1}
    assert head_node[ARGS][0][IMPORT] == [
        "torch.nn.Linear",
        "torch.nn.modules.linear.Linear",
    ]
    assert head_node[ARGS][0][KWARGS]["bias"] is True
    assert "configurable_test" not in path.read_text()


def test_replays_construction_order():
    torch.manual_seed(0)
    second = build(nn.Linear, 4, 4)
    first = build(nn.Linear, 4, 4)
    original = build(nn.Sequential, first, second)

    torch.manual_seed(0)
    loaded = construct(config_of(original), Registry())

    for expected, actual in zip(original.parameters(), loaded.parameters()):
        assert torch.equal(expected, actual)


def test_fails_loudly():
    with pytest.raises(TypeError, match=r"Encoder\(width\)"):
        Encoder(torch.zeros(1))  # type: ignore

    class Undecorated(Encoder):
        pass

    with pytest.raises(TypeError, match="must be decorated"):
        Undecorated(1)
    with pytest.raises(TypeError, match="cannot be imported"):
        build(Undecorated, 1)
    with pytest.raises(TypeError, match="not decorated"):
        Registry(Undecorated)

    experiment = Experiment(Encoder(1), Residual(1), build(nn.ReLU), settings={})
    with pytest.raises(KeyError, match="Experiment, Residual"):
        construct(config_of(experiment), Registry(Encoder))

    @configurable
    class Encoder2:
        pass

    Encoder2.__name__ = "Encoder"
    with pytest.raises(ValueError, match="two classes are named Encoder"):
        Registry(Encoder, Encoder2)
