from pathlib import Path

import pytest
import torch
import yaml
from torch import nn

from causal_rl.configurable import (
    ARGS,
    IMPORT,
    KWARGS,
    TYPE,
    Config,
    Registry,
    build,
    configurable,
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
class Experiment(Config):
    classes = (Encoder, Residual)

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


def test_round_trip_through_file(tmp_path: Path):
    encoder = Residual(8, dropout=0.1)
    head = build(nn.Sequential, build(nn.Linear, 8, 4), build(nn.ReLU))
    settings = {"sizes": (1, 2), "root": Path("runs"), "tags": ["a", None]}
    experiment = Experiment(encoder, encoder, head, settings=settings)
    settings["tags"].append("mutated after construction")

    path = tmp_path / "config.yaml"
    experiment.dump(path)
    loaded = Experiment.load(path)

    stored = yaml.safe_load(path.read_text())
    assert loaded.description() == experiment.description() == stored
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

    config = experiment.description()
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
    head = build(nn.Sequential, first, second)
    original = Experiment(Encoder(1), Encoder(1), head, settings={})

    torch.manual_seed(0)
    loaded = Experiment.construct(original.description())

    for expected, actual in zip(head.parameters(), loaded.head.parameters()):
        assert torch.equal(expected, actual)


def test_override():
    @configurable
    class Pair(Config):
        classes = (Encoder,)

        def __init__(self, left: Encoder, right: Encoder, root: Path = Path("runs")):
            self.left = left
            self.right = right
            self.root = root

    encoder = Encoder(8)
    pair = Pair(encoder, encoder)
    overrides = {"left.depths": [4, 5], "left.width": 2, "root": "elsewhere"}
    loaded = pair.override(overrides)

    assert loaded.left is loaded.right
    assert (loaded.left.width, loaded.left.depths) == (2, (4, 5))
    assert loaded.root == Path("elsewhere")
    with pytest.raises(KeyError, match="missing"):
        pair.override({"left.missing": 1})


def test_fails_loudly():
    with pytest.raises(TypeError, match=r"Encoder\(width\)"):
        Encoder(torch.zeros(1))  # type: ignore

    class Undecorated(Encoder):
        pass

    with pytest.raises(TypeError, match="must be decorated"):
        Undecorated(1)
    with pytest.raises(ImportError, match="Undecorated"):
        build(Undecorated, 1)
    with pytest.raises(KeyError):
        Registry(Undecorated)

    @configurable
    class Narrow(Config):
        classes = (Encoder,)

        def __init__(self, encoder: Encoder):
            self.encoder = encoder

    with pytest.raises(KeyError, match="Residual"):
        Narrow.construct(Narrow(Residual(1)).description())

    @configurable
    class Encoder2:
        pass

    Encoder2.__name__ = "Encoder"
    with pytest.raises(ValueError, match="two classes are named Encoder"):
        Registry(Encoder, Encoder2)
