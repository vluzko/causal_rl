from typing import Any

from hypothesis import given, settings
from hypothesis import strategies as st

from causal_rl.configurable import REFERENCE, TARGET, Config

leaves = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(max_size=8).filter(lambda text: not text.startswith(REFERENCE)),
)
keys = st.text(max_size=5).filter(lambda key: key != TARGET)
names = st.text("abcdefgh", min_size=1, max_size=3)

type Referring = tuple[dict[str, type], Config, list[tuple[str, str]]]


class Recorded:
    """Remembers its keyword arguments, and equals instances built the same way."""

    def __init__(self, **kwargs):
        self.kwargs = kwargs

    def __eq__(self, other: object) -> bool:
        return type(other) is type(self) and vars(other) == vars(self)

    def __repr__(self) -> str:
        return f"{type(self).__name__}({self.kwargs})"


def value(draw: st.DrawFn, classes: list[type], depth: int) -> Any:
    """Draw simple data, a container, or a mapping targeting one of the classes."""
    kinds = ["leaf", "list", "dict", "target"] if depth > 0 else ["leaf"]
    kind = draw(st.sampled_from(kinds))
    if kind == "leaf":
        return draw(leaves)
    count = draw(st.integers(0, 2))
    items = [value(draw, classes, depth - 1) for _ in range(count)]
    if kind == "list":
        return items
    mapping = {draw(keys): item for item in items}
    if kind == "target":
        mapping[TARGET] = draw(st.sampled_from(classes))
    return mapping


@st.composite
def classes_and_config(draw: st.DrawFn) -> tuple[dict[str, type], Config]:
    """Draw a registry of classes and a config mapping whose targets are among them."""
    count = draw(st.integers(1, 4))
    classes = [type(f"Generated{index}", (Recorded,), {}) for index in range(count)]
    fields = draw(st.lists(keys, max_size=4, unique=True))
    config = Config({field: value(draw, classes, 3) for field in fields})
    return {cls.__name__: cls for cls in classes}, config


@settings(max_examples=100, deadline=None)
@given(classes_and_config())
def test_round_trip(tmp_path_factory, generated: tuple[dict[str, type], Config]):
    registry, config = generated
    path = tmp_path_factory.getbasetemp() / "generated.yaml"

    config.dump(path, registry)
    loaded = Config.load(path, registry)

    assert loaded.config == config.config
    assert loaded.construct() == config.construct()


def referring(
    draw: st.DrawFn,
    classes: list[type],
    id: str,
    complete: list[str],
    references: list[tuple[str, str]],
    depth: int,
) -> Any:
    """Draw a value whose references only point at ids completed before it."""
    kinds = ["leaf"]
    kinds += ["list", "dict", "target"] if depth > 0 else []
    kinds += ["reference"] if complete else []
    kind = draw(st.sampled_from(kinds))
    if kind == "leaf":
        result = draw(leaves)
    elif kind == "reference":
        target = draw(st.sampled_from(complete))
        references.append((id, target))
        result = REFERENCE + target
    elif kind == "list":
        result = [
            referring(draw, classes, f"{id}.{index}", complete, references, depth - 1)
            for index in range(draw(st.integers(0, 3)))
        ]
    else:
        result = {
            name: referring(
                draw, classes, f"{id}.{name}", complete, references, depth - 1
            )
            for name in draw(st.lists(names, max_size=3, unique=True))
        }
        if kind == "target":
            result[TARGET] = draw(st.sampled_from(classes))
    complete.append(id)
    return result


@st.composite
def config_and_references(draw: st.DrawFn) -> Referring:
    """Draw a registry, a config with acyclic references, and each reference's ids."""
    classes = [type(f"Generated{index}", (Recorded,), {}) for index in range(2)]
    complete: list[str] = []
    references: list[tuple[str, str]] = []
    config = {
        name: referring(draw, classes, name, complete, references, 3)
        for name in draw(st.lists(names, min_size=1, max_size=4, unique=True))
    }
    return {cls.__name__: cls for cls in classes}, Config(config), references


def at(built: Any, id: str) -> Any:
    """Return the built value at a dotted path."""
    for part in id.split("."):
        if isinstance(built, list):
            built = built[int(part)]
        elif isinstance(built, Recorded):
            built = built.kwargs[part]
        else:
            built = built[part]
    return built


@settings(max_examples=100, deadline=None)
@given(config_and_references())
def test_references_share(tmp_path_factory, generated: Referring):
    registry, config, references = generated
    path = tmp_path_factory.getbasetemp() / "referring.yaml"

    config.dump(path, registry)
    loaded = Config.load(path, registry)
    built = loaded.construct()

    assert loaded.config == config.config
    assert built == config.construct()
    for reference, target in references:
        assert at(built, reference) is at(built, target)
