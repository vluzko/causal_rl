from inspect import Parameter, Signature
from pathlib import Path
from typing import Any

import yaml
from hypothesis import given, note, settings
from hypothesis import strategies as st

from causal_rl.configurable import RESERVED, Config, configurable

POSITIONAL = (Parameter.POSITIONAL_ONLY, Parameter.POSITIONAL_OR_KEYWORD)

leaves = st.one_of(
    st.none(),
    st.booleans(),
    st.integers(),
    st.floats(allow_nan=False),
    st.text(max_size=8),
    st.builds(Path, st.text(max_size=8)),
)
keys = st.text(max_size=5).filter(lambda key: key not in RESERVED)


def value(draw: st.DrawFn, classes: list[type], pool: list, depth: int) -> Any:
    """Draw simple data, a container, a new instance, or an instance used before."""
    kinds = ["leaf"]
    if depth > 0:
        kinds += ["list", "tuple", "dict"]
        kinds += ["new"] if classes else []
    kinds += ["shared"] if pool else []

    def items():
        count = draw(st.integers(0, 2))
        return [value(draw, classes, pool, depth - 1) for _ in range(count)]

    match draw(st.sampled_from(kinds)):
        case "list":
            return items()
        case "tuple":
            return tuple(items())
        case "dict":
            return {draw(keys): item for item in items()}
        case "new":
            return instance(draw, classes, pool, depth - 1)
        case "shared":
            return draw(st.sampled_from(pool))
        case _:
            return draw(leaves)


def instance(draw: st.DrawFn, classes: list[type], pool: list, depth: int) -> Any:
    """Draw a class and a valid call of it, and construct it."""
    cls = draw(st.sampled_from(classes))
    args, kwargs = call(draw, cls.signature, classes, pool, depth)
    built = cls(*args, **kwargs)
    pool.append(built)
    return built


def call(
    draw: st.DrawFn, signature: Signature, classes: list[type], pool: list, depth: int
) -> tuple[list, dict]:
    """Draw arguments that bind to a signature, passed by position or by name."""
    parameters = signature.parameters.values()
    kinds = {parameter.kind for parameter in parameters}
    extra = []
    if Parameter.VAR_POSITIONAL in kinds:
        count = draw(st.integers(0, 2))
        extra = [value(draw, classes, pool, depth) for _ in range(count)]
    args, kwargs = [], {}
    positional_open = True
    for parameter in parameters:
        if parameter.kind not in (*POSITIONAL, Parameter.KEYWORD_ONLY):
            continue
        required = parameter.default is Parameter.empty
        positional = parameter.kind in POSITIONAL
        if not (required or (positional and extra) or draw(st.booleans())):
            positional_open = positional_open and not positional
            continue
        by_position = (
            positional
            and positional_open
            and (
                parameter.kind is Parameter.POSITIONAL_ONLY
                or bool(extra)
                or draw(st.booleans())
            )
        )
        if by_position:
            args.append(value(draw, classes, pool, depth))
        elif parameter.kind is not Parameter.POSITIONAL_ONLY:
            kwargs[parameter.name] = value(draw, classes, pool, depth)
            positional_open = positional_open and not positional
    if Parameter.VAR_KEYWORD in kinds:
        for index in range(draw(st.integers(0, 2))):
            kwargs[f"extra{index}"] = value(draw, classes, pool, depth)
    return args + extra, kwargs


def signature(draw: st.DrawFn) -> Signature:
    """Draw a signature using every parameter kind, with simple-data defaults."""
    positional_only = draw(st.integers(0, 2))
    positional = positional_only + draw(st.integers(0, 2))
    first_default = draw(st.integers(0, positional))
    parameters = []
    for index in range(positional):
        kind = POSITIONAL[index >= positional_only]
        default = Parameter.empty
        if index >= first_default:
            default = value(draw, [], [], 1)
        parameters.append(Parameter(f"p{index}", kind, default=default))
    if draw(st.booleans()):
        parameters.append(Parameter("args", Parameter.VAR_POSITIONAL))
    for index in range(draw(st.integers(0, 2))):
        default = value(draw, [], [], 1) if draw(st.booleans()) else Parameter.empty
        parameters.append(
            Parameter(f"k{index}", Parameter.KEYWORD_ONLY, default=default)
        )
    if draw(st.booleans()):
        parameters.append(Parameter("options", Parameter.VAR_KEYWORD))
    return Signature(parameters)


def configurable_class(draw: st.DrawFn, name: str, base: type) -> type:
    """Draw a configurable class whose `__init__` logs its arguments after its parent's."""
    own = signature(draw)
    parent_call = None if base is Config else call(draw, base.signature, [], [], 1)

    def __init__(self, *args, **kwargs):
        if parent_call is None:
            self.calls = []
        else:
            base.__init__(self, *parent_call[0], **parent_call[1])
        bound = own.bind(*args, **kwargs)
        bound.apply_defaults()
        self.calls.append((name, dict(bound.arguments)))

    self_parameter = Parameter("self", Parameter.POSITIONAL_ONLY)
    __init__.__signature__ = Signature([self_parameter, *own.parameters.values()])
    namespace = {
        "__init__": __init__,
        "__repr__": lambda self: f"{name}{self.calls[-1][1]}",
        "signature": own,
    }
    return configurable(type(name, (base,), namespace))


@st.composite
def classes_and_config(draw: st.DrawFn) -> tuple[list[type], Any]:
    """Draw configurable classes, some subclassing others, and an object tree of them."""
    classes: list[type] = []
    for index in range(draw(st.integers(1, 4))):
        base = draw(st.sampled_from([Config, *classes]))
        classes.append(configurable_class(draw, f"Generated{index}", base))
    return classes, instance(draw, classes, [], 3)


def same(expected: Any, actual: Any, pairs: dict[int, Any]) -> bool:
    """Whether two values match in type, content and which instances are shared."""
    if type(expected) is not type(actual):
        return False
    if hasattr(expected, "calls"):
        if id(expected) in pairs:
            return pairs[id(expected)] is actual
        pairs[id(expected)] = actual
        return same(expected.calls, actual.calls, pairs)
    if isinstance(expected, (list, tuple)):
        return len(expected) == len(actual) and all(
            same(left, right, pairs) for left, right in zip(expected, actual)
        )
    if isinstance(expected, dict):
        return expected.keys() == actual.keys() and all(
            same(item, actual[key], pairs) for key, item in expected.items()
        )
    return expected == actual


@settings(max_examples=100, deadline=None)
@given(classes_and_config())
def test_round_trip(tmp_path_factory, generated: tuple[list[type], Any]):
    classes, config = generated
    for cls in classes:
        note(f"{cls.__name__}{cls.signature} subclasses {cls.__bases__[0].__name__}")
    path = tmp_path_factory.getbasetemp() / "generated.yaml"

    type(config).classes = tuple(classes)
    config.dump(path)
    loaded = type(config).load(path)

    assert (
        loaded.description() == config.description() == yaml.safe_load(path.read_text())
    )
    pairs: dict[int, Any] = {}
    assert same(config, loaded, pairs)
    assert len({id(restored) for restored in pairs.values()}) == len(pairs)
