"""Record how objects are constructed, and rebuild them from YAML.

First-party classes are decorated with `configurable` and identified in files by bare
class name, resolved through an explicit `Registry`. Third-party classes are constructed
with `build` and identified by import path. Arguments must be simple data (None, bool,
int, float, str, Path, and lists, tuples and string-keyed dicts of those) or objects
recorded by either mechanism.
"""

import copy
import functools
import importlib
import inspect
import itertools
from inspect import Parameter, Signature
from pathlib import Path, PurePath
from typing import Any, Self

import yaml

NODE = "_configurable_node"
MARK = "_configurable_class"
ID = "__id__"
TYPE = "__type__"
IMPORT = "__import__"
ARGS = "__args__"
KWARGS = "__kwargs__"
TUPLE = "__tuple__"
PATH = "__path__"
RESERVED = {ID, TYPE, IMPORT, ARGS, KWARGS, TUPLE, PATH}

_ids = itertools.count()


def configurable[T: type](cls: T) -> T:
    """Make a class record the arguments of its outermost `__init__` call."""
    init = cls.__init__
    parameters = list(inspect.signature(init).parameters.values())[1:]
    signature = Signature(parameters)

    @functools.wraps(init)
    def __init__(self, *args, **kwargs):
        if getattr(self, NODE, None) is None:
            if type(self) is not cls:
                raise TypeError(
                    f"{type(self).__name__} subclasses configurable {cls.__name__} "
                    "and must be decorated too"
                )
            tag = {TYPE: cls.__name__}
            node = record(tag, signature, args, kwargs, True, cls.__name__)
            object.__setattr__(self, NODE, node)
        init(self, *args, **kwargs)

    cls.__init__ = __init__
    setattr(cls, MARK, cls)
    return cls


def build[T](cls: type[T], *args, **kwargs) -> T:
    """Construct a third-party class, recording how it was constructed."""
    try:
        signature = inspect.signature(cls)
    except TypeError, ValueError:
        signature = None
    tag = {IMPORT: import_paths(cls)}
    node = record(tag, signature, args, kwargs, False, cls.__name__)
    instance = cls(*args, **kwargs)
    object.__setattr__(instance, NODE, node)
    return instance


class Registry:
    """The first-party classes a config file may name."""

    def __init__(self, *classes: type):
        self.classes: dict[str, type] = {}
        for cls in classes:
            self.register(cls)

    def register[T: type](self, cls: T) -> T:
        """Add a configurable class under its bare name; usable as a decorator."""
        if self.classes.setdefault(cls.__name__, cls.__dict__[MARK]) is not cls:
            raise ValueError(f"two classes are named {cls.__name__}")
        return cls


class Config:
    """Base for a top-level config: a configurable object that can rebuild itself.

    Subclasses are decorated with `configurable` and list in `classes` every other
    first-party class their descriptions may name.
    """

    classes: tuple[type, ...] = ()

    def description(self) -> dict:
        """Return the YAML-ready description of how this config was constructed."""
        node = getattr(self, NODE)
        ranks = {node_id: rank for rank, node_id in enumerate(sorted(collect(node)))}
        return renumber(node, ranks)

    @classmethod
    def construct(cls, description: dict) -> Self:
        """Build a config from its description, in the original construction order."""
        registry = Registry(cls, *cls.classes)
        nodes = collect(description)
        built: dict[int, Any] = {}
        for node_id in sorted(nodes):
            node = nodes[node_id]
            args = decode(node[ARGS], built)
            kwargs = decode(node[KWARGS], built)
            if TYPE in node:
                built[node_id] = registry.classes[node[TYPE]](*args, **kwargs)
            else:
                built[node_id] = build(resolve_any(node[IMPORT]), *args, **kwargs)
        return built[description[ID]]

    @classmethod
    def load(cls, path: Path) -> Self:
        """Build a config from a YAML file written by `dump`."""
        return cls.construct(yaml.safe_load(path.read_text()))

    def dump(self, path: Path):
        """Write this config's description to a YAML file."""
        path.write_text(yaml.safe_dump(self.description(), sort_keys=False))

    def override(self, overrides: dict[str, Any]) -> Self:
        """Return a new config with keyword arguments at dotted paths replaced.

        `module.lr` is the `lr` argument of the object passed as `module`. A list
        replacing a tuple becomes a tuple, and a string replacing a path becomes a path.
        """
        description = self.description()
        for path, value in overrides.items():
            *parents, name = path.split(".")
            target = description
            for parent in parents:
                target = target[KWARGS][parent]
            old = target[KWARGS][name]
            if isinstance(old, dict) and TUPLE in old and isinstance(value, list):
                value = tuple(value)
            if isinstance(old, dict) and PATH in old and isinstance(value, str):
                value = Path(value)
            for node in occurrences(description, target[ID]):
                node[KWARGS][name] = encode(value, path)
        return self.construct(description)


def occurrences(value: Any, node_id: int) -> list[dict]:
    """Find every copy of one constructor call in a description."""
    children = value.values() if isinstance(value, dict) else value
    if not isinstance(value, (dict, list)):
        return []
    found = [value] if isinstance(value, dict) and value.get(ID) == node_id else []
    return found + [node for child in children for node in occurrences(child, node_id)]


def record(
    tag: dict,
    signature: Signature | None,
    args: tuple,
    kwargs: dict,
    strict: bool,
    label: str,
) -> dict:
    """Describe one constructor call, with defaults made explicit.

    Unless `strict`, defaults that cannot be recorded are left to the callee.
    """
    node_id = next(_ids)
    if signature is None:
        positional = [encode(value, label) for value in args]
        keyword = {name: encode(value, label) for name, value in kwargs.items()}
        return {ID: node_id, **tag, ARGS: positional, KWARGS: keyword}
    bound = signature.bind(*args, **kwargs)
    explicit = set(bound.arguments)
    bound.apply_defaults()
    kinds = {name: signature.parameters[name].kind for name in bound.arguments}
    has_varargs = any(
        kinds[name] is Parameter.VAR_POSITIONAL and value
        for name, value in bound.arguments.items()
    )
    positional, keyword = [], {}
    for name, value in bound.arguments.items():
        where = f"{label}({name})"
        if kinds[name] is Parameter.VAR_POSITIONAL:
            positional.extend(encode(item, where) for item in value)
            continue
        if kinds[name] is Parameter.VAR_KEYWORD:
            keyword.update({key: encode(item, where) for key, item in value.items()})
            continue
        try:
            encoded = encode(value, where)
        except TypeError:
            if strict or name in explicit:
                raise
            continue
        by_position = kinds[name] is Parameter.POSITIONAL_ONLY or (
            has_varargs and kinds[name] is Parameter.POSITIONAL_OR_KEYWORD
        )
        if by_position:
            positional.append(encoded)
        else:
            keyword[name] = encoded
    return {ID: node_id, **tag, ARGS: positional, KWARGS: keyword}


def encode(value: Any, where: str) -> Any:
    """Convert an argument to its YAML-ready form, rejecting unsupported types."""
    node = getattr(value, NODE, None)
    if node is not None:
        return node
    kind = type(value)
    if value is None or kind in (bool, int, float, str):
        return value
    if isinstance(value, PurePath):
        return {PATH: str(value)}
    if kind is tuple:
        return {TUPLE: [encode(item, where) for item in value]}
    if kind is list:
        return [encode(item, where) for item in value]
    if kind is dict:
        bad = [key for key in value if type(key) is not str or key in RESERVED]
        if bad:
            raise TypeError(f"{where}: dict keys must be unreserved strings, got {bad}")
        return {key: encode(item, where) for key, item in value.items()}
    raise TypeError(
        f"{where}: cannot record a {kind.__name__}; "
        "pass simple data or a recorded object"
    )


def decode(value: Any, built: dict[int, Any]) -> Any:
    """Convert a YAML-ready argument back, substituting already-built objects."""
    if isinstance(value, list):
        return [decode(item, built) for item in value]
    if not isinstance(value, dict):
        return value
    if ID in value:
        return built[value[ID]]
    if TUPLE in value:
        return tuple(decode(item, built) for item in value[TUPLE])
    if PATH in value:
        return Path(value[PATH])
    return {key: decode(item, built) for key, item in value.items()}


def collect(value: Any, nodes: dict[int, dict] | None = None) -> dict[int, dict]:
    """Index every constructor call in a description by its id."""
    nodes = {} if nodes is None else nodes
    if isinstance(value, list):
        for item in value:
            collect(item, nodes)
    elif isinstance(value, dict):
        if ID in value:
            nodes[value[ID]] = value
        for item in value.values():
            collect(item, nodes)
    return nodes


def renumber(value: Any, ranks: dict[int, int]) -> Any:
    """Copy a description with ids replaced by their construction rank."""
    if isinstance(value, list):
        return [renumber(item, ranks) for item in value]
    if not isinstance(value, dict):
        return copy.copy(value)
    renumbered = {key: renumber(item, ranks) for key, item in value.items()}
    if ID in value:
        renumbered[ID] = ranks[value[ID]]
    return renumbered


def import_paths(cls: type) -> list[str]:
    """Return the shortest parent-package path exporting a class, then its defining path."""
    defining = f"{cls.__module__}.{cls.__qualname__}"
    resolve(defining)
    packages = cls.__module__.split(".")
    for depth in range(1, len(packages)):
        candidate = ".".join([*packages[:depth], cls.__qualname__])
        if exports(candidate, cls):
            return [candidate, defining]
    return [defining]


def exports(path: str, target: Any) -> bool:
    """Whether a dotted path imports to exactly the given object."""
    try:
        return resolve(path) is target
    except ImportError:
        return False


def resolve(path: str) -> Any:
    """Import the object at a dotted path."""
    parts = path.split(".")
    for split in range(len(parts) - 1, 0, -1):
        try:
            target = importlib.import_module(".".join(parts[:split]))
            for name in parts[split:]:
                target = getattr(target, name)
        except ImportError, AttributeError:
            continue
        return target
    raise ImportError(f"cannot import {path}")


def resolve_any(paths: list[str]) -> Any:
    """Import the first of several dotted paths that still exists."""
    for path in paths:
        try:
            return resolve(path)
        except ImportError:
            continue
    raise ImportError(f"cannot import any of {', '.join(paths)}")
