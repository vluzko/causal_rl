"""Configs as mappings that describe the objects to build."""

import copy
import importlib
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Self

import yaml

TARGET = "_target_"
REFERENCE = "$"

type Value = None | bool | int | float | str | type | list[Value] | Mapping[str, Value]


class Config:
    """Base for a top-level config: a mapping describing the objects to build."""

    config: Mapping[str, Any]

    def __init__(self, config: Mapping[str, Any]):
        self.config = config

    def construct(self) -> Any:
        """Return `config` with every mapping that has a `_target_` built, depth first.

        A target is a class, and the mapping's other keys are its keyword arguments. A
        string `$a.b` is the value at that dotted path, built once and shared.
        """
        nodes: dict[str, Node] = {}
        add_nodes(self.config, "", nodes)
        return build("", nodes, {})

    def override(self, overrides: Mapping[str, Value]) -> Self:
        """Return a copy with the values at dotted paths replaced."""
        config = copy.deepcopy(dict(self.config))
        for path, value in overrides.items():
            *parents, name = path.split(".")
            target = config
            for parent in parents:
                target = target[parent]
            if name not in target:
                raise KeyError(path)
            target[name] = value
        return type(self)(config)

    def dump(self, path: Path, registry: Mapping[str, type]):
        """Write the config to a YAML file, with targets stored by name."""
        path.write_text(yaml.safe_dump(with_names(self.config, registry)))

    @classmethod
    def load(cls, path: Path, registry: Mapping[str, type]) -> Self:
        """Read a config from a YAML file written by `dump`."""
        return cls(with_classes(yaml.safe_load(path.read_text()), registry))


@dataclass
class Node:
    """One value of a config, identified by its dotted path from the root.

    `content` is a leaf's value, a reference's target id, a list's child ids, or a
    mapping's child ids by key.
    """

    id: str
    kind: Literal["leaf", "reference", "list", "mapping"]
    content: Any
    target: type | None = None


def add_nodes(value: Value, id: str, nodes: dict[str, Node]):
    """Add the node for a value, and for everything inside it."""
    prefix = f"{id}." if id else ""
    if isinstance(value, list):
        children = [f"{prefix}{index}" for index in range(len(value))]
        nodes[id] = Node(id, "list", children)
        for child, item in zip(children, value):
            add_nodes(item, child, nodes)
    elif isinstance(value, Mapping):
        target = value.get(TARGET)
        assert target is None or isinstance(target, type)
        children = {key: f"{prefix}{key}" for key in value if key != TARGET}
        nodes[id] = Node(id, "mapping", children, target)
        for key, child in children.items():
            add_nodes(value[key], child, nodes)
    elif isinstance(value, str) and value.startswith(REFERENCE):
        nodes[id] = Node(id, "reference", value.removeprefix(REFERENCE))
    else:
        nodes[id] = Node(id, "leaf", value)


def build(id: str, nodes: dict[str, Node], built: dict[str, Any]) -> Any:
    """Build a node once, after whatever it contains or refers to."""
    if id not in built:
        node = nodes[id]
        if node.kind == "reference":
            built[id] = build(node.content, nodes, built)
        elif node.kind == "list":
            built[id] = [build(child, nodes, built) for child in node.content]
        elif node.kind == "mapping":
            contents = {
                key: build(child, nodes, built) for key, child in node.content.items()
            }
            built[id] = contents if node.target is None else node.target(**contents)
        else:
            built[id] = node.content
    return built[id]


def with_names(value: Value | Mapping[str, Any], registry: Mapping[str, type]) -> Any:
    """Replace each target class with its registry name, or else its import path."""
    names = {cls: name for name, cls in registry.items()}
    if isinstance(value, list):
        return [with_names(item, registry) for item in value]
    elif isinstance(value, Mapping):
        return {key: with_names(item, registry) for key, item in value.items()}
    elif isinstance(value, type):
        return names.get(value, f"{value.__module__}.{value.__qualname__}")
    else:
        return value


def with_classes(value: Value, registry: Mapping[str, type]) -> Any:
    """Replace each target name with its registry class, or else import it."""
    if isinstance(value, list):
        return [with_classes(item, registry) for item in value]
    elif isinstance(value, Mapping):
        built = {key: with_classes(item, registry) for key, item in value.items()}
        target = built.get(TARGET)
        if isinstance(target, str) and target in registry:
            built[TARGET] = registry[target]
        elif isinstance(target, str):
            module, _, name = target.rpartition(".")
            built[TARGET] = getattr(importlib.import_module(module), name)
        return built
    else:
        return value
