from __future__ import annotations
from collections import defaultdict, deque
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

ALLOWED_DOMAINS = frozenset({"gnn", "dnn", "cnn"})
ALLOWED_FUSIONS = frozenset({"sum", "concat"})


def _freeze_mapping(value: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not value:
        return MappingProxyType({})
    return MappingProxyType(dict(value))


@dataclass(frozen=True, slots=True)
class DagNodeSpec:
    id: str
    display_name: str
    op_search_space: tuple[str, ...] = ()
    fusion_search_spaces: tuple[str, ...] = ()
    position: Mapping[str, Any] | None = None
    fixed_attrs: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "op_search_space", tuple(self.op_search_space))
        object.__setattr__(self, "fusion_search_spaces", tuple(self.fusion_search_spaces))
        object.__setattr__(self, "position", _freeze_mapping(self.position))
        object.__setattr__(self, "fixed_attrs", _freeze_mapping(self.fixed_attrs))


@dataclass(frozen=True, slots=True)
class DagEdgeSpec:
    source: str
    target: str


@dataclass(frozen=True, slots=True)
class DagSpec:
    nodes: tuple[DagNodeSpec, ...]
    edges: tuple[DagEdgeSpec, ...]
    input_node: str | None = None
    output_node: str | None = None
    domain: str = "gnn"
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "edges", tuple(self.edges))
        if self.domain not in ALLOWED_DOMAINS:
            raise ValueError(f"unsupported DAG domain: {self.domain!r}; supported={sorted(ALLOWED_DOMAINS)}")
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))
        seen: set[str] = set()
        for node in self.nodes:
            if node.id in seen:
                raise ValueError(f"duplicate DAG node id: {node.id}")
            seen.add(node.id)
        unknown_inputs = [node for node in (self.input_node, self.output_node) if node and node not in seen]
        if unknown_inputs:
            raise ValueError(f"input/output node is not declared: {unknown_inputs}")
        for edge in self.edges:
            if edge.source not in seen:
                raise ValueError(f"edge references unknown source node: {edge.source}")
            if edge.target not in seen:
                raise ValueError(f"edge references unknown target node: {edge.target}")
        self.topological_order()

    @property
    def node_ids(self) -> tuple[str, ...]:
        return tuple((node.id for node in self.nodes))

    def node_by_id(self, node_id: str) -> DagNodeSpec:
        for node in self.nodes:
            if node.id == node_id:
                return node
        raise KeyError(node_id)

    def predecessors(self, node_id: str) -> tuple[str, ...]:
        return tuple((edge.source for edge in self.edges if edge.target == node_id))

    def successors(self, node_id: str) -> tuple[str, ...]:
        return tuple((edge.target for edge in self.edges if edge.source == node_id))

    def topological_order(self) -> tuple[str, ...]:
        indegree = {node.id: 0 for node in self.nodes}
        outgoing: dict[str, list[str]] = defaultdict(list)
        for edge in self.edges:
            outgoing[edge.source].append(edge.target)
            indegree[edge.target] += 1
        original_order = {node.id: index for index, node in enumerate(self.nodes)}
        ready = deque(sorted((node for node, degree in indegree.items() if degree == 0), key=original_order.get))
        ordered: list[str] = []
        while ready:
            node_id = ready.popleft()
            ordered.append(node_id)
            for target in sorted(outgoing[node_id], key=original_order.get):
                indegree[target] -= 1
                if indegree[target] == 0:
                    ready.append(target)
        if len(ordered) != len(self.nodes):
            raise ValueError("DAG contains a cycle")
        return tuple(ordered)


@dataclass(frozen=True, slots=True)
class ResolvedDagNode:
    id: str
    op_name: str
    params: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    merge: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "params", _freeze_mapping(self.params))


@dataclass(frozen=True, slots=True)
class ResolvedDag:
    template: DagSpec
    nodes: tuple[ResolvedDagNode, ...]
    metadata: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))
    domain: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "nodes", tuple(self.nodes))
        object.__setattr__(self, "metadata", _freeze_mapping(self.metadata))
        domain = self.domain or self.template.domain
        if domain != self.template.domain:
            raise ValueError("resolved DAG domain must match template domain")
        object.__setattr__(self, "domain", domain)
        template_ids = set(self.template.node_ids)
        resolved_ids = {node.id for node in self.nodes}
        if self.template.input_node is not None:
            template_ids.discard(self.template.input_node)
        missing = template_ids - resolved_ids
        extra = resolved_ids - template_ids
        if missing or extra:
            raise ValueError(f"resolved DAG node mismatch: missing={sorted(missing)}, extra={sorted(extra)}")


def normalize_string_list(value: Any, field_name: str) -> tuple[str, ...]:
    if value in (None, ()):
        return ()
    if not isinstance(value, list):
        raise ValueError(f"{field_name} must be a list of strings")
    if any((not isinstance(item, str) or not item for item in value)):
        raise ValueError(f"{field_name} must be a list of non-empty strings")
    return tuple(value)


def normalize_edges(edges: Iterable[Mapping[str, Any]]) -> tuple[DagEdgeSpec, ...]:
    normalized: list[DagEdgeSpec] = []
    for index, edge in enumerate(edges):
        if not isinstance(edge, Mapping):
            raise ValueError(f"edges[{index}] must be an object")
        source = edge.get("source")
        target = edge.get("target")
        if not isinstance(source, str) or not source:
            raise ValueError(f"edges[{index}].source must be a non-empty string")
        if not isinstance(target, str) or not target:
            raise ValueError(f"edges[{index}].target must be a non-empty string")
        normalized.append(DagEdgeSpec(source=source, target=target))
    return tuple(normalized)
