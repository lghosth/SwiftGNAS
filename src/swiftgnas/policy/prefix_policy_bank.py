from __future__ import annotations
import hashlib
import itertools
import json
import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any
from swiftgnas.controllers.param_search import param_candidates_for_node
from swiftgnas.ir.dag import DagSpec, ResolvedDag, ResolvedDagNode
from swiftgnas.ir.dag.ir import DagNodeSpec
from swiftgnas.ir.dag.regularization import META, fixed_params, strip_fixed_dropout
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.ir.dag.validator import validate_dag_topology
from swiftgnas.policy.bank16_contract import (
    BALANCED_BANK_ACTIVATION,
    BALANCED_BANK_GAT_HEADS,
    BALANCED_BANK_OPERATORS,
    BALANCED_BANK_SOURCE,
    BALANCED_BANK_WIDTHS,
    balanced_recipe_entries,
    balanced_recipe_payload,
)
from swiftgnas.policy.regularization_contract import validate_entry, validate_template
from swiftgnas.policy.seeded_catalog import SEEDED_CATALOG_SOURCE as _SEEDED_CATALOG_SOURCE
from swiftgnas.policy.seeded_catalog import seeded_catalog_entries as _seeded_entries
from swiftgnas.search.probe import COMPUTE_BEARING_OPS, _prefix_from_dag, _profile

CANONICAL_BANK_SCHEMA_VERSION = 1
CANONICAL_BANK_SOURCE = "canonical_operator_cover_v1"
FAMILY_MAP_VERSION = "v1"
DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT = 100000
OPERATOR_FAMILY_MAP: Mapping[str, str] = MappingProxyType(
    {
        "gat": "attention",
        "sym-gat": "attention",
        "transformer-conv": "attention",
        "gcn": "message_passing",
        "sage": "message_passing",
        "gin": "message_passing",
        "cheb": "message_passing",
        "appnp": "message_passing",
        "gcn2": "message_passing",
        "linear": "affine",
    }
)
CANONICAL_PARAMETER_MAP: Mapping[str, Any] = MappingProxyType(
    {"hidden_dims": 64, "num_heads": 1, "dropout": 0.0, "activation": "relu"}
)
_PREFIX_EXCLUDED_OPS = frozenset({"skip", "none", "unk"})
_COMPUTE_COST_KINDS = frozenset({"attention", "message_passing", "chebyshev", "linear_project", "custom"})
_ACTIVATION_TAG = "activation"


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {str(key): _jsonable(value[key]) for key in sorted(value, key=str)}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value


def _stable_json(value: Any) -> str:
    return json.dumps(_jsonable(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def template_hash(template: DagSpec) -> str:
    payload = {
        "domain": template.domain,
        "input_node": template.input_node,
        "output_node": template.output_node,
        "nodes": [
            {
                "id": node.id,
                "display_name": node.display_name,
                "op_search_space": list(node.op_search_space),
                "fusion_search_spaces": list(node.fusion_search_spaces),
                "position": _jsonable(node.position),
                "fixed_attrs": _jsonable(node.fixed_attrs),
            }
            for node in template.nodes
        ],
        "edges": [{"source": edge.source, "target": edge.target} for edge in template.edges],
        "metadata": _jsonable(template.metadata),
    }
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def _resolve_template_hash(template: DagSpec, value: str | Path | None) -> str:
    strip_fixed_dropout(template)
    if META in template.metadata:
        return template_hash(template)
    if value is None:
        return template_hash(template)
    if isinstance(value, Path):
        return hashlib.sha256(value.read_bytes()).hexdigest()
    text = str(value)
    if not text:
        raise ValueError("template_hash must be a non-empty string")
    candidate = Path(text)
    if candidate.exists() and candidate.is_file():
        return hashlib.sha256(candidate.read_bytes()).hexdigest()
    return text


def _declared_ops(node: DagNodeSpec) -> tuple[str, ...]:
    fixed = node.fixed_attrs.get("node_type")
    if isinstance(fixed, str) and fixed and (fixed not in {"input", "unresolved"}):
        return (fixed,)
    return tuple(node.op_search_space)


def _registry_op(registry: Any, op_name: str, *, domain: str) -> Any:
    try:
        return registry.get_by_name(op_name, domain=domain)
    except Exception as exc:
        raise ValueError(f"operator {op_name!r} is not resolvable in domain {domain!r}") from exc


def _is_compute_bearing(op_name: str, op_def: Any) -> bool:
    return op_name in COMPUTE_BEARING_OPS or getattr(op_def, "cost_kind", None) in _COMPUTE_COST_KINDS


def _legal_prefix_ops(node: DagNodeSpec, registry: Any, *, domain: str) -> tuple[str, ...]:
    result: list[str] = []
    for op_name in _declared_ops(node):
        if op_name in _PREFIX_EXCLUDED_OPS:
            continue
        op_def = _registry_op(registry, op_name, domain=domain)
        if not _is_compute_bearing(op_name, op_def):
            continue
        if op_name not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"canonical_operator_cover_v1 has no family for compute-bearing operator {op_name!r}")
        if op_name not in result:
            result.append(op_name)
    return tuple(result)


def find_first_trainable_compute_node(template: DagSpec, registry: Any) -> tuple[DagNodeSpec, tuple[str, ...]]:
    for node_id in template.topological_order():
        if node_id == template.input_node:
            continue
        node = template.node_by_id(node_id)
        legal = _legal_prefix_ops(node, registry, domain=template.domain)
        if legal:
            return (node, legal)
    raise ValueError(
        "canonical_operator_cover_v1 could not find a trainable compute-bearing node with a legal operator in template topological order"
    )


def _runtime_compute_node_ids(template: DagSpec) -> frozenset[str]:
    ids: set[str] = set()
    for node_id in template.topological_order():
        if node_id == template.input_node:
            continue
        if any((op_name in COMPUTE_BEARING_OPS for op_name in _declared_ops(template.node_by_id(node_id)))):
            ids.add(node_id)
    return frozenset(ids)


def _ancestor_closure(template: DagSpec, node_id: str) -> set[str]:
    closure: set[str] = set()

    def visit(current: str) -> None:
        if current in closure:
            return
        closure.add(current)
        for parent in template.predecessors(current):
            visit(parent)

    visit(node_id)
    return closure


def _structural_prefix_ids(template: DagSpec) -> tuple[str, ...]:
    compute_ids = _runtime_compute_node_ids(template)
    prefix: list[str] = []
    for node_id in template.topological_order():
        if node_id == template.input_node:
            continue
        depth = len(_ancestor_closure(template, node_id) & compute_ids)
        if 0 < depth <= 1:
            prefix.append(node_id)
    if not prefix:
        raise ValueError("canonical prefix extraction produced an empty structural prefix")
    return tuple(prefix)


def _is_activation_node(node: DagNodeSpec, registry: Any, *, domain: str) -> bool:
    declared = _declared_ops(node)
    if not declared:
        return False
    return any(
        (_ACTIVATION_TAG in tuple(getattr(_registry_op(registry, op, domain=domain), "tags", ())) for op in declared)
    )


def _choose_fixed_or_first_op(node: DagNodeSpec, registry: Any, *, domain: str) -> str:
    declared = _declared_ops(node)
    if not declared:
        raise ValueError(f"node {node.id!r} has no deterministic operator choice")
    for op_name in declared:
        _registry_op(registry, op_name, domain=domain)
    return declared[0]


def _canonical_op_for_node(
    node: DagNodeSpec, *, target_node_id: str, prefix_ids: frozenset[str], registry: Any, domain: str
) -> str:
    if node.id == target_node_id:
        raise AssertionError("target operator must be supplied by the caller")
    if node.id in prefix_ids and _is_activation_node(node, registry, domain=domain):
        if "relu" not in _declared_ops(node):
            raise ValueError(
                f"node {node.id!r} is a prefix activation but cannot deterministically resolve canonical relu"
            )
        _registry_op(registry, "relu", domain=domain)
        return "relu"
    return _choose_fixed_or_first_op(node, registry, domain=domain)


def _canonical_params(
    op_name: str, node: DagNodeSpec, *, registry: Any, domain: str, canonical_prefix_field: bool
) -> dict[str, Any]:
    op_def = _registry_op(registry, op_name, domain=domain)
    candidates = param_candidates_for_node(op_def, node=node)
    required = {
        "hidden_dims": CANONICAL_PARAMETER_MAP["hidden_dims"],
        "num_heads": CANONICAL_PARAMETER_MAP["num_heads"],
        "dropout": CANONICAL_PARAMETER_MAP["dropout"],
    }
    config: dict[str, Any] = {}
    for name, param in op_def.params.items():
        if canonical_prefix_field and name in required:
            canonical_value = required[name]
            if param.searchable:
                values = tuple(candidates.get(name, ()))
                if canonical_value not in values:
                    raise ValueError(
                        f"operator {op_name!r} parameter {name!r} cannot resolve canonical value {canonical_value!r}; available={list(values)!r}"
                    )
                config[name] = canonical_value
            elif param.default != canonical_value:
                raise ValueError(
                    f"operator {op_name!r} fixed parameter {name!r}={param.default!r} cannot resolve canonical value {canonical_value!r}"
                )
            continue
        if not param.searchable:
            continue
        values = tuple(candidates.get(name, ()))
        if not values:
            raise ValueError(f"operator {op_name!r} parameter {name!r} has no deterministic candidates")
        config[name] = param.default if param.default in values else values[0]
    return config


def _resolve_node(
    node: DagNodeSpec,
    op_name: str,
    *,
    registry: Any,
    resolver: DAGNodeResolver,
    template: DagSpec,
    prefix_ids: frozenset[str],
) -> ResolvedDagNode:
    config = fixed_params(node)
    if config is None:
        config = _canonical_params(
            op_name, node, registry=registry, domain=template.domain, canonical_prefix_field=node.id in prefix_ids
        )
    input_count = len(template.predecessors(node.id))
    merge = None
    if input_count > 1:
        merge = node.fusion_search_spaces[0] if node.fusion_search_spaces else "sum"
    return resolver.resolve_node(
        node, op_name=op_name, config=config, merge=merge, input_count=input_count, domain=template.domain
    )


def _resolved_validation_spec(template: DagSpec, resolved_nodes: Sequence[ResolvedDagNode]) -> DagSpec:
    resolved_by_id = {node.id: node for node in resolved_nodes}
    nodes: list[DagNodeSpec] = []
    for node in template.nodes:
        fixed_attrs = dict(node.fixed_attrs)
        fixed_attrs["node_type"] = "input" if node.id == template.input_node else resolved_by_id[node.id].op_name
        nodes.append(
            DagNodeSpec(
                id=node.id,
                display_name=node.display_name,
                op_search_space=node.op_search_space,
                fusion_search_spaces=node.fusion_search_spaces,
                position=node.position,
                fixed_attrs=fixed_attrs,
            )
        )
    return DagSpec(
        nodes=tuple(nodes),
        edges=template.edges,
        input_node=template.input_node,
        output_node=template.output_node,
        domain=template.domain,
        metadata=template.metadata,
    )


@dataclass(frozen=True, slots=True)
class SuffixFeasibility:
    required_count: int
    distinct_identities: tuple[str, ...]
    enumerated_valid_proposals: int
    attempted_variants: int
    attempt_limit: int
    exhaustive: bool

    def __post_init__(self) -> None:
        object.__setattr__(self, "distinct_identities", tuple(self.distinct_identities))
        for name in ("required_count", "enumerated_valid_proposals", "attempted_variants", "attempt_limit"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int):
                raise ValueError(f"suffix feasibility {name} must be an integer")
        if self.required_count < 1:
            raise ValueError("suffix feasibility required_count must be positive")
        if self.enumerated_valid_proposals < 0 or self.attempted_variants < 0 or self.attempt_limit < 1:
            raise ValueError("suffix feasibility counters/limit are invalid")
        if any((not isinstance(identity, str) or not identity for identity in self.distinct_identities)):
            raise ValueError("suffix feasibility identities must be non-empty strings")
        if len(set(self.distinct_identities)) != len(self.distinct_identities):
            raise ValueError("suffix feasibility identities must be unique")
        if not isinstance(self.exhaustive, bool):
            raise ValueError("suffix feasibility exhaustive must be a boolean")
        if self.enumerated_valid_proposals < len(self.distinct_identities):
            raise ValueError("valid proposal count cannot be smaller than distinct suffix identities")

    @property
    def feasible(self) -> bool:
        return len(self.distinct_identities) >= self.required_count

    def to_dict(self) -> dict[str, Any]:
        return {
            "required_count": self.required_count,
            "distinct_identities": list(self.distinct_identities),
            "enumerated_valid_proposals": self.enumerated_valid_proposals,
            "attempted_variants": self.attempted_variants,
            "attempt_limit": self.attempt_limit,
            "exhaustive": self.exhaustive,
            "feasible": self.feasible,
        }


def _merge_choices(node: DagNodeSpec, *, input_count: int) -> tuple[str | None, ...]:
    if input_count <= 1:
        return (None,)
    if node.fusion_search_spaces:
        return tuple(dict.fromkeys(node.fusion_search_spaces))
    return ("sum",)


def _node_variants(
    node: DagNodeSpec, registry: Any, *, domain: str, input_count: int
) -> Iterable[tuple[str, dict[str, Any], str | None]]:
    fixed = fixed_params(node)
    if fixed is not None:
        if input_count != 1:
            raise ValueError("fixed dropout requires a single parent")
        yield ("dropout", fixed, None)
        return
    declared = _declared_ops(node)
    if not declared:
        raise ValueError(f"suffix node {node.id!r} has no declared operator choices")
    merges = _merge_choices(node, input_count=input_count)
    for op_name in declared:
        op_def = _registry_op(registry, op_name, domain=domain)
        candidates = param_candidates_for_node(op_def, node=node)
        names = tuple(candidates)
        value_products = itertools.product(*(tuple(candidates[name]) for name in names)) if names else ((),)
        for values in value_products:
            config = {name: value for name, value in zip(names, values, strict=True)}
            for merge in merges:
                yield (op_name, config, merge)


def _suffix_identity(nodes: Sequence[ResolvedDagNode]) -> str:
    payload = [
        {"id": node.id, "op": node.op_name, "params": _jsonable(node.params), "merge": node.merge} for node in nodes
    ]
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def validate_suffix_capacity(
    template: DagSpec,
    registry: Any,
    *,
    prefix_node_ids: Iterable[str],
    prefix_nodes: Mapping[str, ResolvedDagNode] | None = None,
    required_count: int = 7,
    attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> SuffixFeasibility:
    if isinstance(required_count, bool) or not isinstance(required_count, int) or required_count < 1:
        raise ValueError(f"required_count must be >= 1, got {required_count}")
    if isinstance(attempt_limit, bool) or not isinstance(attempt_limit, int) or attempt_limit < 1:
        raise ValueError(f"attempt_limit must be >= 1, got {attempt_limit}")
    prefix_ids = tuple(dict.fromkeys((str(node_id) for node_id in prefix_node_ids)))
    prefix_id_set = frozenset(prefix_ids)
    if not prefix_ids:
        raise ValueError("suffix feasibility requires a non-empty prefix_node_ids set")
    if template.input_node in prefix_id_set:
        raise ValueError("prefix_node_ids must not contain the template input node")
    if prefix_nodes is None:
        raise ValueError("prefix_nodes are required to validate suffix identities")
    if set(prefix_nodes) != set(prefix_id_set):
        raise ValueError("prefix_nodes keys must exactly match prefix_node_ids")
    topological = template.topological_order()
    suffix_nodes = [
        template.node_by_id(node_id)
        for node_id in topological
        if node_id != template.input_node and node_id not in prefix_id_set
    ]
    if not suffix_nodes:
        raise ValueError("canonical prefix leaves no suffix node; cannot prove suffix proposal capacity")
    resolver = DAGNodeResolver(registry)
    chosen: dict[str, ResolvedDagNode] = {}
    identities: list[str] = []
    seen: set[str] = set()
    valid_count = 0
    attempted_variants = 0
    stopped_early = False

    def visit(position: int) -> None:
        nonlocal attempted_variants, stopped_early, valid_count
        if len(identities) >= required_count:
            stopped_early = True
            return
        if position == len(suffix_nodes):
            resolved_by_id = {**dict(prefix_nodes), **chosen}
            resolved = tuple((resolved_by_id[node_id] for node_id in topological if node_id != template.input_node))
            try:
                ResolvedDag(template=template, nodes=resolved)
                errors = validate_dag_topology(
                    _resolved_validation_spec(template, resolved), registry, domain=template.domain
                )
            except Exception:
                return
            if errors:
                return
            valid_count += 1
            suffix_nodes_resolved = tuple((chosen[node.id] for node in suffix_nodes))
            identity = _suffix_identity(suffix_nodes_resolved)
            if identity not in seen:
                seen.add(identity)
                identities.append(identity)
            return
        node = suffix_nodes[position]
        for op_name, params, merge in _node_variants(
            node, registry, domain=template.domain, input_count=len(template.predecessors(node.id))
        ):
            attempted_variants += 1
            if attempted_variants > attempt_limit:
                raise ValueError(
                    f"canonical suffix capacity validation exceeded deterministic attempt limit {attempt_limit} before proving {required_count} distinct identities"
                )
            try:
                chosen[node.id] = resolver.resolve_node(
                    node,
                    op_name=op_name,
                    config=params,
                    merge=merge,
                    input_count=len(template.predecessors(node.id)),
                    domain=template.domain,
                )
            except ValueError:
                continue
            visit(position + 1)
            if stopped_early:
                return

    visit(0)
    report = SuffixFeasibility(
        required_count=required_count,
        distinct_identities=tuple(identities),
        enumerated_valid_proposals=valid_count,
        attempted_variants=attempted_variants,
        attempt_limit=attempt_limit,
        exhaustive=not stopped_early,
    )
    if not report.feasible:
        raise ValueError(
            f"canonical prefix suffix capacity is {len(report.distinct_identities)}, but at least {required_count} distinct legal suffix identities are required"
        )
    return report


@dataclass(frozen=True, slots=True)
class CanonicalPrefixBankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    family: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != CANONICAL_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported canonical bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"unknown canonical operator family for {self.operator!r}")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for canonical operator {self.operator!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("canonical bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        if self.suffix_capacity.required_count < 7 or len(self.suffix_capacity.distinct_identities) < 7:
            raise ValueError("canonical bank entries must prove at least seven suffix identities")

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def resolved_nodes(self) -> tuple[ResolvedDagNode, ...]:
        return tuple((self.prefix_nodes[node_id] for node_id in self.prefix_node_ids))

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "family": self.family,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class CanonicalPrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[CanonicalPrefixBankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    canonical_parameter_map: Mapping[str, Any]
    family_map_version: str = FAMILY_MAP_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != CANONICAL_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported canonical bank schema {self.schema_version!r}")
        if self.source != CANONICAL_BANK_SOURCE:
            raise ValueError(f"unsupported canonical bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("canonical_operator_cover_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported canonical family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("canonical bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("canonical bank_id must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "family_by_bank_idx", MappingProxyType(dict(self.family_by_bank_idx)))
        object.__setattr__(self, "canonical_parameter_map", MappingProxyType(dict(self.canonical_parameter_map)))
        if not self.entries:
            raise ValueError("canonical bank must contain at least one entry")
        if len(self.entries) != len(self.ordered_fingerprints):
            raise ValueError("entries and ordered_fingerprints must have equal length")
        if len(set(self.ordered_fingerprints)) != len(self.ordered_fingerprints):
            raise ValueError("canonical bank runtime fingerprints must be unique")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("canonical bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != self.ordered_fingerprints:
            raise ValueError("ordered_fingerprints must match entry runtime identities")
        if dict(self.family_by_bank_idx) != {entry.bank_idx: entry.family for entry in self.entries}:
            raise ValueError("family_by_bank_idx must match ordered entries")
        if self.canonical_parameter_map != CANONICAL_PARAMETER_MAP:
            raise ValueError("canonical parameter map does not match the frozen v1 map")
        if self.bank_id != _bank_payload_digest(self.to_payload()):
            raise ValueError("canonical bank_id does not match its identity payload")

    @property
    def bank_size(self) -> int:
        return len(self.entries)

    @property
    def payload_hash(self) -> str:
        return self.bank_id

    @property
    def family_map(self) -> Mapping[str, str]:
        return OPERATOR_FAMILY_MAP

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "canonical_parameter_map": dict(self.canonical_parameter_map),
            "family_map_version": self.family_map_version,
            "ordered_runtime_prefix_fingerprints": list(self.ordered_fingerprints),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "bank_id": self.bank_id,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "family_map_version": self.family_map_version,
            "canonical_parameter_map": dict(self.canonical_parameter_map),
            "ordered_fingerprints": list(self.ordered_fingerprints),
            "family_by_bank_idx": {str(key): value for key, value in self.family_by_bank_idx.items()},
            "entries": [entry.to_dict() for entry in self.entries],
            "payload": self.to_payload(),
        }

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def _bank_payload_digest(payload: Mapping[str, Any]) -> str:
    return hashlib.sha256(_stable_json(payload).encode("utf-8")).hexdigest()


def build_canonical_prefix_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | None = None,
    template_hash: str | Path | None = None,
    required_suffix_count: int = 7,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> CanonicalPrefixBank:
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("canonical_operator_cover_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    if (
        isinstance(required_suffix_count, bool)
        or not isinstance(required_suffix_count, int)
        or required_suffix_count < 7
    ):
        raise ValueError("canonical_operator_cover_v1 requires at least seven suffix proposals per entry")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_input = supplied_hashes[0] if supplied_hashes else None
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the first trainable compute-bearing node is not in the runtime depth-1 prefix; canonical_operator_cover_v1 cannot resolve it deterministically"
        )
    resolver = DAGNodeResolver(registry)
    template_hash_hex_value = _resolve_template_hash(template, template_hash_input)
    entries: list[CanonicalPrefixBankEntry] = []
    seen_fingerprints: set[str] = set()
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    for operator in legal_ops:
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            chosen_operator = (
                operator
                if node_id == target_node.id
                else _canonical_op_for_node(
                    node,
                    target_node_id=target_node.id,
                    prefix_ids=structural_prefix_ids,
                    registry=registry,
                    domain=template.domain,
                )
            )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=structural_prefix_ids,
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "canonical resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        if prefix.fingerprint in seen_fingerprints:
            continue
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=required_suffix_count,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            CanonicalPrefixBankEntry(
                schema_version=CANONICAL_BANK_SCHEMA_VERSION,
                bank_idx=len(entries),
                operator=operator,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
        seen_fingerprints.add(prefix.fingerprint)
    if not entries:
        raise ValueError("canonical_operator_cover_v1 produced no distinct runtime prefix fingerprints")
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": CANONICAL_BANK_SCHEMA_VERSION,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "canonical_parameter_map": dict(CANONICAL_PARAMETER_MAP),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
    }
    return CanonicalPrefixBank(
        schema_version=CANONICAL_BANK_SCHEMA_VERSION,
        source=CANONICAL_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        canonical_parameter_map=CANONICAL_PARAMETER_MAP,
        family_map_version=FAMILY_MAP_VERSION,
    )


build_canonical_operator_cover_bank = build_canonical_prefix_bank
build_prefix_policy_bank = build_canonical_prefix_bank
COMMON16_BANK_SCHEMA_VERSION = 1
COMMON16_BANK_SOURCE = "common16_canonical_v1"
COMMON16_REQUIRED_SUFFIX_COUNT = 4
COMMON16_TEMPLATE_NODE_IDS = ("input", "gnn1", "act1", "gnn2", "act2")
COMMON16_TEMPLATE_EDGES = (("input", "gnn1"), ("gnn1", "act1"), ("act1", "gnn2"), ("gnn2", "act2"))
COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT = ("input", "gnn1", "act1", "drop1", "gnn2", "act2", "drop2")
COMMON16_TEMPLATE_EDGES_WITH_DROPOUT = (
    ("input", "gnn1"),
    ("gnn1", "act1"),
    ("act1", "drop1"),
    ("drop1", "gnn2"),
    ("gnn2", "act2"),
    ("act2", "drop2"),
)
COMMON16_GNN_OPS = ("gcn", "gat")
COMMON16_ACTIVATIONS = ("relu",)
COMMON16_HIDDENS = (64, 128)
COMMON16_HEADS = (1,)


def _validate_common16_template(template: DagSpec) -> list[tuple[str, str, str, int]]:
    node_ids = tuple((node.id for node in template.nodes))
    drop_variant = node_ids == COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT
    if node_ids != COMMON16_TEMPLATE_NODE_IDS and (not drop_variant):
        raise ValueError(
            f"common16_canonical_v1 template contract: nodes must be exactly {list(COMMON16_TEMPLATE_NODE_IDS)} (or the fixed-hidden-dropout variant {list(COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT)}), got {list(node_ids)}"
        )
    if drop_variant:
        expected_edges = COMMON16_TEMPLATE_EDGES_WITH_DROPOUT
        expected_output = "drop2"
    else:
        expected_edges = COMMON16_TEMPLATE_EDGES
        expected_output = "act2"
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != expected_edges:
        raise ValueError(
            f"common16_canonical_v1 template contract: topology must be the single chain {list(expected_edges)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != expected_output:
        raise ValueError(
            f"common16_canonical_v1 template contract: input_node/output_node must be ('input', {expected_output!r}), got ({template.input_node!r}, {template.output_node!r})"
        )
    if drop_variant:
        for node_id in ("drop1", "drop2"):
            declared_drop = tuple(template.node_by_id(node_id).op_search_space)
            if declared_drop != ("dropout",):
                raise ValueError(
                    f"common16_canonical_v1 template contract: node {node_id!r} must declare exactly ['dropout'], got {list(declared_drop)}"
                )
    for node_id in ("gnn1", "gnn2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON16_GNN_OPS:
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON16_GNN_OPS)}, got {list(declared)}"
            )
        raw_spaces = node.fixed_attrs.get("param_search_spaces") or {}
        if not isinstance(raw_spaces, dict):
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} param_search_spaces must be an object"
            )
        spaces: dict[str, Any] = dict(raw_spaces)
        if tuple(sorted(spaces)) != ("hidden_dims", "num_heads"):
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} param_search_spaces key set must be exactly ['hidden_dims', 'num_heads'], got {sorted(spaces)!r}"
            )
        if tuple(spaces["hidden_dims"]) != COMMON16_HIDDENS:
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} hidden_dims must be exactly {list(COMMON16_HIDDENS)}, got {list(spaces['hidden_dims'])!r}"
            )
        if tuple(spaces["num_heads"]) != COMMON16_HEADS:
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} num_heads must be exactly {list(COMMON16_HEADS)}, got {list(spaces['num_heads'])!r}"
            )
    for node_id in ("act1", "act2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON16_ACTIVATIONS:
            raise ValueError(
                f"common16_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON16_ACTIVATIONS)}, got {list(declared)}"
            )
    structures: list[tuple[str, str, str, int]] = []
    for op1 in COMMON16_GNN_OPS:
        for hidden1 in COMMON16_HIDDENS:
            for op2 in COMMON16_GNN_OPS:
                for hidden2 in COMMON16_HIDDENS:
                    structures.append((op1, op2, COMMON16_ACTIVATIONS[0], hidden1 * 1000 + hidden2))
    if len(structures) != 16:
        raise AssertionError("the common16 space must enumerate exactly 16 structures")
    return structures


@dataclass(frozen=True, slots=True)
class Common16BankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    family: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON16_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common16 bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"unknown common16 operator family for {self.operator!r}")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for common16 operator {self.operator!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("common16 bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        if (
            self.suffix_capacity.required_count < COMMON16_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < COMMON16_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"common16 bank entries must prove at least {COMMON16_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "family": self.family,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Common16PrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[Common16BankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    canonical_parameter_map: Mapping[str, Any]
    family_map_version: str = FAMILY_MAP_VERSION
    space_digest: str = ""
    space_structures: tuple[tuple[str, str, str, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON16_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common16 bank schema {self.schema_version!r}")
        if self.source != COMMON16_BANK_SOURCE:
            raise ValueError(f"unsupported common16 bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("common16_canonical_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported common16 family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("common16 bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("common16 bank_id must be a lowercase SHA-256 hex digest")
        if not re.fullmatch("[0-9a-f]{64}", self.space_digest):
            raise ValueError("common16 space_digest must be a lowercase SHA-256 hex digest")
        if len(self.space_structures) != 16 or len(set(self.space_structures)) != 16:
            raise ValueError("common16 bank must carry exactly 16 distinct space structures")
        if not self.entries:
            raise ValueError("common16 bank needs at least one prefix entry")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("common16 bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != tuple(self.ordered_fingerprints):
            raise ValueError("common16 ordered fingerprints must match the entry order")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "space_structures", tuple(self.space_structures))
        object.__setattr__(self, "family_by_bank_idx", dict(self.family_by_bank_idx))
        object.__setattr__(self, "canonical_parameter_map", dict(self.canonical_parameter_map))

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_common16_prefix_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | Path | None = None,
    template_hash: str | Path | None = None,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> Common16PrefixBank:
    structures = _validate_common16_template(template)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("common16_canonical_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_input = supplied_hashes[0] if supplied_hashes else None
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the first trainable compute-bearing node is not in the runtime depth-1 prefix; common16_canonical_v1 cannot resolve it deterministically"
        )
    if tuple(legal_ops) != COMMON16_GNN_OPS:
        raise ValueError(
            f"common16_canonical_v1 requires the first trainable node to cover exactly {list(COMMON16_GNN_OPS)}, got {list(legal_ops)}"
        )
    resolver = DAGNodeResolver(registry)
    template_hash_hex_value = _resolve_template_hash(template, template_hash_input)
    entries: list[Common16BankEntry] = []
    seen_fingerprints: set[str] = set()
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    for operator in legal_ops:
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            chosen_operator = (
                operator
                if node_id == target_node.id
                else _canonical_op_for_node(
                    node,
                    target_node_id=target_node.id,
                    prefix_ids=structural_prefix_ids,
                    registry=registry,
                    domain=template.domain,
                )
            )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=structural_prefix_ids,
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "common16 resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        if prefix.fingerprint in seen_fingerprints:
            continue
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=COMMON16_REQUIRED_SUFFIX_COUNT,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            Common16BankEntry(
                schema_version=COMMON16_BANK_SCHEMA_VERSION,
                bank_idx=len(entries),
                operator=operator,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
        seen_fingerprints.add(prefix.fingerprint)
    if not entries:
        raise ValueError("common16_canonical_v1 produced no distinct runtime prefix fingerprints")
    space_payload = {
        "schema": "unisearch.common16_space_v1",
        "ops": list(COMMON16_GNN_OPS),
        "hiddens": list(COMMON16_HIDDENS),
        "heads": list(COMMON16_HEADS),
        "activations": list(COMMON16_ACTIVATIONS),
        "structures": [
            {"op1": op1, "hidden1": code // 1000, "op2": op2, "hidden2": code % 1000, "activation": act}
            for op1, op2, act, code in structures
        ],
    }
    space_digest = _bank_payload_digest(space_payload)
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": COMMON16_BANK_SCHEMA_VERSION,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "canonical_parameter_map": dict(CANONICAL_PARAMETER_MAP),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
        "space_digest": space_digest,
    }
    return Common16PrefixBank(
        schema_version=COMMON16_BANK_SCHEMA_VERSION,
        source=COMMON16_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        canonical_parameter_map=CANONICAL_PARAMETER_MAP,
        family_map_version=FAMILY_MAP_VERSION,
        space_digest=space_digest,
        space_structures=tuple(structures),
    )


COMMON36_BANK_SCHEMA_VERSION = 1
COMMON36_BANK_SOURCE = "common36_canonical_v1"
COMMON36_REQUIRED_SUFFIX_COUNT = 6
COMMON36_GNN_OPS = ("gcn", "gat", "sage")
COMMON36_ACTIVATIONS = ("relu",)
COMMON36_HIDDENS = (64, 128)
COMMON36_HEADS = (1,)


def _validate_common36_template(template: DagSpec) -> list[tuple[str, str, str, int]]:
    node_ids = tuple((node.id for node in template.nodes))
    drop_variant = node_ids == COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT
    if node_ids != COMMON16_TEMPLATE_NODE_IDS and (not drop_variant):
        raise ValueError(
            f"common36_canonical_v1 template contract: nodes must be exactly {list(COMMON16_TEMPLATE_NODE_IDS)} (or the fixed-hidden-dropout variant {list(COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT)}), got {list(node_ids)}"
        )
    if drop_variant:
        expected_edges = COMMON16_TEMPLATE_EDGES_WITH_DROPOUT
        expected_output = "drop2"
    else:
        expected_edges = COMMON16_TEMPLATE_EDGES
        expected_output = "act2"
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != expected_edges:
        raise ValueError(
            f"common36_canonical_v1 template contract: topology must be the single chain {list(expected_edges)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != expected_output:
        raise ValueError(
            f"common36_canonical_v1 template contract: input_node/output_node must be ('input', {expected_output!r}), got ({template.input_node!r}, {template.output_node!r})"
        )
    if drop_variant:
        for node_id in ("drop1", "drop2"):
            declared_drop = tuple(template.node_by_id(node_id).op_search_space)
            if declared_drop != ("dropout",):
                raise ValueError(
                    f"common36_canonical_v1 template contract: node {node_id!r} must declare exactly ['dropout'], got {list(declared_drop)}"
                )
    for node_id in ("gnn1", "gnn2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON36_GNN_OPS:
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON36_GNN_OPS)}, got {list(declared)}"
            )
        raw_spaces = node.fixed_attrs.get("param_search_spaces") or {}
        if not isinstance(raw_spaces, dict):
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} param_search_spaces must be an object"
            )
        spaces: dict[str, Any] = dict(raw_spaces)
        if tuple(sorted(spaces)) != ("hidden_dims", "num_heads"):
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} param_search_spaces key set must be exactly ['hidden_dims', 'num_heads'], got {sorted(spaces)!r}"
            )
        if tuple(spaces["hidden_dims"]) != COMMON36_HIDDENS:
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} hidden_dims must be exactly {list(COMMON36_HIDDENS)}, got {list(spaces['hidden_dims'])!r}"
            )
        if tuple(spaces["num_heads"]) != COMMON36_HEADS:
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} num_heads must be exactly {list(COMMON36_HEADS)}, got {list(spaces['num_heads'])!r}"
            )
    for node_id in ("act1", "act2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON36_ACTIVATIONS:
            raise ValueError(
                f"common36_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON36_ACTIVATIONS)}, got {list(declared)}"
            )
    structures: list[tuple[str, str, str, int]] = []
    for op1 in COMMON36_GNN_OPS:
        for hidden1 in COMMON36_HIDDENS:
            for op2 in COMMON36_GNN_OPS:
                for hidden2 in COMMON36_HIDDENS:
                    structures.append((op1, op2, COMMON36_ACTIVATIONS[0], hidden1 * 1000 + hidden2))
    if len(structures) != 36:
        raise AssertionError("the common36 space must enumerate exactly 36 structures")
    return structures


@dataclass(frozen=True, slots=True)
class Common36BankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    family: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON36_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common36 bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"unknown common36 operator family for {self.operator!r}")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for common36 operator {self.operator!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("common36 bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        if (
            self.suffix_capacity.required_count < COMMON36_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < COMMON36_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"common36 bank entries must prove at least {COMMON36_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "family": self.family,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Common36PrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[Common36BankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    canonical_parameter_map: Mapping[str, Any]
    family_map_version: str = FAMILY_MAP_VERSION
    space_digest: str = ""
    space_structures: tuple[tuple[str, str, str, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON36_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common36 bank schema {self.schema_version!r}")
        if self.source != COMMON36_BANK_SOURCE:
            raise ValueError(f"unsupported common36 bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("common36_canonical_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported common36 family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("common36 bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("common36 bank_id must be a lowercase SHA-256 hex digest")
        if not re.fullmatch("[0-9a-f]{64}", self.space_digest):
            raise ValueError("common36 space_digest must be a lowercase SHA-256 hex digest")
        if len(self.space_structures) != 36 or len(set(self.space_structures)) != 36:
            raise ValueError("common36 bank must carry exactly 36 distinct space structures")
        if not self.entries:
            raise ValueError("common36 bank needs at least one prefix entry")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("common36 bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != tuple(self.ordered_fingerprints):
            raise ValueError("common36 ordered fingerprints must match the entry order")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "space_structures", tuple(self.space_structures))
        object.__setattr__(self, "family_by_bank_idx", dict(self.family_by_bank_idx))
        object.__setattr__(self, "canonical_parameter_map", dict(self.canonical_parameter_map))

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_common36_prefix_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | Path | None = None,
    template_hash: str | Path | None = None,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> Common36PrefixBank:
    structures = _validate_common36_template(template)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("common36_canonical_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_input = supplied_hashes[0] if supplied_hashes else None
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the first trainable compute-bearing node is not in the runtime depth-1 prefix; common36_canonical_v1 cannot resolve it deterministically"
        )
    if tuple(legal_ops) != COMMON36_GNN_OPS:
        raise ValueError(
            f"common36_canonical_v1 requires the first trainable node to cover exactly {list(COMMON36_GNN_OPS)}, got {list(legal_ops)}"
        )
    resolver = DAGNodeResolver(registry)
    template_hash_hex_value = _resolve_template_hash(template, template_hash_input)
    entries: list[Common36BankEntry] = []
    seen_fingerprints: set[str] = set()
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    for operator in legal_ops:
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            chosen_operator = (
                operator
                if node_id == target_node.id
                else _canonical_op_for_node(
                    node,
                    target_node_id=target_node.id,
                    prefix_ids=structural_prefix_ids,
                    registry=registry,
                    domain=template.domain,
                )
            )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=structural_prefix_ids,
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "common36 resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        if prefix.fingerprint in seen_fingerprints:
            continue
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=COMMON36_REQUIRED_SUFFIX_COUNT,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            Common36BankEntry(
                schema_version=COMMON36_BANK_SCHEMA_VERSION,
                bank_idx=len(entries),
                operator=operator,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
        seen_fingerprints.add(prefix.fingerprint)
    if not entries:
        raise ValueError("common36_canonical_v1 produced no distinct runtime prefix fingerprints")
    space_payload = {
        "schema": "unisearch.common36_space_v1",
        "ops": list(COMMON36_GNN_OPS),
        "hiddens": list(COMMON36_HIDDENS),
        "heads": list(COMMON36_HEADS),
        "activations": list(COMMON36_ACTIVATIONS),
        "structures": [
            {"op1": op1, "hidden1": code // 1000, "op2": op2, "hidden2": code % 1000, "activation": act}
            for op1, op2, act, code in structures
        ],
    }
    space_digest = _bank_payload_digest(space_payload)
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": COMMON36_BANK_SCHEMA_VERSION,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "canonical_parameter_map": dict(CANONICAL_PARAMETER_MAP),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
        "space_digest": space_digest,
    }
    return Common36PrefixBank(
        schema_version=COMMON36_BANK_SCHEMA_VERSION,
        source=COMMON36_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        canonical_parameter_map=CANONICAL_PARAMETER_MAP,
        family_map_version=FAMILY_MAP_VERSION,
        space_digest=space_digest,
        space_structures=tuple(structures),
    )


COMMON144_BANK_SCHEMA_VERSION = 1
COMMON144_BANK_SOURCE = "common144_canonical_v1"
COMMON144_REQUIRED_SUFFIX_COUNT = 12
COMMON144_GNN_OPS = ("gcn", "gat", "sage")
COMMON144_ACTIVATIONS = ("relu", "elu")
COMMON144_HIDDENS = (64, 128)
COMMON144_HEADS = (1,)


def _validate_common144_template(template: DagSpec) -> list[tuple[str, str, str, int]]:
    node_ids = tuple((node.id for node in template.nodes))
    drop_variant = node_ids == COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT
    if node_ids != COMMON16_TEMPLATE_NODE_IDS and (not drop_variant):
        raise ValueError(
            f"common144_canonical_v1 template contract: nodes must be exactly {list(COMMON16_TEMPLATE_NODE_IDS)} (or the fixed-hidden-dropout variant {list(COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT)}), got {list(node_ids)}"
        )
    if drop_variant:
        expected_edges = COMMON16_TEMPLATE_EDGES_WITH_DROPOUT
        expected_output = "drop2"
    else:
        expected_edges = COMMON16_TEMPLATE_EDGES
        expected_output = "act2"
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != expected_edges:
        raise ValueError(
            f"common144_canonical_v1 template contract: topology must be the single chain {list(expected_edges)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != expected_output:
        raise ValueError(
            f"common144_canonical_v1 template contract: input_node/output_node must be ('input', {expected_output!r}), got ({template.input_node!r}, {template.output_node!r})"
        )
    if drop_variant:
        for node_id in ("drop1", "drop2"):
            declared_drop = tuple(template.node_by_id(node_id).op_search_space)
            if declared_drop != ("dropout",):
                raise ValueError(
                    f"common144_canonical_v1 template contract: node {node_id!r} must declare exactly ['dropout'], got {list(declared_drop)}"
                )
    for node_id in ("gnn1", "gnn2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON144_GNN_OPS:
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON144_GNN_OPS)}, got {list(declared)}"
            )
        raw_spaces = node.fixed_attrs.get("param_search_spaces") or {}
        if not isinstance(raw_spaces, dict):
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} param_search_spaces must be an object"
            )
        spaces: dict[str, Any] = dict(raw_spaces)
        if tuple(sorted(spaces)) != ("hidden_dims", "num_heads"):
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} param_search_spaces key set must be exactly ['hidden_dims', 'num_heads'], got {sorted(spaces)!r}"
            )
        if tuple(spaces["hidden_dims"]) != COMMON144_HIDDENS:
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} hidden_dims must be exactly {list(COMMON144_HIDDENS)}, got {list(spaces['hidden_dims'])!r}"
            )
        if tuple(spaces["num_heads"]) != COMMON144_HEADS:
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} num_heads must be exactly {list(COMMON144_HEADS)}, got {list(spaces['num_heads'])!r}"
            )
    for node_id in ("act1", "act2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON144_ACTIVATIONS:
            raise ValueError(
                f"common144_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON144_ACTIVATIONS)}, got {list(declared)}"
            )
    structures: list[tuple[str, str, str, int]] = []
    for op1 in COMMON144_GNN_OPS:
        for hidden1 in COMMON144_HIDDENS:
            for act1 in COMMON144_ACTIVATIONS:
                for op2 in COMMON144_GNN_OPS:
                    for hidden2 in COMMON144_HIDDENS:
                        for act2 in COMMON144_ACTIVATIONS:
                            code = (
                                hidden1 * 100000
                                + hidden2 * 100
                                + COMMON144_ACTIVATIONS.index(act1) * 10
                                + COMMON144_ACTIVATIONS.index(act2)
                            )
                            structures.append((f"{op1}-{act1}", f"{op2}-{act2}", "relu_key", code))
    if len(structures) != 144:
        raise AssertionError("the common144 space must enumerate exactly 144 structures")
    return structures


@dataclass(frozen=True, slots=True)
class Common144BankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    family: str
    prefix_activation: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON144_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common144 bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"unknown common144 operator family for {self.operator!r}")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for common144 operator {self.operator!r}")
        if self.prefix_activation not in COMMON144_ACTIVATIONS:
            raise ValueError(f"unknown common144 prefix activation {self.prefix_activation!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("common144 bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        if (
            self.suffix_capacity.required_count < COMMON144_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < COMMON144_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"common144 bank entries must prove at least {COMMON144_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "family": self.family,
            "prefix_activation": self.prefix_activation,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Common144PrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[Common144BankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    canonical_parameter_map: Mapping[str, Any]
    family_map_version: str = FAMILY_MAP_VERSION
    space_digest: str = ""
    space_structures: tuple[tuple[str, str, str, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON144_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common144 bank schema {self.schema_version!r}")
        if self.source != COMMON144_BANK_SOURCE:
            raise ValueError(f"unsupported common144 bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("common144_canonical_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported common144 family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("common144 bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("common144 bank_id must be a lowercase SHA-256 hex digest")
        if not re.fullmatch("[0-9a-f]{64}", self.space_digest):
            raise ValueError("common144 space_digest must be a lowercase SHA-256 hex digest")
        if len(self.space_structures) != 144 or len(set(self.space_structures)) != 144:
            raise ValueError("common144 bank must carry exactly 144 distinct space structures")
        if not self.entries:
            raise ValueError("common144 bank needs at least one prefix entry")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("common144 bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != tuple(self.ordered_fingerprints):
            raise ValueError("common144 ordered fingerprints must match the entry order")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "space_structures", tuple(self.space_structures))
        object.__setattr__(self, "family_by_bank_idx", dict(self.family_by_bank_idx))
        object.__setattr__(self, "canonical_parameter_map", dict(self.canonical_parameter_map))

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_common144_prefix_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | Path | None = None,
    template_hash: str | Path | None = None,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> Common144PrefixBank:
    structures = _validate_common144_template(template)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("common144_canonical_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_input = supplied_hashes[0] if supplied_hashes else None
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the first trainable compute-bearing node is not in the runtime depth-1 prefix; common144_canonical_v1 cannot resolve it deterministically"
        )
    if tuple(legal_ops) != COMMON144_GNN_OPS:
        raise ValueError(
            f"common144_canonical_v1 requires the first trainable node to cover exactly {list(COMMON144_GNN_OPS)}, got {list(legal_ops)}"
        )
    resolver = DAGNodeResolver(registry)
    template_hash_hex_value = _resolve_template_hash(template, template_hash_input)
    entries: list[Common144BankEntry] = []
    seen_fingerprints: set[str] = set()
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    activation_nodes = [
        node_id for node_id in prefix_order if node_id != target_node.id and node_id in structural_prefix_ids
    ]
    for operator in legal_ops:
        for prefix_activation in COMMON144_ACTIVATIONS:
            resolved_nodes: list[ResolvedDagNode] = []
            for node_id in template.topological_order():
                if node_id == template.input_node:
                    continue
                node = template.node_by_id(node_id)
                if node_id == target_node.id:
                    chosen_operator = operator
                elif node_id in activation_nodes and _is_activation_node(node, registry, domain=template.domain):
                    declared = _declared_ops(node)
                    if prefix_activation not in declared:
                        raise ValueError(
                            f"common144_canonical_v1 entry ({operator!r}, {prefix_activation!r}) is outside the template activation space for {node_id!r}; available={list(declared)!r}"
                        )
                    chosen_operator = prefix_activation
                else:
                    chosen_operator = _canonical_op_for_node(
                        node,
                        target_node_id=target_node.id,
                        prefix_ids=structural_prefix_ids,
                        registry=registry,
                        domain=template.domain,
                    )
                resolved_nodes.append(
                    _resolve_node(
                        node,
                        chosen_operator,
                        registry=registry,
                        resolver=resolver,
                        template=template,
                        prefix_ids=structural_prefix_ids,
                    )
                )
            dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
            profile = _profile(
                dag,
                graph_stats=graph_stats,
                input_dim=input_dim,
                strategy=strategy,
                calibration=calibration,
                registry=registry,
            )
            prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
            if tuple(prefix.node_ids) != prefix_order:
                raise ValueError(
                    "common144 resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
                )
            if prefix.fingerprint in seen_fingerprints:
                continue
            prefix_mapping = {
                node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
            }
            feasibility = validate_suffix_capacity(
                template,
                registry,
                prefix_node_ids=prefix.node_ids,
                prefix_nodes=prefix_mapping,
                required_count=COMMON144_REQUIRED_SUFFIX_COUNT,
                attempt_limit=suffix_validation_attempt_limit,
            )
            entries.append(
                Common144BankEntry(
                    schema_version=COMMON144_BANK_SCHEMA_VERSION,
                    bank_idx=len(entries),
                    operator=operator,
                    family=OPERATOR_FAMILY_MAP[operator],
                    prefix_activation=prefix_activation,
                    prefix_node_ids=tuple(prefix.node_ids),
                    prefix_nodes=prefix_mapping,
                    runtime_prefix_fingerprint=prefix.fingerprint,
                    suffix_capacity=feasibility,
                )
            )
            seen_fingerprints.add(prefix.fingerprint)
    if not entries:
        raise ValueError("common144_canonical_v1 produced no distinct runtime prefix fingerprints")
    space_payload = {
        "schema": "unisearch.common144_space_v1",
        "ops": list(COMMON144_GNN_OPS),
        "hiddens": list(COMMON144_HIDDENS),
        "heads": list(COMMON144_HEADS),
        "activations": list(COMMON144_ACTIVATIONS),
        "structures": [
            {"prefix": op_act_pair1, "suffix": op_act_pair2, "code": code}
            for op_act_pair1, op_act_pair2, _kind, code in structures
        ],
    }
    space_digest = _bank_payload_digest(space_payload)
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": COMMON144_BANK_SCHEMA_VERSION,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "canonical_parameter_map": dict(CANONICAL_PARAMETER_MAP),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
        "space_digest": space_digest,
    }
    return Common144PrefixBank(
        schema_version=COMMON144_BANK_SCHEMA_VERSION,
        source=COMMON144_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        canonical_parameter_map=CANONICAL_PARAMETER_MAP,
        family_map_version=FAMILY_MAP_VERSION,
        space_digest=space_digest,
        space_structures=tuple(structures),
    )


COMMON400_BANK_SCHEMA_VERSION = 1
COMMON400_BANK_SOURCE = "common400_canonical_v1"
COMMON400_REQUIRED_SUFFIX_COUNT = 20
COMMON400_GNN_OPS = ("gcn", "gat", "sage")
COMMON400_ACTIVATIONS = ("relu", "elu")
COMMON400_HIDDENS = (64, 128)
COMMON400_HEADS = (1, 2, 4)


def common400_prefix_recipe() -> tuple[tuple[str, int, str], ...]:
    recipe: list[tuple[str, int, str]] = []
    for operator in COMMON400_GNN_OPS:
        for activation in COMMON400_ACTIVATIONS:
            for heads in COMMON400_HEADS if operator == "gat" else (1,):
                recipe.append((operator, heads, activation))
    return tuple(recipe)


def _validate_common400_template(template: DagSpec) -> list[tuple[str, str, str, int]]:
    node_ids = tuple((node.id for node in template.nodes))
    drop_variant = node_ids == COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT
    if node_ids != COMMON16_TEMPLATE_NODE_IDS and (not drop_variant):
        raise ValueError(
            f"common400_canonical_v1 template contract: nodes must be exactly {list(COMMON16_TEMPLATE_NODE_IDS)} (or the fixed-hidden-dropout variant {list(COMMON16_TEMPLATE_NODE_IDS_WITH_DROPOUT)}), got {list(node_ids)}"
        )
    if drop_variant:
        expected_edges = COMMON16_TEMPLATE_EDGES_WITH_DROPOUT
        expected_output = "drop2"
    else:
        expected_edges = COMMON16_TEMPLATE_EDGES
        expected_output = "act2"
    edges = tuple(((edge.source, edge.target) for edge in template.edges))
    if edges != expected_edges:
        raise ValueError(
            f"common400_canonical_v1 template contract: topology must be the single chain {list(expected_edges)}, got {list(edges)}"
        )
    if template.input_node != "input" or template.output_node != expected_output:
        raise ValueError(
            f"common400_canonical_v1 template contract: input_node/output_node must be ('input', {expected_output!r}), got ({template.input_node!r}, {template.output_node!r})"
        )
    if drop_variant:
        for node_id in ("drop1", "drop2"):
            declared_drop = tuple(template.node_by_id(node_id).op_search_space)
            if declared_drop != ("dropout",):
                raise ValueError(
                    f"common400_canonical_v1 template contract: node {node_id!r} must declare exactly ['dropout'], got {list(declared_drop)}"
                )
    for node_id in ("gnn1", "gnn2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON400_GNN_OPS:
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON400_GNN_OPS)}, got {list(declared)}"
            )
        raw_spaces = node.fixed_attrs.get("param_search_spaces") or {}
        if not isinstance(raw_spaces, dict):
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} param_search_spaces must be an object"
            )
        spaces: dict[str, Any] = dict(raw_spaces)
        if tuple(sorted(spaces)) != ("hidden_dims", "num_heads"):
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} param_search_spaces key set must be exactly ['hidden_dims', 'num_heads'], got {sorted(spaces)!r}"
            )
        if tuple(spaces["hidden_dims"]) != COMMON400_HIDDENS:
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} hidden_dims must be exactly {list(COMMON400_HIDDENS)}, got {list(spaces['hidden_dims'])!r}"
            )
        if tuple(spaces["num_heads"]) != COMMON400_HEADS:
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} num_heads must be exactly {list(COMMON400_HEADS)} (gat axis; gcn/sage pinned by derivation), got {list(spaces['num_heads'])!r}"
            )
    for node_id in ("act1", "act2"):
        node = template.node_by_id(node_id)
        effective = node.fixed_attrs.get("node_type", "unresolved")
        if effective not in (None, "unresolved", ""):
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} carries an effective fixed node_type {effective!r}; the declared op space must be the effective space"
            )
        declared = tuple(node.op_search_space)
        if declared != COMMON400_ACTIVATIONS:
            raise ValueError(
                f"common400_canonical_v1 template contract: node {node_id!r} must declare exactly {list(COMMON400_ACTIVATIONS)}, got {list(declared)}"
            )
    structures: list[tuple[str, str, str, int]] = []
    for op1 in COMMON400_GNN_OPS:
        for hidden1 in COMMON400_HIDDENS:
            for act1 in COMMON400_ACTIVATIONS:
                for h1 in COMMON400_HEADS if op1 == "gat" else (1,):
                    for op2 in COMMON400_GNN_OPS:
                        for hidden2 in COMMON400_HIDDENS:
                            for act2 in COMMON400_ACTIVATIONS:
                                for h2 in COMMON400_HEADS if op2 == "gat" else (1,):
                                    code = (
                                        hidden1 * 1000000
                                        + hidden2 * 1000
                                        + COMMON400_ACTIVATIONS.index(act1) * 100
                                        + COMMON400_ACTIVATIONS.index(act2) * 10
                                        + h1 * 2
                                        + h2
                                    )
                                    structures.append(
                                        (
                                            f"{op1}{('@' + str(h1) if op1 == 'gat' else '')}-{act1}",
                                            f"{op2}{('@' + str(h2) if op2 == 'gat' else '')}-{act2}",
                                            "key",
                                            code,
                                        )
                                    )
    if len(structures) != 400:
        raise AssertionError("the common400 space must enumerate exactly 400 structures")
    return structures


@dataclass(frozen=True, slots=True)
class Common400BankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    family: str
    prefix_activation: str
    prefix_num_heads: int
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON400_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common400 bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in OPERATOR_FAMILY_MAP:
            raise ValueError(f"unknown common400 operator family for {self.operator!r}")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for common400 operator {self.operator!r}")
        if self.prefix_activation not in COMMON400_ACTIVATIONS:
            raise ValueError(f"unknown common400 prefix activation {self.prefix_activation!r}")
        expected_heads = COMMON400_HEADS if self.operator == "gat" else (1,)
        if isinstance(self.prefix_num_heads, bool) or self.prefix_num_heads not in expected_heads:
            raise ValueError(f"unknown common400 prefix heads {self.prefix_num_heads!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("common400 bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        if (
            self.suffix_capacity.required_count < COMMON400_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < COMMON400_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"common400 bank entries must prove at least {COMMON400_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "family": self.family,
            "prefix_activation": self.prefix_activation,
            "prefix_num_heads": self.prefix_num_heads,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class Common400PrefixBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[Common400BankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    canonical_parameter_map: Mapping[str, Any]
    family_map_version: str = FAMILY_MAP_VERSION
    space_digest: str = ""
    space_structures: tuple[tuple[str, str, str, int], ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != COMMON400_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported common400 bank schema {self.schema_version!r}")
        if self.source != COMMON400_BANK_SOURCE:
            raise ValueError(f"unsupported common400 bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("common400_canonical_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported common400 family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("common400 bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("common400 bank_id must be a lowercase SHA-256 hex digest")
        if not re.fullmatch("[0-9a-f]{64}", self.space_digest):
            raise ValueError("common400 space_digest must be a lowercase SHA-256 hex digest")
        if len(self.space_structures) != 400 or len(set(self.space_structures)) != 400:
            raise ValueError("common400 bank must carry exactly 400 distinct space structures")
        if not self.entries:
            raise ValueError("common400 bank needs at least one prefix entry")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("common400 bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != tuple(self.ordered_fingerprints):
            raise ValueError("common400 ordered fingerprints must match the entry order")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "space_structures", tuple(self.space_structures))
        object.__setattr__(self, "family_by_bank_idx", dict(self.family_by_bank_idx))
        object.__setattr__(self, "canonical_parameter_map", dict(self.canonical_parameter_map))

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_common400_prefix_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | Path | None = None,
    template_hash: str | Path | None = None,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> Common400PrefixBank:
    structures = _validate_common400_template(template)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("common400_canonical_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_input = supplied_hashes[0] if supplied_hashes else None
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the first trainable compute-bearing node is not in the runtime depth-1 prefix; common400_canonical_v1 cannot resolve it deterministically"
        )
    if tuple(legal_ops) != COMMON400_GNN_OPS:
        raise ValueError(
            f"common400_canonical_v1 requires the first trainable node to cover exactly {list(COMMON400_GNN_OPS)}, got {list(legal_ops)}"
        )
    resolver = DAGNodeResolver(registry)
    template_hash_hex_value = _resolve_template_hash(template, template_hash_input)
    entries: list[Common400BankEntry] = []
    seen_fingerprints: set[str] = set()
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    activation_nodes = [
        node_id for node_id in prefix_order if node_id != target_node.id and node_id in structural_prefix_ids
    ]
    for operator, entry_heads, prefix_activation in common400_prefix_recipe():
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            if node_id == target_node.id and operator == "gat" and (entry_heads != 1):
                config = _canonical_params(
                    operator, node, registry=registry, domain=template.domain, canonical_prefix_field=True
                )
                config["num_heads"] = entry_heads
                resolved_nodes.append(
                    resolver.resolve_node(
                        node,
                        op_name=operator,
                        config=config,
                        merge=None,
                        input_count=len(template.predecessors(node_id)),
                        domain=template.domain,
                    )
                )
                continue
            if node_id == target_node.id:
                chosen_operator = operator
            elif node_id in activation_nodes and _is_activation_node(node, registry, domain=template.domain):
                declared = _declared_ops(node)
                if prefix_activation not in declared:
                    raise ValueError(
                        f"common400_canonical_v1 entry ({operator!r}, {prefix_activation!r}) is outside the template activation space for {node_id!r}; available={list(declared)!r}"
                    )
                chosen_operator = prefix_activation
            else:
                chosen_operator = _canonical_op_for_node(
                    node,
                    target_node_id=target_node.id,
                    prefix_ids=structural_prefix_ids,
                    registry=registry,
                    domain=template.domain,
                )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=structural_prefix_ids,
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "common400 resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        if prefix.fingerprint in seen_fingerprints:
            continue
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=COMMON400_REQUIRED_SUFFIX_COUNT,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            Common400BankEntry(
                schema_version=COMMON400_BANK_SCHEMA_VERSION,
                bank_idx=len(entries),
                operator=operator,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_activation=prefix_activation,
                prefix_num_heads=entry_heads,
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
        seen_fingerprints.add(prefix.fingerprint)
    if not entries:
        raise ValueError("common400_canonical_v1 produced no distinct runtime prefix fingerprints")
    space_payload = {
        "schema": "unisearch.common400_space_v1",
        "ops": list(COMMON400_GNN_OPS),
        "hiddens": list(COMMON400_HIDDENS),
        "heads": list(COMMON400_HEADS),
        "activations": list(COMMON400_ACTIVATIONS),
        "structures": [{"prefix": p, "suffix": sx, "code": code} for p, sx, _kind, code in structures],
    }
    space_digest = _bank_payload_digest(space_payload)
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": COMMON400_BANK_SCHEMA_VERSION,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "canonical_parameter_map": dict(CANONICAL_PARAMETER_MAP),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
        "space_digest": space_digest,
    }
    return Common400PrefixBank(
        schema_version=COMMON400_BANK_SCHEMA_VERSION,
        source=COMMON400_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        canonical_parameter_map=CANONICAL_PARAMETER_MAP,
        family_map_version=FAMILY_MAP_VERSION,
        space_digest=space_digest,
        space_structures=tuple(structures),
    )


BALANCED_BANK_SCHEMA_VERSION = 1
BALANCED_BANK_REQUIRED_SUFFIX_COUNT = 8


def _balanced_forced_params(
    operator: str, width: int, *, node: DagNodeSpec, registry: Any, domain: str
) -> dict[str, Any]:
    op_def = _registry_op(registry, operator, domain=domain)
    candidates = param_candidates_for_node(op_def, node=node)
    config: dict[str, Any] = {"hidden_dims": width}
    for name, value in config.items():
        values = tuple(candidates.get(name, ()))
        if value not in values:
            raise ValueError(
                f"balanced_operator_width_v1 entry ({operator!r}, width={width}) is outside the template param_search_spaces for {name!r}; available={list(values)!r}"
            )
    if operator == "gat":
        heads_values = tuple(candidates.get("num_heads", ()))
        if BALANCED_BANK_GAT_HEADS not in heads_values:
            raise ValueError(
                f"balanced_operator_width_v1 requires gat num_heads={BALANCED_BANK_GAT_HEADS}; available={list(heads_values)!r}"
            )
        config["num_heads"] = BALANCED_BANK_GAT_HEADS
    return config


def _balanced_entry_structural_fingerprint(
    entry_nodes: Mapping[str, ResolvedDagNode], node_ids: tuple[str, ...]
) -> str:
    from swiftgnas.ir.dag import DagEdgeSpec
    from swiftgnas.search.probe import runtime_prefix_identity

    minimal = DagSpec(
        nodes=(
            DagNodeSpec(id="input", display_name="input"),
            *(
                DagNodeSpec(id=node_id, display_name=node_id, op_search_space=(node.op_name,))
                for node_id, node in zip(node_ids, entry_nodes.values(), strict=True)
            ),
        ),
        edges=tuple(
            (
                DagEdgeSpec(source=left, target=right)
                for left, right in zip(("input", *node_ids[:-1]), node_ids, strict=True)
            )
        ),
        input_node="input",
        output_node=node_ids[-1],
        domain="gnn",
    )
    fingerprint, _ids, _depth = runtime_prefix_identity(
        ResolvedDag(template=minimal, nodes=tuple((entry_nodes[node_id] for node_id in node_ids))), prefix_depth=1
    )
    return fingerprint


@dataclass(frozen=True, slots=True)
class BalancedBankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    width: int
    family: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility
    regularization_recipe: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != BALANCED_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported balanced bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in BALANCED_BANK_OPERATORS:
            raise ValueError(f"balanced bank operator {self.operator!r} is outside the bank16 recipe")
        if self.width not in BALANCED_BANK_WIDTHS:
            raise ValueError(f"balanced bank width {self.width!r} is outside the bank16 recipe")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for balanced operator {self.operator!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("balanced bank entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        if any((not isinstance(node_id, str) or not node_id for node_id in self.prefix_node_ids)):
            raise ValueError("prefix_node_ids must contain non-empty strings")
        if len(set(self.prefix_node_ids)) != len(self.prefix_node_ids):
            raise ValueError("prefix_node_ids must be unique")
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        validate_entry(self.prefix_node_ids, self.prefix_nodes, self.regularization_recipe)
        gnn1 = self.prefix_nodes["gnn1"]
        act1 = self.prefix_nodes["act1"]
        if gnn1.op_name != self.operator:
            raise ValueError(
                f"balanced bank entry {self.bank_idx} labels operator {self.operator!r} but resolves gnn1 to {gnn1.op_name!r}"
            )
        if act1.op_name != BALANCED_BANK_ACTIVATION:
            raise ValueError(
                f"balanced bank entry {self.bank_idx} must resolve act1 to {BALANCED_BANK_ACTIVATION!r}, got {act1.op_name!r}"
            )
        if int(dict(gnn1.params).get("hidden_dims", -1)) != self.width:
            raise ValueError(
                f"balanced bank entry {self.bank_idx} labels width {self.width} but resolves hidden_dims={gnn1.params.get('hidden_dims')!r}"
            )
        if self.operator == "gat" and int(dict(gnn1.params).get("num_heads", -1)) != BALANCED_BANK_GAT_HEADS:
            raise ValueError(f"balanced bank gat entry must resolve num_heads={BALANCED_BANK_GAT_HEADS}")
        structural = _balanced_entry_structural_fingerprint(self.prefix_nodes, self.prefix_node_ids)
        if structural != self.runtime_prefix_fingerprint:
            raise ValueError(
                f"balanced bank entry {self.bank_idx} resolved prefix nodes do not reproduce the recorded runtime prefix fingerprint"
            )
        if (
            self.suffix_capacity.required_count < BALANCED_BANK_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < BALANCED_BANK_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"balanced bank entries must prove at least {BALANCED_BANK_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    @property
    def resolved_nodes(self) -> tuple[ResolvedDagNode, ...]:
        return tuple((self.prefix_nodes[node_id] for node_id in self.prefix_node_ids))

    @property
    def nodes(self) -> Mapping[str, ResolvedDagNode]:
        return self.prefix_nodes

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "width": self.width,
            **({META: dict(self.regularization_recipe)} if self.regularization_recipe is not None else {}),
            "family": self.family,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class BalancedOperatorWidthBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[BalancedBankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    family_map_version: str = FAMILY_MAP_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != BALANCED_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported balanced bank schema {self.schema_version!r}")
        if self.source != BALANCED_BANK_SOURCE:
            raise ValueError(f"unsupported balanced bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("balanced_operator_width_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported balanced family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("balanced bank template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("balanced bank_id must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "family_by_bank_idx", MappingProxyType(dict(self.family_by_bank_idx)))
        recipe = balanced_recipe_entries()
        if tuple(((entry.operator, entry.width) for entry in self.entries)) != recipe:
            raise ValueError("balanced bank entries must follow the frozen width-outer/operator-inner recipe")
        if len(self.entries) != len(self.ordered_fingerprints):
            raise ValueError("entries and ordered_fingerprints must have equal length")
        if len(set(self.ordered_fingerprints)) != len(self.ordered_fingerprints):
            raise ValueError("balanced bank runtime fingerprints must be unique")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("balanced bank entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != self.ordered_fingerprints:
            raise ValueError("ordered_fingerprints must match entry runtime identities")
        if dict(self.family_by_bank_idx) != {entry.bank_idx: entry.family for entry in self.entries}:
            raise ValueError("family_by_bank_idx must match ordered entries")
        if self.bank_id != _bank_payload_digest(self.to_payload()):
            raise ValueError("balanced bank_id does not match its identity payload")

    @property
    def bank_size(self) -> int:
        return len(self.entries)

    @property
    def payload_hash(self) -> str:
        return self.bank_id

    @property
    def family_map(self) -> Mapping[str, str]:
        return OPERATOR_FAMILY_MAP

    def to_payload(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "recipe": balanced_recipe_payload(),
            "family_map_version": self.family_map_version,
            "ordered_runtime_prefix_fingerprints": list(self.ordered_fingerprints),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "bank_id": self.bank_id,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "family_map_version": self.family_map_version,
            "recipe": balanced_recipe_payload(),
            "ordered_fingerprints": list(self.ordered_fingerprints),
            "family_by_bank_idx": {str(key): value for key, value in self.family_by_bank_idx.items()},
            "entries": [entry.to_dict() for entry in self.entries],
            "payload": self.to_payload(),
        }

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_balanced_operator_width_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | None = None,
    template_hash: str | Path | None = None,
    required_suffix_count: int = BALANCED_BANK_REQUIRED_SUFFIX_COUNT,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> BalancedOperatorWidthBank:
    from swiftgnas.policy.bank16_contract import validate_bank16_template_contract

    validate_template(template, registry, validate_bank16_template_contract)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("balanced_operator_width_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    if (
        isinstance(required_suffix_count, bool)
        or not isinstance(required_suffix_count, int)
        or required_suffix_count < BALANCED_BANK_REQUIRED_SUFFIX_COUNT
    ):
        raise ValueError(
            f"balanced_operator_width_v1 requires at least {BALANCED_BANK_REQUIRED_SUFFIX_COUNT} suffix proposals per entry"
        )
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_hex_value = _resolve_template_hash(template, supplied_hashes[0] if supplied_hashes else None)
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    if tuple(legal_ops) != BALANCED_BANK_OPERATORS:
        raise ValueError(
            f"balanced_operator_width_v1 requires the first compute node to declare exactly {list(BALANCED_BANK_OPERATORS)}, got {list(legal_ops)}"
        )
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the bank16 target node is not in the runtime depth-1 prefix; balanced_operator_width_v1 cannot resolve it deterministically"
        )
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    resolver = DAGNodeResolver(registry)
    entries: list[BalancedBankEntry] = []
    for operator, width in balanced_recipe_entries():
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            if node_id == target_node.id:
                resolved_nodes.append(
                    resolver.resolve_node(
                        node,
                        op_name=operator,
                        config=_balanced_forced_params(
                            operator, width, node=node, registry=registry, domain=template.domain
                        ),
                        merge=None,
                        input_count=len(template.predecessors(node_id)),
                        domain=template.domain,
                    )
                )
                continue
            chosen_operator = _canonical_op_for_node(
                node,
                target_node_id=target_node.id,
                prefix_ids=structural_prefix_ids,
                registry=registry,
                domain=template.domain,
            )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=frozenset(),
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "balanced resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        gat_node = next((node for node in prefix.node_ids if node == target_node.id))
        target_params = dict(next((node for node in dag.nodes if node.id == gat_node)).params)
        if target_params.get("hidden_dims") != width:
            raise ValueError("balanced bank entry resolved a different width than its recipe")
        if operator == "gat" and target_params.get("num_heads") != BALANCED_BANK_GAT_HEADS:
            raise ValueError("balanced bank gat entry must resolve num_heads=1")
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=required_suffix_count,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            BalancedBankEntry(
                schema_version=BALANCED_BANK_SCHEMA_VERSION,
                regularization_recipe=template.metadata.get(META),
                bank_idx=len(entries),
                operator=operator,
                width=width,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": BALANCED_BANK_SCHEMA_VERSION,
        "source": BALANCED_BANK_SOURCE,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "recipe": balanced_recipe_payload(),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
    }
    return BalancedOperatorWidthBank(
        schema_version=BALANCED_BANK_SCHEMA_VERSION,
        source=BALANCED_BANK_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        family_map_version=FAMILY_MAP_VERSION,
    )


SEEDED_CATALOG_BANK_SCHEMA_VERSION = 1
SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT = 8


def _seeded_forced_params(
    operator: str, width: int, heads: int, *, node: DagNodeSpec, registry: Any, domain: str
) -> dict[str, Any]:
    op_def = _registry_op(registry, operator, domain=domain)
    candidates = param_candidates_for_node(op_def, node=node)
    config: dict[str, Any] = {"hidden_dims": width}
    values = tuple(candidates.get("hidden_dims", ()))
    if width not in values:
        raise ValueError(
            f"seeded_prefix_catalog_v1 entry ({operator!r}, width={width}) is outside the template param_search_spaces for 'hidden_dims'; available={list(values)!r}"
        )
    if operator == "gat":
        heads_values = tuple(candidates.get("num_heads", ()))
        if heads not in heads_values:
            raise ValueError(
                f"seeded_prefix_catalog_v1 requires gat num_heads={heads}; available={list(heads_values)!r}"
            )
        config["num_heads"] = heads
    return config


@dataclass(frozen=True, slots=True)
class SeededCatalogBankEntry:
    schema_version: int
    bank_idx: int
    operator: str
    width: int
    activation: str
    heads: int
    family: str
    prefix_node_ids: tuple[str, ...]
    prefix_nodes: Mapping[str, ResolvedDagNode]
    runtime_prefix_fingerprint: str
    suffix_capacity: SuffixFeasibility
    regularization_recipe: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SEEDED_CATALOG_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported seeded catalog bank entry schema {self.schema_version!r}")
        if isinstance(self.bank_idx, bool) or not isinstance(self.bank_idx, int) or self.bank_idx < 0:
            raise ValueError("bank_idx must be non-negative")
        if self.operator not in BALANCED_BANK_OPERATORS:
            raise ValueError(f"seeded catalog operator {self.operator!r} is outside the catalog recipe")
        if self.width not in BALANCED_BANK_WIDTHS:
            raise ValueError(f"seeded catalog width {self.width!r} is outside the catalog recipe")
        if self.activation not in (BALANCED_BANK_ACTIVATION, "elu"):
            raise ValueError(f"seeded catalog activation {self.activation!r} is outside the catalog recipe")
        if isinstance(self.heads, bool) or not isinstance(self.heads, int) or self.heads < 1:
            raise ValueError("seeded catalog heads must be a positive integer")
        if self.operator == "gat" and self.heads not in (1, 2, 4):
            raise ValueError("seeded catalog gat heads must be one of 1/2/4")
        if self.operator != "gat" and self.heads != 1:
            raise ValueError("non-attention catalog entries must not pin heads")
        if self.family != OPERATOR_FAMILY_MAP[self.operator]:
            raise ValueError(f"family mismatch for seeded catalog operator {self.operator!r}")
        if not self.prefix_node_ids or not self.runtime_prefix_fingerprint:
            raise ValueError("seeded catalog entries need prefix nodes and a runtime fingerprint")
        if not re.fullmatch("[0-9a-f]{64}", self.runtime_prefix_fingerprint):
            raise ValueError("runtime_prefix_fingerprint must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "prefix_node_ids", tuple(self.prefix_node_ids))
        ordered = dict(self.prefix_nodes)
        if set(ordered) != set(self.prefix_node_ids):
            raise ValueError("prefix_nodes keys must match prefix_node_ids")
        object.__setattr__(self, "prefix_nodes", MappingProxyType({key: ordered[key] for key in self.prefix_node_ids}))
        validate_entry(self.prefix_node_ids, self.prefix_nodes, self.regularization_recipe)
        gnn1 = self.prefix_nodes["gnn1"]
        act1 = self.prefix_nodes["act1"]
        if gnn1.op_name != self.operator:
            raise ValueError(
                f"seeded catalog entry {self.bank_idx} labels operator {self.operator!r} but resolves gnn1 to {gnn1.op_name!r}"
            )
        if act1.op_name != self.activation:
            raise ValueError(
                f"seeded catalog entry {self.bank_idx} must resolve act1 to {self.activation!r}, got {act1.op_name!r}"
            )
        if int(dict(gnn1.params).get("hidden_dims", -1)) != self.width:
            raise ValueError(
                f"seeded catalog entry {self.bank_idx} labels width {self.width} but resolves hidden_dims={gnn1.params.get('hidden_dims')!r}"
            )
        if self.operator == "gat" and int(dict(gnn1.params).get("num_heads", -1)) != self.heads:
            raise ValueError(f"seeded catalog gat entry must resolve num_heads={self.heads}")
        structural = _balanced_entry_structural_fingerprint(self.prefix_nodes, self.prefix_node_ids)
        if structural != self.runtime_prefix_fingerprint:
            raise ValueError(
                f"seeded catalog entry {self.bank_idx} resolved prefix nodes do not reproduce the recorded runtime prefix fingerprint"
            )
        if (
            self.suffix_capacity.required_count < SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT
            or len(self.suffix_capacity.distinct_identities) < SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT
        ):
            raise ValueError(
                f"seeded catalog entries must prove at least {SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT} suffix identities"
            )

    @property
    def prefix_fingerprint(self) -> str:
        return self.runtime_prefix_fingerprint

    def as_mapping(self) -> dict[str, ResolvedDagNode]:
        return dict(self.prefix_nodes)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "operator": self.operator,
            "width": self.width,
            **({META: dict(self.regularization_recipe)} if self.regularization_recipe is not None else {}),
            "activation": self.activation,
            "heads": self.heads,
            "family": self.family,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "prefix_resolved_nodes": {
                node_id: {"id": node.id, "op_name": node.op_name, "params": _jsonable(node.params), "merge": node.merge}
                for node_id, node in self.prefix_nodes.items()
            },
            "suffix_feasibility": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True, slots=True)
class SeededCatalogBank:
    schema_version: int
    source: str
    bank_id: str
    template_hash: str
    prefix_depth: int
    entries: tuple[SeededCatalogBankEntry, ...]
    ordered_fingerprints: tuple[str, ...]
    family_by_bank_idx: Mapping[int, str]
    family_map_version: str = FAMILY_MAP_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.schema_version, bool)
            or not isinstance(self.schema_version, int)
            or self.schema_version != SEEDED_CATALOG_BANK_SCHEMA_VERSION
        ):
            raise ValueError(f"unsupported seeded catalog bank schema {self.schema_version!r}")
        if self.source != _SEEDED_CATALOG_SOURCE:
            raise ValueError(f"unsupported seeded catalog bank source {self.source!r}")
        if isinstance(self.prefix_depth, bool) or not isinstance(self.prefix_depth, int) or self.prefix_depth != 1:
            raise ValueError("seeded_prefix_catalog_v1 supports only prefix_depth=1")
        if self.family_map_version != FAMILY_MAP_VERSION:
            raise ValueError(f"unsupported seeded family map version {self.family_map_version!r}")
        if not isinstance(self.template_hash, str) or not self.template_hash:
            raise ValueError("seeded catalog template_hash must be a non-empty string")
        if not re.fullmatch("[0-9a-f]{64}", self.bank_id):
            raise ValueError("seeded catalog bank_id must be a lowercase SHA-256 hex digest")
        object.__setattr__(self, "entries", tuple(self.entries))
        object.__setattr__(self, "ordered_fingerprints", tuple(self.ordered_fingerprints))
        object.__setattr__(self, "family_by_bank_idx", MappingProxyType(dict(self.family_by_bank_idx)))
        if (
            tuple(((entry.operator, entry.width, entry.activation, entry.heads) for entry in self.entries))
            != _seeded_entries()
        ):
            raise ValueError("seeded catalog entries must follow the frozen 40-entry recipe")
        if len(self.entries) != len(self.ordered_fingerprints):
            raise ValueError("entries and ordered_fingerprints must have equal length")
        if len(set(self.ordered_fingerprints)) != len(self.ordered_fingerprints):
            raise ValueError("seeded catalog runtime fingerprints must be unique")
        if tuple((entry.bank_idx for entry in self.entries)) != tuple(range(len(self.entries))):
            raise ValueError("seeded catalog entries must have contiguous bank_idx order")
        if tuple((entry.runtime_prefix_fingerprint for entry in self.entries)) != self.ordered_fingerprints:
            raise ValueError("ordered_fingerprints must match entry runtime identities")
        if dict(self.family_by_bank_idx) != {entry.bank_idx: entry.family for entry in self.entries}:
            raise ValueError("family_by_bank_idx must match ordered entries")
        if self.bank_id != _bank_payload_digest(self.to_payload()):
            raise ValueError("seeded catalog bank_id does not match its identity payload")

    @property
    def bank_size(self) -> int:
        return len(self.entries)

    @property
    def payload_hash(self) -> str:
        return self.bank_id

    def to_payload(self) -> dict[str, Any]:
        from swiftgnas.policy.seeded_catalog import seeded_catalog_recipe_payload

        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "recipe": seeded_catalog_recipe_payload(),
            "family_map_version": self.family_map_version,
            "ordered_runtime_prefix_fingerprints": list(self.ordered_fingerprints),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "source": self.source,
            "bank_id": self.bank_id,
            "template_hash": self.template_hash,
            "prefix_depth": self.prefix_depth,
            "family_map_version": self.family_map_version,
            "ordered_fingerprints": list(self.ordered_fingerprints),
            "family_by_bank_idx": {str(key): value for key, value in self.family_by_bank_idx.items()},
            "entries": [entry.to_dict() for entry in self.entries],
            "payload": self.to_payload(),
        }

    def as_prefix_bank(self) -> list[dict[str, ResolvedDagNode]]:
        return [entry.as_mapping() for entry in self.entries]


def build_seeded_catalog_bank(
    template: DagSpec,
    registry: Any,
    *,
    graph_stats: Any,
    input_dim: int,
    strategy: str = "static_khop",
    calibration: Any | None = None,
    prefix_depth: int = 1,
    template_hash_value: str | Path | None = None,
    template_hash_hex: str | None = None,
    template_hash: str | Path | None = None,
    required_suffix_count: int = SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT,
    suffix_validation_attempt_limit: int = DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT,
) -> SeededCatalogBank:
    from swiftgnas.policy.seeded_catalog import SEEDED_CATALOG_SOURCE as _SOURCE
    from swiftgnas.policy.seeded_catalog import validate_seeded_catalog_template_contract

    validate_template(template, registry, validate_seeded_catalog_template_contract)
    if isinstance(prefix_depth, bool) or not isinstance(prefix_depth, int) or prefix_depth != 1:
        raise ValueError("seeded_prefix_catalog_v1 supports only prefix_depth=1")
    if isinstance(input_dim, bool) or not isinstance(input_dim, int) or input_dim <= 0:
        raise ValueError(f"input_dim must be > 0, got {input_dim}")
    if graph_stats is None:
        raise ValueError("graph_stats is required to derive the production PrefixSpec fingerprint")
    supplied_hashes = [value for value in (template_hash_value, template_hash_hex, template_hash) if value is not None]
    if len(supplied_hashes) > 1:
        raise ValueError("provide at most one of template_hash_value, template_hash_hex, or template_hash")
    template_hash_hex_value = _resolve_template_hash(template, supplied_hashes[0] if supplied_hashes else None)
    target_node, legal_ops = find_first_trainable_compute_node(template, registry)
    if tuple(legal_ops) != BALANCED_BANK_OPERATORS:
        raise ValueError(
            f"seeded_prefix_catalog_v1 requires the first compute node to declare exactly {list(BALANCED_BANK_OPERATORS)}, got {list(legal_ops)}"
        )
    structural_prefix_ids = frozenset(_structural_prefix_ids(template))
    if target_node.id not in structural_prefix_ids:
        raise ValueError(
            "the seeded catalog target node is not in the runtime depth-1 prefix; seeded_prefix_catalog_v1 cannot resolve it deterministically"
        )
    prefix_order = tuple((node_id for node_id in template.topological_order() if node_id in structural_prefix_ids))
    resolver = DAGNodeResolver(registry)
    entries: list[SeededCatalogBankEntry] = []
    for operator, width, activation, heads in _seeded_entries():
        resolved_nodes: list[ResolvedDagNode] = []
        for node_id in template.topological_order():
            if node_id == template.input_node:
                continue
            node = template.node_by_id(node_id)
            if node_id == target_node.id:
                resolved_nodes.append(
                    resolver.resolve_node(
                        node,
                        op_name=operator,
                        config=_seeded_forced_params(
                            operator, width, heads, node=node, registry=registry, domain=template.domain
                        ),
                        merge=None,
                        input_count=len(template.predecessors(node_id)),
                        domain=template.domain,
                    )
                )
                continue
            if node_id == "act1" and node_id in structural_prefix_ids:
                declared_activation = tuple(node.op_search_space)
                if activation not in declared_activation:
                    raise ValueError(
                        f"seeded_prefix_catalog_v1 activation {activation!r} is outside the template prefix activation space {list(declared_activation)}"
                    )
                _registry_op(registry, activation, domain=template.domain)
                resolved_nodes.append(
                    resolver.resolve_node(
                        node,
                        op_name=activation,
                        config={},
                        merge=None,
                        input_count=len(template.predecessors(node_id)),
                        domain=template.domain,
                    )
                )
                continue
            chosen_operator = _canonical_op_for_node(
                node, target_node_id=target_node.id, prefix_ids=frozenset(), registry=registry, domain=template.domain
            )
            resolved_nodes.append(
                _resolve_node(
                    node,
                    chosen_operator,
                    registry=registry,
                    resolver=resolver,
                    template=template,
                    prefix_ids=frozenset(),
                )
            )
        dag = ResolvedDag(template=template, nodes=tuple(resolved_nodes))
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=prefix_depth, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_order:
            raise ValueError(
                "seeded catalog resolved DAG changed the structural prefix node set; runtime identity cannot be made deterministic"
            )
        prefix_mapping = {
            node_id: next((node for node in dag.nodes if node.id == node_id)) for node_id in prefix.node_ids
        }
        feasibility = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix.node_ids,
            prefix_nodes=prefix_mapping,
            required_count=required_suffix_count,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            SeededCatalogBankEntry(
                schema_version=SEEDED_CATALOG_BANK_SCHEMA_VERSION,
                regularization_recipe=template.metadata.get(META),
                bank_idx=len(entries),
                operator=operator,
                width=width,
                activation=activation,
                heads=heads,
                family=OPERATOR_FAMILY_MAP[operator],
                prefix_node_ids=tuple(prefix.node_ids),
                prefix_nodes=prefix_mapping,
                runtime_prefix_fingerprint=prefix.fingerprint,
                suffix_capacity=feasibility,
            )
        )
    from swiftgnas.policy.seeded_catalog import seeded_catalog_recipe_payload

    ordered_fingerprints = tuple((entry.runtime_prefix_fingerprint for entry in entries))
    payload = {
        "schema_version": SEEDED_CATALOG_BANK_SCHEMA_VERSION,
        "source": _SOURCE,
        "template_hash": template_hash_hex_value,
        "prefix_depth": prefix_depth,
        "recipe": seeded_catalog_recipe_payload(),
        "family_map_version": FAMILY_MAP_VERSION,
        "ordered_runtime_prefix_fingerprints": list(ordered_fingerprints),
    }
    return SeededCatalogBank(
        schema_version=SEEDED_CATALOG_BANK_SCHEMA_VERSION,
        source=_SOURCE,
        bank_id=_bank_payload_digest(payload),
        template_hash=template_hash_hex_value,
        prefix_depth=prefix_depth,
        entries=tuple(entries),
        ordered_fingerprints=ordered_fingerprints,
        family_by_bank_idx={entry.bank_idx: entry.family for entry in entries},
        family_map_version=FAMILY_MAP_VERSION,
    )


def build_prefix_bank_for_source(bank_source: Any, template: DagSpec, registry: Any, **kwargs: Any) -> Any:
    from swiftgnas.ir.dag.per_head import BANK_SOURCE, FULL_PROFILE, META, PROFILE, validate_profile
    from swiftgnas.policy.bank16_contract import CANONICAL_BANK_SOURCE as _CANONICAL_SOURCE

    validate_profile(template)
    from swiftgnas.policy.bank24 import BANK_SOURCES as _FULL_AXES_SOURCES

    if bank_source in _FULL_AXES_SOURCES:
        from swiftgnas.policy.bank24 import build_bank24

        return build_bank24(template, registry, source=bank_source, **kwargs)
    if template.metadata.get(META) == FULL_PROFILE:
        raise ValueError("full-axes template requires a paired full-axes bank source")
    if bank_source == BANK_SOURCE:
        from swiftgnas.policy.common_gat_per_head import build_per_head_prefix_bank

        return build_per_head_prefix_bank(template, registry, **kwargs)
    if template.metadata.get(META) == PROFILE:
        raise ValueError("per-head template requires its paired per-head bank source")
    if bank_source == _CANONICAL_SOURCE:
        return build_canonical_prefix_bank(template, registry, **kwargs)
    if bank_source == COMMON16_BANK_SOURCE:
        return build_common16_prefix_bank(template, registry, **kwargs)
    if bank_source == COMMON36_BANK_SOURCE:
        return build_common36_prefix_bank(template, registry, **kwargs)
    if bank_source == COMMON144_BANK_SOURCE:
        return build_common144_prefix_bank(template, registry, **kwargs)
    if bank_source == COMMON400_BANK_SOURCE:
        return build_common400_prefix_bank(template, registry, **kwargs)
    if bank_source == BALANCED_BANK_SOURCE:
        return build_balanced_operator_width_bank(template, registry, **kwargs)
    from swiftgnas.policy.seeded_catalog import SEEDED_CATALOG_SOURCE as _SEEDED_SOURCE

    if bank_source == _SEEDED_SOURCE:
        return build_seeded_catalog_bank(template, registry, **kwargs)
    raise ValueError(f"unknown prefix bank source {bank_source!r}")


__all__ = [
    "BALANCED_BANK_SCHEMA_VERSION",
    "BALANCED_BANK_SOURCE",
    "BALANCED_BANK_REQUIRED_SUFFIX_COUNT",
    "BalancedBankEntry",
    "BalancedOperatorWidthBank",
    "CANONICAL_BANK_SCHEMA_VERSION",
    "CANONICAL_BANK_SOURCE",
    "CANONICAL_PARAMETER_MAP",
    "DEFAULT_SUFFIX_VALIDATION_ATTEMPT_LIMIT",
    "FAMILY_MAP_VERSION",
    "OPERATOR_FAMILY_MAP",
    "CanonicalPrefixBank",
    "CanonicalPrefixBankEntry",
    "COMMON16_BANK_SCHEMA_VERSION",
    "COMMON16_BANK_SOURCE",
    "COMMON16_REQUIRED_SUFFIX_COUNT",
    "COMMON36_BANK_SCHEMA_VERSION",
    "COMMON36_BANK_SOURCE",
    "COMMON36_REQUIRED_SUFFIX_COUNT",
    "COMMON144_BANK_SCHEMA_VERSION",
    "COMMON144_BANK_SOURCE",
    "COMMON144_REQUIRED_SUFFIX_COUNT",
    "COMMON400_BANK_SCHEMA_VERSION",
    "COMMON400_BANK_SOURCE",
    "COMMON400_REQUIRED_SUFFIX_COUNT",
    "Common16BankEntry",
    "Common16PrefixBank",
    "build_common16_prefix_bank",
    "SEEDED_CATALOG_BANK_SCHEMA_VERSION",
    "SEEDED_CATALOG_BANK_REQUIRED_SUFFIX_COUNT",
    "SeededCatalogBank",
    "SeededCatalogBankEntry",
    "SuffixFeasibility",
    "build_balanced_operator_width_bank",
    "build_canonical_operator_cover_bank",
    "build_canonical_prefix_bank",
    "build_prefix_policy_bank",
    "build_prefix_bank_for_source",
    "build_seeded_catalog_bank",
    "find_first_trainable_compute_node",
    "template_hash",
    "validate_suffix_capacity",
]
