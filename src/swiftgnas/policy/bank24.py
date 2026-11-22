from __future__ import annotations
import hashlib
import json
from dataclasses import dataclass
from itertools import permutations
from types import MappingProxyType
from typing import Any
from swiftgnas.ir.dag import ResolvedDag
from swiftgnas.ir.dag.per_head import FULL_ACTIVATIONS, FULL_PROFILE, META, layer_options, validate_profile
from swiftgnas.ir.dag.regularization import resolve_fixed_node
from swiftgnas.ir.dag.resolver import DAGNodeResolver
from swiftgnas.policy.prefix_policy_bank import (
    FAMILY_MAP_VERSION,
    OPERATOR_FAMILY_MAP,
    _bank_payload_digest,
    _prefix_from_dag,
    _profile,
    _resolve_template_hash,
    _structural_prefix_ids,
    validate_suffix_capacity,
)

BANK_SOURCE = "balanced_prefix24_v1"
INDEPENDENT_BANK_SOURCE = "common_full_axes_independent_v1"
BANK_SOURCES = (BANK_SOURCE, INDEPENDENT_BANK_SOURCE)
PRESET = "runtime_budget_bank24_v1"
INDEPENDENT_PRESET = "runtime_budget_full_axes_independent_v1"
SELECTION_MODE = "roundwise_prefix_explore_reuse_v1"
BANK_SCHEMA_VERSION = 1
DOMAIN_SIZE = 336
INITIAL_COUNT = 24
INITIAL16_RECIPE_ID = "balanced_initial16_from24_v1"
INITIAL16_RECIPE_INDICES = (0, 1, 2, 3, 4, 5, 8, 9, 12, 14, 15, 16, 17, 18, 20, 21)
GROUP_SIZE = 8
GROUP_NAMES = ("low", "mid", "high")
COST_SOURCE = "search.probe._profile static_khop prefix cost proxy v1"
REQUIRED_SUFFIX_COUNT = 8


def initial_recipe() -> tuple[tuple[str, int, int, str], ...]:
    gcn = (8, 16, 32, 64, 128, 256, 64, 128)
    sage = (128, 256, 64, 128, 8, 16, 32, 64)
    gat = ((32, 4), (64, 1), (128, 2), (256, 1), (16, 6), (32, 8), (8, 1), (16, 2))
    return tuple(
        (
            (op, width, heads, act)
            for op, values in (
                ("gcn", tuple(((w, 1) for w in gcn))),
                ("sage", tuple(((w, 1) for w in sage))),
                ("gat", gat),
            )
            for (width, heads), act in zip(values, FULL_ACTIVATIONS, strict=True)
        )
    )


def catalog_recipe(source: str = BANK_SOURCE) -> tuple[tuple[str, int, int, str], ...]:
    if source == INDEPENDENT_BANK_SOURCE:
        return tuple(layer_options(FULL_PROFILE))
    if source != BANK_SOURCE:
        raise ValueError(f"unknown full axes bank source {source!r}")
    initial = initial_recipe()
    return initial + tuple((x for x in layer_options(FULL_PROFILE) if x not in initial))


def stable_key(op: str, width: int, heads: int, act: str) -> str:
    return f"{op}|{int(width)}|{int(heads)}|{act}"


def initial_group_order(search_seed: int, group_count: int = 3) -> tuple[int, ...]:
    if isinstance(search_seed, bool) or not isinstance(search_seed, int) or search_seed < 0:
        raise ValueError("search seed must be a non-negative integer")
    if type(group_count) is not int or group_count not in (2, 3):
        raise ValueError("initial group count must be two or three")
    orders = tuple(permutations(range(group_count)))
    payload = {"schema": "Bank24GroupOrderV1", "seed": search_seed}
    if group_count != 3:
        payload["group_count"] = group_count
    digest = hashlib.sha256(json.dumps(payload, sort_keys=True).encode()).digest()
    return orders[int.from_bytes(digest[:8], "big") % len(orders)]


@dataclass(frozen=True)
class FullAxesEntry:
    bank_idx: int
    operator: str
    family: str
    prefix_width: int
    prefix_activation: str
    prefix_num_heads: int
    prefix_node_ids: tuple
    prefix_nodes: Any
    runtime_prefix_fingerprint: str
    suffix_capacity: Any
    predicted_prefix_cost: float
    initial: bool
    schema_version: int = BANK_SCHEMA_VERSION

    @property
    def stable_key(self) -> str:
        return stable_key(self.operator, self.prefix_width, self.prefix_num_heads, self.prefix_activation)

    @property
    def effective_output_dim(self) -> int:
        return self.prefix_width * (self.prefix_num_heads if self.operator == "gat" else 1)

    def as_mapping(self):
        return dict(self.prefix_nodes)

    @property
    def prefix_fingerprint(self):
        return self.runtime_prefix_fingerprint

    def to_dict(self):
        return {
            "schema_version": self.schema_version,
            "bank_idx": self.bank_idx,
            "stable_key": self.stable_key,
            "operator": self.operator,
            "family": self.family,
            "prefix_width": self.prefix_width,
            "prefix_activation": self.prefix_activation,
            "prefix_num_heads": self.prefix_num_heads,
            "effective_output_dim": self.effective_output_dim,
            "initial": self.initial,
            "prefix_node_ids": list(self.prefix_node_ids),
            "runtime_prefix_fingerprint": self.runtime_prefix_fingerprint,
            "predicted_prefix_cost": self.predicted_prefix_cost,
            "suffix_capacity": self.suffix_capacity.to_dict(),
        }


@dataclass(frozen=True)
class FullAxesBank:
    source: str
    bank_id: str
    template_hash: str
    entries: tuple
    initial_cost_order: tuple
    initial_groups: tuple
    cost_source: Any
    schema_version: int = BANK_SCHEMA_VERSION
    prefix_depth: int = 1
    family_map_version: str = FAMILY_MAP_VERSION
    initial_recipe_id: str | None = None

    def __post_init__(self):
        if self.source not in BANK_SOURCES:
            raise ValueError(f"unknown full axes bank source {self.source!r}")
        if len(self.entries) != DOMAIN_SIZE or tuple((e.bank_idx for e in self.entries)) != tuple(range(DOMAIN_SIZE)):
            raise ValueError("full axes bank requires 336 contiguous stable slots")
        if len({e.runtime_prefix_fingerprint for e in self.entries}) != DOMAIN_SIZE:
            raise ValueError("full axes prefix identities must be unique")
        if self.source == INDEPENDENT_BANK_SOURCE:
            if (
                self.initial_recipe_id is not None
                or self.initial_cost_order
                or self.initial_groups
                or any((e.initial for e in self.entries))
            ):
                raise ValueError("the independent full-axes source carries no bank24 initial recipe")
        else:
            if self.initial_recipe_id not in (None, INITIAL16_RECIPE_ID):
                raise ValueError("unknown initial recipe identity")
            expected = INITIAL16_RECIPE_INDICES if self.initial_recipe_id else tuple(range(INITIAL_COUNT))
            if sorted(self.initial_cost_order) != sorted(expected):
                raise ValueError("initial cost order must permute the declared initial recipe")
            if tuple((e.bank_idx for e in self.entries if e.initial)) != expected:
                raise ValueError("initial flags differ from the declared recipe")
        if tuple((i for group in self.initial_groups for i in group)) != tuple(self.initial_cost_order):
            raise ValueError("initial groups must be consecutive cuts of the cost order")
        object.__setattr__(self, "cost_source", MappingProxyType(dict(self.cost_source)))

    @property
    def ordered_fingerprints(self):
        return tuple((e.runtime_prefix_fingerprint for e in self.entries))

    @property
    def family_by_bank_idx(self):
        return {e.bank_idx: e.family for e in self.entries}

    @property
    def bank_size(self) -> int:
        return len(self.entries)

    def as_prefix_bank(self):
        return [e.as_mapping() for e in self.entries]

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema": "FullAxesBankV1",
            "schema_version": self.schema_version,
            "source": self.source,
            "bank_id": self.bank_id,
            "template_hash": self.template_hash,
            "domain_size": len(self.entries),
            "cost_source": dict(self.cost_source),
            "initial_cost_order": list(self.initial_cost_order),
            "initial_groups": [list(g) for g in self.initial_groups],
            **({"initial_recipe_id": self.initial_recipe_id} if self.initial_recipe_id else {}),
            "entries": [
                {
                    "bank_idx": e.bank_idx,
                    "stable_key": e.stable_key,
                    "initial": e.initial,
                    "effective_output_dim": e.effective_output_dim,
                    "runtime_prefix_fingerprint": e.runtime_prefix_fingerprint,
                    "predicted_prefix_cost": e.predicted_prefix_cost,
                }
                for e in self.entries
            ],
        }

    def index_by_key(self) -> dict[str, int]:
        return {e.stable_key: e.bank_idx for e in self.entries}

    def initial_plan(self, search_seed: int) -> dict[str, Any]:
        if self.source != BANK_SOURCE:
            raise ValueError("only the bank24 source has an initial recipe plan")
        order = initial_group_order(search_seed, len(self.initial_groups))
        names = GROUP_NAMES if self.initial_recipe_id is None else ("low", "high")
        return {
            "schema": "Bank24InitialPlanV1" if self.initial_recipe_id is None else "Initial16PlanV1",
            **({"initial_recipe_id": self.initial_recipe_id} if self.initial_recipe_id else {}),
            "cost_source": dict(self.cost_source),
            "initial_cost_order": list(self.initial_cost_order),
            "initial_costs": {str(i): self.entries[i].predicted_prefix_cost for i in self.initial_cost_order},
            "groups": {names[g]: list(self.initial_groups[g]) for g in range(len(names))},
            "search_seed": int(search_seed),
            "group_execution_order": [names[g] for g in order],
            "round_bank_indices": [list(self.initial_groups[g]) for g in order],
        }


def _resolve_first_layer(template, resolver, op, width, heads, act):
    nodes = []
    for name in template.topological_order():
        if name == template.input_node:
            continue
        node = template.node_by_id(name)
        fixed = resolve_fixed_node(template, node, resolver)
        if fixed is not None:
            nodes.append(fixed)
            continue
        if name == "gnn1":
            selected, cfg = (op, {"hidden_dims": width, **({"num_heads": heads} if op == "gat" else {})})
        elif name == "gnn2":
            selected, cfg = ("gcn", {"hidden_dims": 64})
        else:
            selected, cfg = (act if name == "act1" else "relu", {})
        nodes.append(resolver.resolve_node(node, op_name=selected, config=cfg, domain=template.domain))
    return ResolvedDag(template=template, nodes=tuple(nodes))


def validate_full_axes_template(template) -> None:
    validate_profile(template)
    if template.metadata.get(META) != FULL_PROFILE:
        raise ValueError("bank24/full-axes banks require the full_axes template profile")
    for layer in (1, 2):
        node = template.node_by_id(f"gnn{layer}")
        if tuple(node.op_search_space) != ("gcn", "gat", "sage"):
            raise ValueError("full axes operators must be gcn/gat/sage")
        spaces = node.fixed_attrs.get("param_search_spaces") or {}
        if tuple(spaces.get("hidden_dims", ())) != (8, 16, 32, 64, 128, 256):
            raise ValueError("full axes widths must be 8/16/32/64/128/256")
        if tuple(spaces.get("num_heads", ())) != (1, 2, 4, 6, 8):
            raise ValueError("full axes GAT heads must be 1/2/4/6/8")
        if tuple(template.node_by_id(f"act{layer}").op_search_space) != FULL_ACTIVATIONS:
            raise ValueError("full axes requires all eight activations")


def build_bank24(
    template,
    registry,
    *,
    graph_stats,
    input_dim,
    strategy="static_khop",
    calibration=None,
    prefix_depth=1,
    template_hash_value=None,
    template_hash_hex=None,
    template_hash=None,
    suffix_validation_attempt_limit=100000,
    source=BANK_SOURCE,
    initial_recipe_id=None,
):
    validate_full_axes_template(template)
    if prefix_depth != 1:
        raise ValueError("bank24 requires prefix_depth=1")
    if source not in BANK_SOURCES:
        raise ValueError("unknown full axes bank source")
    if graph_stats is None or type(input_dim) is not int or input_dim <= 0:
        raise ValueError("bank24 requires graph_stats and a positive input_dim")
    hashes = [x for x in (template_hash_value, template_hash_hex, template_hash) if x is not None]
    if len(hashes) > 1:
        raise ValueError("provide at most one template hash")
    identity = _resolve_template_hash(template, hashes[0] if hashes else None)
    resolver = DAGNodeResolver(registry)
    prefix_ids = _structural_prefix_ids(template)
    entries = []
    catalog = catalog_recipe(source)
    is_bank24 = source == BANK_SOURCE
    if initial_recipe_id not in (None, INITIAL16_RECIPE_ID) or (initial_recipe_id is not None and (not is_bank24)):
        raise ValueError("initial16 recipe requires the explicit roundwise full-axes source")
    initial_indices = INITIAL16_RECIPE_INDICES if initial_recipe_id else tuple(range(INITIAL_COUNT))
    for index, (op, width, heads, act) in enumerate(catalog):
        dag = _resolve_first_layer(template, resolver, op, width, heads, act)
        profile = _profile(
            dag,
            graph_stats=graph_stats,
            input_dim=input_dim,
            strategy=strategy,
            calibration=calibration,
            registry=registry,
        )
        prefix = _prefix_from_dag(dag, profile, prefix_depth=1, input_dim=input_dim)
        if tuple(prefix.node_ids) != prefix_ids:
            raise ValueError("full axes runtime prefix boundary mismatch")
        mapping = {n.id: n for n in dag.nodes if n.id in prefix_ids}
        capacity = validate_suffix_capacity(
            template,
            registry,
            prefix_node_ids=prefix_ids,
            prefix_nodes=mapping,
            required_count=REQUIRED_SUFFIX_COUNT,
            attempt_limit=suffix_validation_attempt_limit,
        )
        entries.append(
            FullAxesEntry(
                index,
                op,
                OPERATOR_FAMILY_MAP[op],
                width,
                act,
                heads,
                prefix_ids,
                MappingProxyType(mapping),
                prefix.fingerprint,
                capacity,
                float(prefix.cost_seconds),
                is_bank24 and index in initial_indices,
            )
        )
    if is_bank24:
        order = tuple(sorted(initial_indices, key=lambda i: (entries[i].predicted_prefix_cost, i)))
        groups = tuple(
            (order[g * GROUP_SIZE : (g + 1) * GROUP_SIZE] for g in range(len(initial_indices) // GROUP_SIZE))
        )
    else:
        order, groups = ((), ())
    cost_source = {
        "source": COST_SOURCE,
        "strategy": strategy,
        "input_dim": input_dim,
        "graph_stats": {
            "num_nodes": int(graph_stats.num_nodes),
            "num_edges": int(graph_stats.num_edges),
            "bytes_per_element": int(getattr(graph_stats, "bytes_per_element", 4)),
        },
        "calibrated": calibration is not None,
        "prediction_not_measurement": True,
    }
    bank_id = _bank_payload_digest(
        {
            "schema": "FullAxesBankV1",
            "source": source,
            "profile": FULL_PROFILE,
            "template_hash": identity,
            "catalog": [list(x) for x in catalog],
            "fingerprints": [e.runtime_prefix_fingerprint for e in entries],
            "initial_cost_order": list(order),
            "cost_source": cost_source,
            "initial_costs": [entries[i].predicted_prefix_cost for i in initial_indices] if is_bank24 else [],
            **({"initial_recipe_id": initial_recipe_id} if initial_recipe_id else {}),
        }
    )
    return FullAxesBank(
        source, bank_id, identity, tuple(entries), order, groups, cost_source, initial_recipe_id=initial_recipe_id
    )


__all__ = [
    "BANK_SOURCE",
    "BANK_SOURCES",
    "DOMAIN_SIZE",
    "FullAxesBank",
    "FullAxesEntry",
    "GROUP_NAMES",
    "INDEPENDENT_BANK_SOURCE",
    "INDEPENDENT_PRESET",
    "INITIAL_COUNT",
    "PRESET",
    "SELECTION_MODE",
    "build_bank24",
    "catalog_recipe",
    "initial_group_order",
    "initial_recipe",
    "stable_key",
    "validate_full_axes_template",
]
